"""``Provisioner`` — runs approved region jobs off-loop and tells the agent when done.

Deliberately a THIN executor, not a ``Scheduler`` clone (design doc, cross-lens shift):
region jobs are event-driven — submitted exactly once, on the user's approval — so
there is no poll loop and no cron math. Serialization: ``_submit_lock`` makes the
whole check→claim→enqueue atomic (no double-enqueue from a double-clicked approve),
``max_workers=1`` runs one job at a time, and the provisioning scripts (increment 4)
take a shared flock with the weekly refresh cron. Add/remove claim via the persisted
``state:importing``; transit claims in memory only (it never changes serveability, so
it must not risk a reconcile→failed on a restart).

Wiring (its own increment): the web builds this with ``run_job`` = a blocking
``subprocess.run`` of the provisioning script, ``on_complete`` = bounded durable
Run admission and queue notification, ``health_check`` = the LLM-reachable probe, and drives
``reconcile`` / ``deliver_pending`` at startup + on a tick.

All web coupling is INJECTED callables (the ``Scheduler(store, dispatch, health_check)``
/ ``notify_tools(mark_urgent)`` precedent — this module never imports ``manage.web``):

- ``run_job(op, slug) -> bool`` — the heavy work; the web wires a blocking
  ``subprocess.run`` of the provisioning script (add / remove / transit). Bounded,
  validate-before-swap, blocks to completion (T5). A removal raises
  RemovalIncomplete if a failed rebuild makes coverage uncertain. Internal
  retry-remove revalidates coverage after an interrupted removal.
- ``on_complete(tid, message)`` — admit a durable completion for the originating
  thread without running a graph or waiting for queue ownership. Called under
  publication/admission exclusion; it must return promptly. The message CARRIES the
  user's original request (A1): a bare "download finished" would make the small model
  re-derive intent from stale history. It is NOT an automatic re-run — the agent
  decides what to do with it.
- ``health_check() -> bool`` — is the LLM reachable. Completion delivery is held and
  retried while it isn't (D4): the undelivered flag lives in the REGISTRY
  (``completion_delivered``) and the request context in the PROPOSAL record, so
  delivery survives a web restart (C1). ``deliver_pending()`` re-attempts; the web
  calls it after startup reconcile and on a periodic tick.

Everything here runs on the executor thread or a caller's worker thread — nothing
blocks the asyncio event loop; ``submit`` is a registry write + a non-blocking
executor submit.
"""
from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from typing import Callable

from assist.geo.model import (
    Region, STATE_FAILED, STATE_IMPORTING, STATE_READY)
from assist.geo.proposals import ProposalStore
from assist.geo.registry import RegionRegistry

logger = logging.getLogger(__name__)

OPS = ("add", "remove", "transit")


class RemovalIncomplete(Exception):
    """Inputs alone cannot establish coverage after a rebuild failure."""


def _completion_message(display_name: str, user_request: str) -> str:
    ask = f' The user originally asked: "{user_request}".' if user_request else ""
    return (f"The {display_name} region finished downloading and is now loaded — "
            f"travel, directions, and address lookups work there.{ask} Pick that "
            "request back up now using the new region data.")


def _failure_message(display_name: str) -> str:
    return (f"The {display_name} region download failed, so the region was NOT added. "
            "Let the user know; they can ask to retry.")


class Provisioner:
    """One import at a time; states through the registry; completion via callbacks."""

    def __init__(self, registry: RegionRegistry, proposals: ProposalStore,
                 run_job: Callable[[str, str], bool],
                 on_complete: Callable[[str, str], None],
                 health_check: Callable[[], bool]):
        self._registry = registry
        self._proposals = proposals
        self._run_job = run_job
        self._on_complete = on_complete
        self._health_check = health_check
        self._executor = ThreadPoolExecutor(max_workers=1,
                                            thread_name_prefix="geo-provisioner")
        # Makes the whole submit body (check → claim → enqueue) atomic, so two
        # concurrent approve POSTs can't both enqueue the same job. Held only for cheap
        # local-file I/O + a non-blocking executor submit — never loop-adjacent.
        self._submit_lock = threading.RLock()
        # Serializes completion delivery: _run's inline delivery vs a concurrent
        # deliver_pending() tick can't both dispatch the same completion.
        self._deliver_lock = threading.Lock()
        self._delivery_closed = False
        # In-memory transit-job claims. Transit never changes a region's serveability
        # (it stays READY), so — unlike add/remove — it must NOT move to importing:
        # a restart mid-transit would leave a fully-served region wrongly failed and
        # hidden from coverage. An in-memory claim dies with the process exactly when
        # the job does, so there is nothing to reconcile.
        self._transit_active: set[str] = set()

    # --- enqueue (called from a web worker thread; never blocks) -----------------
    def decide(self, proposal, decision: str) -> tuple[str, bool]:
        """Apply a reviewed decision while publication and job admission are excluded."""
        if decision not in {"approve", "reject"}:
            raise ValueError("Invalid download decision")
        with self._submit_lock, self._proposals.locked():
            if self._proposals.get(proposal.slug) != proposal:
                raise ValueError("Download proposal changed; refresh and review")
            region = self._registry.get(proposal.slug)
            if region is not None and region.state == STATE_FAILED and region.approval_id == proposal.identity:
                if decision == "approve":
                    return STATE_FAILED, True
                raise ValueError("Download already failed; request a fresh proposal")
            if region is not None and region.state in {STATE_IMPORTING, STATE_READY}:
                if decision == "approve":
                    return region.state, True
                raise ValueError("Download is already accepted")
            if decision == "reject":
                self._proposals.remove(proposal.slug)
                return "declined", False
            result = self.submit("add", proposal.slug, expected=proposal)
            if result != "queued":
                raise ValueError(result)
            return STATE_IMPORTING, False

    def submit(self, op: str, slug: str, *, expected=None) -> str:
        """Enqueue a region job. Returns a short human-readable status ("queued" /
        why-refused). For an ``add``, the proposal record must exist (the HITL gate:
        approve fires the RECORDED slug); its catalog metadata seeds the registry
        entry. The whole body is atomic under ``_submit_lock`` (no double-enqueue)."""
        if op not in OPS:
            return f"unknown operation: {op}"
        with self._submit_lock, self._proposals.locked():
            if op == "add" and expected is not None and self._proposals.get(slug) != expected:
                return "proposal changed; refresh and review"
            current = self._registry.get(slug)
            if current is not None and current.state == STATE_IMPORTING:
                return f"{slug} already has a job running"
            if op == "transit":
                if current is None or current.state != STATE_READY:
                    return f"{slug} isn't loaded; can't add transit"
                if slug in self._transit_active:
                    return f"{slug} already has a transit job running"
                self._transit_active.add(slug)   # stays READY; in-memory dedup only
                self._executor.submit(self._run, op, slug, None)
                return "queued"
            if op == "add":
                p = self._proposals.get(slug)
                if p is None:
                    return f"no pending proposal for {slug}"
                if current is not None and current.state == STATE_READY:
                    # already loaded → the proposal is moot; drop it, UNLESS its
                    # completion is still owed (an add that finished while the LLM was
                    # down keeps completion_delivered=False + the proposal for
                    # deliver_pending to retry — removing it here orphans that delivery).
                    if current.completion_delivered:
                        self._proposals.remove(slug)
                    return f"{slug} is already loaded"
                self._registry.put(Region(
                    slug=slug, display_name=p.display_name, bbox=p.bbox,
                    state=STATE_IMPORTING, completion_delivered=True,
                    approval_id=p.identity,
                    added_at=datetime.now(timezone.utc).isoformat()))
                self._executor.submit(self._run, op, slug, None)
                return "queued"
            # remove
            if current is None:
                return f"{slug} is not loaded"
            if expected is not None and current != expected:
                return "region changed; refresh and review"
            if slug in self._transit_active:
                return f"{slug} already has a transit job running"
            if any(r.slug != slug and r.slug.replace("/", "-") == slug.replace("/", "-")
                   for r in self._registry.all()):
                return "multiple regions share the same file"
            # Legacy ready records predate approval IDs. Bind the held completion
            # now, under publication exclusion, so a replacement survives cleanup.
            approval = current.approval_id
            if approval is None and not current.completion_delivered and current.state == STATE_READY:
                held = self._proposals.get(slug)
                if held is not None:
                    approval = held.identity
            self._registry.update(slug, lambda r: replace(
                r, state=STATE_IMPORTING, removal=True, approval_id=approval))
            retry = current.removal and current.state == STATE_FAILED
            self._executor.submit(self._run, op, slug, current.state, retry)
            return "queued"

    # --- execute (the single executor thread) ------------------------------------
    def _run(self, op: str, slug: str, prior: str | None, retry_remove: bool = False) -> None:
        try:
            ok = bool(self._run_job("retry-remove" if retry_remove else op, slug))
        except RemovalIncomplete:
            prior = STATE_FAILED
            ok = False
        except Exception:
            logger.exception("geo: %s job for %s raised", op, slug)
            ok = False
        if op == "transit":
            try:
                if ok:   # region was and stays READY; just gains transit
                    self._registry.update(slug, lambda r: replace(r, has_transit=True))
            finally:
                with self._submit_lock:
                    self._transit_active.discard(slug)
            return
        if op == "remove":
            with self._submit_lock, self._proposals.locked():
                # A held download completion must not become a fresh approval
                # when the registry entry disappears, or announce failed removal
                # as a failed download.
                region = self._registry.get(slug)
                if (ok or prior == STATE_FAILED) and region:
                    self._retire_completion(region)
                if ok:
                    self._registry.remove(slug)
                else:
                    self._registry.set_state(slug, prior or STATE_FAILED)
            return
        # add — flip the state, then deliver (or record) the completion
        if ok:
            self._registry.update(slug, lambda r: replace(
                r, state=STATE_READY, completion_delivered=False))
        else:
            self._registry.set_state(slug, STATE_FAILED)
        self._deliver(slug, failed=not ok)

    # --- completion delivery (D4 hold-and-retry; C1 durable) ----------------------
    def _retire_completion(self, region: Region) -> None:
        if not region.completion_delivered:
            proposal = self._proposals.get(region.slug)
            if proposal and region.approval_id == proposal.identity:
                self._proposals.remove(region.slug, expected=proposal)

    def _deliver(self, slug: str, *, failed: bool) -> None:
        # Read → dispatch → remove under one lock so a concurrent deliver_pending()
        # can't dispatch the same completion twice (it re-reads inside → finds the
        # proposal gone → returns).
        with self._deliver_lock:
            if self._delivery_closed:
                return
            p = self._proposals.get(slug)
            if p is None or not p.origin_tid:
                return
            if not self._health_check():
                logger.info("geo: LLM not reachable; holding completion for %s", slug)
                return   # stays undelivered; deliver_pending() retries
            # The probe may block while a new proposal is published and approved.
            # Keep the final check and bounded durable admission atomic with both.
            with self._submit_lock, self._proposals.locked():
                if self._proposals.get(slug) != p:
                    return
                admitted = self._registry.get(slug)
                if (admitted is None or admitted.state != (STATE_FAILED if failed else STATE_READY)
                        or admitted.approval_id is not None and admitted.approval_id != p.identity):
                    return
                msg = (_failure_message(p.display_name) if failed
                       else _completion_message(p.display_name, p.user_request))
                try:
                    self._on_complete(p.origin_tid, msg)
                except Exception:
                    logger.exception("geo: completion admission for %s failed; will retry", slug)
                    return
                if not failed:
                    self._registry.update(slug, lambda r: replace(r, completion_delivered=True)
                                          if r.approval_id == admitted.approval_id else r)
                self._proposals.remove(slug, expected=p)

    def close_delivery(self) -> None:
        """Wait through callback and acknowledgment, then defer later attempts."""
        with self._deliver_lock:
            self._delivery_closed = True

    def reopen_delivery(self) -> None:
        with self._deliver_lock:
            self._delivery_closed = False

    def deliver_pending(self) -> None:
        """Re-attempt held completions (LLM was down, or the web restarted between
        'ready' and delivery). Failed adds keep their proposal until delivered too."""
        undelivered = {r.slug for r in self._registry.all()
                       if r.state == STATE_READY and not r.completion_delivered}
        for p in self._proposals.all():
            if p.slug in undelivered:
                self._deliver(p.slug, failed=False)
            else:
                r = self._registry.get(p.slug)
                if r is not None and r.state == STATE_FAILED and not r.removal:
                    self._deliver(p.slug, failed=True)

    def reconcile(self) -> list[str]:
        """Mark interrupted jobs failed. Retire held notices for removals
        and leave download failures for deliver_pending()."""
        with self._submit_lock, self._proposals.locked():
            interrupted = self._registry.reconcile()
            # Startup itself may have stopped between marking a removal failed
            # and retiring its proposal. Repeat the identity check on every restart.
            for region in self._registry.all():
                if region.removal and region.state == STATE_FAILED:
                    self._retire_completion(region)
            return interrupted
