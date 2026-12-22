"""Module-level state and lifespan helpers shared across the web app.

This is the only module that actually owns ``MANAGER``, ``DOMAINS``,
the in-memory caches, and the status state machine.  Other submodules
import from here.  No FastAPI route handlers live in this file — those
sit alongside the screen they render (``threads.py``, ``review.py``,
``evals.py``).
"""
from __future__ import annotations

import asyncio
import hashlib
import html
import json
import logging
import os
import secrets
import sys
import tempfile
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from logging.handlers import RotatingFileHandler
from typing import Dict

from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool
import anyio

from assist.domain_manager import DomainManager
from assist.git_sync import GitSyncError, identity, read_state, source_label
from assist.local_git import LocalGit
from assist.env import load_dev_env
from assist.sandbox_manager import SandboxManager
from assist.schedule.store import ScheduleStore
from assist.schedule.tools import schedule_tools
from assist.events.store import SubscriptionStore
from assist.events.tools import subscription_tools
from assist.events.quiet import quiet_tools
from assist.events.thread_description import thread_description_tools
from assist.events.reply import reply_tools, REPLY_INTERRUPT_ON
from assist.events.email import email_tools, EMAIL_INTERRUPT_ON
from assist.gmail import gmail_tools, GMAIL_INTERRUPT_ON
from assist.events.notify import notify_tools, valid_reason
from assist.events.sms_tools import sms_archive_tools
from assist.events.sms_outbox import SmsOutbox, sms_sending_tools
from assist.backlog import MessageBacklog
from assist.run_service import RunService
from assist.egress.store import EgressStore, approvals_dir_is_safe
from assist.egress.tools import egress_tools
from assist.agent import set_execution_egress_tools
from assist.sandbox_manager import _load_egress_allowlist
from assist.geo.catalog import Catalog
from assist.geo.proposals import ProposalStore
from assist.geo.registry import RegionRegistry
from assist.geo.tools import geo_tools
from manage.web.drain import RUN_GATE
from assist.thread_manager import (
    ThreadManager, set_web_tools, set_web_triage_tools, set_web_interrupt_on,
    set_web_triage_interrupt_on, set_web_domains)
from assist.thread_engine import read_thread_engine
from assist.pi_preview import NativePreviewPolicy, PiPreviewPolicy
from assist.location import LocationStore, get_location
from assist.frequency import FrequencyDecisionStore, frequency_tools
from edd.live_capture import CaptureStore, CaptureWorker


def _configure_logging() -> None:
    """Wire DEBUG-level logging to both stdout (live tail) and a per-session
    file at ``logs/web-{YYYY-MM-DD-HHMMSS}.log``.

    Stdout preserves the existing ``make web`` developer experience — you
    still see the running tail in your terminal.  The file lets a future
    session inspect what happened when the terminal scrollback is gone
    (and lets us diagnose stuck requests after the fact).

    File rotation: 50 MB per file, up to 5 backups (so a runaway session
    can't fill the disk).  One main file per server start; rotated
    overflow lands beside it as ``...log.1``, ``...log.2``, etc.
    """
    logs_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "logs",
    )
    os.makedirs(logs_dir, exist_ok=True)
    log_path = os.path.join(
        logs_dir,
        f"web-{datetime.now():%Y-%m-%d-%H%M%S}.log",
    )

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    file_handler = RotatingFileHandler(
        log_path, maxBytes=50 * 1024 * 1024, backupCount=5
    )
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    # Replace any handlers basicConfig may have left behind on import.
    for existing in list(root.handlers):
        root.removeHandler(existing)
    root.addHandler(stream_handler)
    root.addHandler(file_handler)
    # Surface the chosen file so it's discoverable in the live tail.
    logging.getLogger(__name__).info("Logging to %s", log_path)


_configure_logging()
logging.getLogger("assist.model").setLevel(logging.DEBUG)

load_dev_env()

ROOT = os.getenv("ASSIST_THREADS_DIR", "/tmp/assist_threads")
MANAGER = ThreadManager(ROOT)
CAPTURES_DIR = os.getenv(
    "ASSIST_CAPTURES_DIR", os.path.join(os.path.dirname(os.path.abspath(ROOT)), "assist_captures"))
CAPTURE_STORE = CaptureStore(CAPTURES_DIR, threads_root=ROOT)
CAPTURE_WORKER = CaptureWorker(CAPTURE_STORE)
CAPTURE_CSRF = secrets.token_urlsafe(32)


# Capture filesystem work must never wait behind ordinary request handlers in
# Starlette's shared threadpool.  This limiter is used by capture routes and the
# lifespan stop path only.
CAPTURE_THREAD_LIMITER = anyio.CapacityLimiter(2)
PI_PREVIEW = PiPreviewPolicy(ROOT)
HERMES_PREVIEW = NativePreviewPolicy(ROOT, engine="hermes")
LOCATION_STORE = LocationStore(ROOT)
FREQUENCY_STORE = FrequencyDecisionStore(ROOT)

# The one shared schedule store (disk-as-truth on the thread root) — used by the
# Scheduler (started in the lifespan, see threads.py) AND the schedule tools AND the
# /schedules view, so they share its single read-modify-write lock. The web app is a
# single uvicorn worker, so exactly one Scheduler/store pair exists.
SCHEDULE_STORE = ScheduleStore(ROOT)
# The subscription store shares the thread root the same way (disk-as-truth, per-thread).
# Subscription tools let the agent set up message-event triage; the inbound-SMS route reads
# the same store to route a message to its subscription's thread.
SUBSCRIPTION_STORE = SubscriptionStore(ROOT)
# Legacy follow-up journal, read only during startup migration. New work is persisted
# in RUN_SERVICE below.
MESSAGE_BACKLOG = MessageBacklog(ROOT)
# Durable execution authority.  ``status.json`` remains the web UI projection;
# the legacy backlog is read only during startup migration.
RUN_SERVICE = RunService(ROOT)
# Normal turns get the config tools (schedule + subscription). A TRIAGE turn (untrusted
# inbound SMS) gets HITL-gated send_reply and a reasoned phone alert, never the host-effect config tools, so an
# injected text can't plant/delete a subscription or schedule (MANAGER.get(triage=True)).
# notify_tools takes an injected mark-urgent callback (notify.py never imports web
# state → no import cycle).  The lambda is NOT redundant: `_mark_urgent` is defined
# ~300 lines below (kept beside the symmetric _UNSEEN block), but this runs at import
# time, so a bare `notify_tools(_mark_urgent)` would NameError — the lambda DEFERS the
# lookup to tool-call time.  (Do not "simplify" it away.)
# Both normal and SMS-triage turns may request this bounded phone alert.
# This exposes no schedule, subscription, recipient or outgoing-SMS capability.
# geo (region download-on-demand) — wired only when the travel-infra dir is configured
# for the web service (holds regions.json / catalog.json / proposals.json + input/). When
# unset (the default until the deploy passes it), the geo stores + tools are simply absent,
# so prod behaviour is unchanged. The Provisioner is built in threads.py (it needs the
# dispatch/urgent/health callbacks that live there — the Scheduler precedent).
GEO_DIR = os.getenv("TRAVEL_INFRA_DIR")
if GEO_DIR and not os.path.isdir(GEO_DIR):
    # Fail fast on a mis-set path rather than register tools that crash on first write
    # (ProposalStore.put → FileNotFoundError mid-turn). Disable geo, log loudly.
    logging.error("TRAVEL_INFRA_DIR=%s is not a directory — geo disabled", GEO_DIR)
    GEO_DIR = None
GEO_REGISTRY = RegionRegistry(GEO_DIR) if GEO_DIR else None
GEO_CATALOG = Catalog(GEO_DIR) if GEO_DIR else None
GEO_PROPOSALS = ProposalStore(GEO_DIR) if GEO_DIR else None
# One app-lifetime token embedded in the geo approve/decline/delete/transit forms (in the
# /geo page AND the in-thread proposal banner) + required on the POST — a cross-origin
# forge can't read a page to obtain it, so it can't fire a destructive rebuild (T1).
GEO_CSRF = secrets.token_urlsafe(16)
_geo_tools = (geo_tools(GEO_REGISTRY, GEO_CATALOG, GEO_PROPOSALS)
              if GEO_DIR else [])

# Egress approval HITL (docs/2026-07-21-egress-approval-hitl.org) — wired only
# when the approvals dir is configured; unset ⇒ tools/routes/cards absent and
# the proxy runs exactly as before (dormant, prod-safe default). The startup
# guard refuses a dir under the thread root: a sandbox bind-mounts its
# thread's work_dir rw, so an approvals dir inside the root could hand a
# sandbox write access to its own grants (self-approval).
EGRESS_DIR = os.getenv("ASSIST_EGRESS_APPROVALS_DIR")
if EGRESS_DIR and not approvals_dir_is_safe(EGRESS_DIR):
    # The same shared predicate guards the sandbox layer's proxy mount +
    # client-map writes — both readers refuse, or the guard is theater.
    logging.error(
        "ASSIST_EGRESS_APPROVALS_DIR=%s is under the thread root — a sandbox "
        "could reach it; egress approvals DISABLED", EGRESS_DIR)
    EGRESS_DIR = None
EGRESS_STORE = EgressStore(EGRESS_DIR) if EGRESS_DIR else None
EGRESS_CSRF = secrets.token_urlsafe(16)
# The committed base allowlist, for the list tool + already-allowed
# correctives. Read once at startup — the conf only changes with a deploy,
# which restarts this process.
EGRESS_BASE_HOSTS = frozenset(_load_egress_allowlist())
_egress_tools = (egress_tools(EGRESS_STORE, EGRESS_BASE_HOSTS,
                              thread_dir=MANAGER.thread_dir)
                 if EGRESS_STORE else [])


def _request_quiet(tid: str, run_id: str) -> bool:
    from manage.web.threads import _runs
    return _runs().request_quiet(tid, run_id)


SMS_OUTBOX = SmsOutbox(MANAGER.root_dir)

set_web_tools(schedule_tools(SCHEDULE_STORE) + subscription_tools(SUBSCRIPTION_STORE)
              + sms_archive_tools() + sms_sending_tools(SMS_OUTBOX)
              + notify_tools(lambda tid, reason: _mark_urgent(tid, reason))
              + quiet_tools(_request_quiet)
              + thread_description_tools(
                  lambda tid, description: set_description(tid, description))
              + _geo_tools + email_tools() + gmail_tools() + [get_location]
              + frequency_tools(FREQUENCY_STORE))
set_execution_egress_tools(_egress_tools)
set_web_triage_tools(reply_tools() + notify_tools(lambda tid, reason: _mark_urgent(tid, reason)))
set_web_interrupt_on({**EMAIL_INTERRUPT_ON, **GMAIL_INTERRUPT_ON})
set_web_triage_interrupt_on(REPLY_INTERRUPT_ON)
_raw = os.getenv("ASSIST_DOMAINS", "")
DOMAINS: list[str] = [d.strip() for d in _raw.split(",") if d.strip()]
set_web_domains(DOMAINS)
DESCRIPTION_CACHE: Dict[str, str] = {}
DESCRIPTION_LOCK = threading.Lock()
DOMAIN_MANAGERS: Dict[str, DomainManager] = {}  # tid -> DomainManager

# Serialises ``DomainManager.merge_to_main`` and ``push_main`` across
# concurrent web requests.  The web app runs as a single uvicorn
# worker, so an in-process lock is sufficient — without it, two
# threads merging or pushing within the same second would race the
# host's ``git fetch`` / ``git push`` sequence and one would leave
# the local repo in a partial state.  If the deploy ever runs
# multiple workers, swap this for an ``flock`` on a file in
# ``ROOT``.
MERGE_LOCK = threading.Lock()


def _domain_label(url: str) -> str:
    """'user@host:/path/to/life.git' -> 'life'"""
    return source_label(url)


def _domain_selector_html() -> str:
    """Return HTML for the domain selector in the new-thread form."""
    if len(DOMAINS) > 1:
        opts = "\n".join(
            f'<option value="{html.escape(d)}">{html.escape(_domain_label(d))}</option>'
            for d in DOMAINS
        )
        return (
            '<select name="domain" style="margin-bottom:.5rem; padding:.6rem; '
            'border:1px solid #ccc; border-radius:6px; font-size:16px; width:100%; '
            'min-height:44px;">'
            f"{opts}</select>"
        )
    if len(DOMAINS) == 1:
        return f'<input type="hidden" name="domain" value="{html.escape(DOMAINS[0])}" />'
    return ""


def _thread_domain_html(tid: str) -> str:
    """Return a small badge showing the domain name for a thread, if any."""
    dm = _get_domain_manager(tid)
    if dm and dm.repo:
        label = html.escape(_domain_label(dm.repo))
        return (
            f'<span style="display:inline-block; font-size:.8rem; color:#555; '
            f'background:#f0f0f0; padding:.2rem .5rem; border-radius:4px; '
            f'margin-bottom:.5rem;">{label}</span>'
        )
    return ""


def _get_domain_manager(tid: str, domain: str | None = None) -> DomainManager | None:
    """Get or create a DomainManager for a thread, caching by tid.

    For new threads pass *domain* (a git URL to clone).
    For existing threads pass None — DomainManager auto-detects the remote.

    Passes the complete generated ``tid`` as ``branch_suffix`` so per-thread
    branches and post-merge re-branches are unambiguous across threads
    created within the same UTC second.
    """
    if tid in DOMAIN_MANAGERS:
        return DOMAIN_MANAGERS[tid]
    twdir = MANAGER.thread_default_working_dir(tid)
    try:
        dm = DomainManager(twdir, domain, branch_suffix=tid)
        DOMAIN_MANAGERS[tid] = dm
        return dm
    except Exception:
        return None


def _get_sandbox_backend(tid: str, tz: str | None = None, *,
                         browser_capable: bool = False,
                         owner_run_id: str | None = None, before_start=None):
    """Get sandbox backend for a thread, or None if Docker is unavailable.

    ``tz`` is the per-turn context-rider timezone, so this turn's sandbox ``date``
    runs in the user's local time (else the host/server zone).

    The parent's persistent agent directory is mounted in the same execution
    environment used by its trusted children and later turns.

    Git reconciliation is owned by the queued writer, not sandbox construction;
    resumed slices must not fast-forward their in-flight worktree. Scoped
    sandbox authority records managed generations before Docker creation.
    ``before_start`` remains an optional legacy caller callback.
    """
    work_dir = MANAGER.thread_default_working_dir(tid)
    return SandboxManager.get_sandbox_backend(
        work_dir, tz=tz,
        agent_dir=MANAGER.thread_agent_dir(tid),
        browser_capable=browser_capable, thread_scope=(MANAGER.root_dir, tid),
        owner_run_id=owner_run_id,
        **({"before_start": before_start} if before_start is not None else {}))


def _review_base(tid: str, cache: dict[str, str | None] | None = None) -> str | None:
    """Resolve bound Git review main from the configured source, never origin."""
    binding = read_state(MANAGER.thread_dir(tid))
    if binding is None:
        if os.path.lexists(os.path.join(MANAGER.thread_default_working_dir(tid), ".git")):
            raise GitSyncError("Git review source binding is unavailable")
        return None
    source = binding["source"]
    configured = {item.strip() for item in os.getenv("ASSIST_DOMAINS", "").split(",")
                  if item.strip()}
    if source not in configured:
        raise GitSyncError("Configured Git review source is unavailable")
    if identity(MANAGER.thread_default_working_dir(tid))[0] != binding["branch"]:
        raise GitSyncError("Thread review branch is unavailable")
    if cache is not None:
        if source in cache:
            if cache[source] is None:
                raise GitSyncError("Configured Git review main is unavailable")
            return cache[source]
        cache[source] = None
    with LocalGit(source) as repository:
        base = repository.remote_ref("main")
    if base is None:
        raise GitSyncError("Configured Git review main is unavailable")
    if cache is not None:
        cache[source] = base
    return base


def _has_unmerged_changes(tid: str, cache: dict[str, str | None] | None = None) -> bool | None:
    """True for unmerged work, or None when a bound review base is unavailable.

    Used by the index page for an "unmerged" badge. A bound source or
    checkout error becomes a pending badge instead of false cleanliness.
    """
    try:
        base = _review_base(tid, cache)
        dm = _get_domain_manager(tid)
        if not dm:
            return None if base is not None else False
        return dm.has_changes_vs_main(base)
    except Exception as e:
        # Log at debug so a future "why is the badge wrong?" debug
        # session has a paper trail without spamming the live tail.
        logging.getLogger(__name__).debug(
            "has_changes_vs_main failed for %s: %s", tid, e,
        )
        return None


def _conflict_path(tid: str) -> str:
    return os.path.join(MANAGER.thread_dir(tid), "merge_conflict.json")


def _get_conflict(tid: str) -> dict | None:
    """Return the persisted merge-conflict state for ``tid``, or None.

    The dict shape is ``{"branch": str, "files": [str], "raised_at": iso}``.
    Set by ``merge_thread`` when ``merge_to_main`` raises
    :class:`MergeConflictError`; cleared when a subsequent merge
    succeeds.  Stored separately from ``status.json`` so the agent
    can keep transitioning through ``processing`` ↔ ``ready`` while
    the user works through the conflict.
    """
    path = _conflict_path(tid)
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _atomic_write(path: str, data: str, *, create_parent: bool = True) -> None:
    """Write ``data`` to ``path`` atomically: a uniquely-named temp file in the
    same directory + os.replace. ``create_parent=False`` makes a vanished parent
    fail rather than resurrecting it. The unique temp name means concurrent writers
    for the same path can't clobber a shared temp or leave a half-written file."""
    if create_parent:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path),
                               prefix=os.path.basename(path) + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _set_conflict(tid: str, branch: str, files: list[str]) -> None:
    data = {
        "branch": branch,
        "files": files,
        "raised_at": datetime.now().isoformat(timespec="seconds"),
    }
    _atomic_write(_conflict_path(tid), json.dumps(data))


def _clear_conflict(tid: str) -> None:
    path = _conflict_path(tid)
    if os.path.isfile(path):
        os.remove(path)


def _evict_caches(tid: str) -> None:
    """on_delete callback: drop the thread from in-process caches.

    Passed to ``MANAGER.hard_delete`` so the web process forgets a
    thread the moment its dir + DB rows are gone.  Keeps
    ``assist/thread.py`` web-agnostic — it never imports these
    module-level dicts.
    """
    DOMAIN_MANAGERS.pop(tid, None)
    DESCRIPTION_CACHE.pop(tid, None)
    _UNSEEN.discard(tid)  # the marker file went with the dir; drop the set entry too
    _URGENT.discard(tid)  # same for the urgent flag
    _NOTIFICATION_REVISIONS.pop(tid, None)


# --- Thread status tracking ----------------------------------------------
# Stages used for the async thread creation flow:
#   initializing      - thread row created, background task queued
#   cloning           - git clone in progress
#   starting_sandbox  - docker container starting
#   queued            - waiting for another thread's LLM affinity hold
#   processing        - agent is running on a message
#   paused            - yielded the slot at its quantum so a waiting turn could
#                       run; the resume scheduler will continue it (fair scheduling)
#   ready             - idle, accepting input
#   error             - something failed; see status["error"]
INIT_STAGES = {"initializing", "cloning", "starting_sandbox"}
# `paused` is BUSY (not INIT): the turn is mid-flight and will resume — yielded at
# its fair-scheduling quantum, OR awaiting restart recovery (the lifespan rewrites
# every interrupted busy thread to `paused`) — so the page renders history + keeps
# input enabled, and _mark_pending won't clobber it.
BUSY_STAGES = INIT_STAGES | {"processing", "queued", "paused"}

STAGE_LABELS = {
    "initializing": "Setting up thread...",
    "cloning": "Cloning repository...",
    "starting_sandbox": "Starting sandbox container...",
    "queued": "Waiting for another thread to finish...",
    "processing": "Processing your message...",
    "paused": "Paused — will resume...",
}

# Single-word variants for the compact thread-LIST page only. The in-thread banner
# keeps the fuller STAGE_LABELS sentences — it has room and the sentence explains *why*
# a thread is busy (esp. queued/paused). List rows are dense, so one word each reads better.
LIST_STAGE_LABELS = {
    "initializing": "Initializing",
    "cloning": "Cloning",
    "starting_sandbox": "Starting",
    "queued": "Queued",
    "processing": "Processing",
    "paused": "Paused",
}


def _status_path(tid: str) -> str:
    return os.path.join(MANAGER.thread_dir(tid), "status.json")


def _has_persisted_status(tid: str) -> bool:
    """True iff ``status.json`` exists on disk.

    ``_get_status`` defaults a missing file to ``{"stage": "ready"}``, which
    cannot distinguish "never persisted" from a ready thread.  Admission
    replay needs that distinction: a reserved directory with no status file
    is an empty reservation, not accepted work.
    """
    return os.path.isfile(_status_path(tid))


def _get_status(tid: str) -> dict:
    path = _status_path(tid)
    if not os.path.isfile(path):
        return {"stage": "ready"}
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {"stage": "ready"}


def _set_status(tid: str, stage: str, *, mark_unseen: bool = True, **kwargs) -> None:
    _atomic_write(_status_path(tid), json.dumps({"stage": stage, **kwargs}))
    # A quiet ready result skips only its own new marker. Existing unread
    # attention remains until the page is opened. Approvals always mark new.
    if stage == "awaiting_approval" or (stage == "ready" and mark_unseen):
        _mark_unseen_response(tid)


# --- Per-turn timing (completed human→AI elapsed) -------------------------
# A per-thread sidecar keyed by human-message ordinal → elapsed seconds (int), the
# durations shown as badges on completed replies. Separate from status.json (which holds
# only the single CURRENT status and drops started_at at ready) because it must carry N
# completed-turn durations; separate from the messages/checkpoint (langchain messages have
# no timestamp, and stamping them would touch assist/thread.py + break the render tests).
# Mirrors the merge_conflict.json trio: written off-loop by _process_message's success
# exits, read on-loop by render_thread (a bare missing-ok read, no lock — same as
# _get_status / _get_conflict). One writer per tid (THREAD_QUEUE + serial resume), and
# _atomic_write makes a concurrent render-read see the whole old or whole new file.
def _timings_path(tid: str) -> str:
    return os.path.join(MANAGER.thread_dir(tid), "turn_timings.json")


def _get_timings(tid: str) -> dict:
    """Map of human-message ordinal (str) → elapsed seconds (int). {} if missing/corrupt.

    Validates the parsed value is a dict: a syntactically-valid but wrong-shaped file
    (a bare number/bool/list/string) parses fine but would break the on-loop render's
    ``str(ord) in timings`` / index — so anything non-dict degrades to {} (no badges)."""
    path = _timings_path(tid)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path) as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        # Enforce the {ordinal: number} contract so a malformed value (e.g. {"1": "oops"})
        # can't reach _format_elapsed's int(round(...)) and crash the on-loop render.
        return {k: v for k, v in data.items() if isinstance(v, (int, float))}
    except Exception:
        return {}


def _append_timing(tid: str, ordinal: int, seconds: float) -> None:
    """Record one completed turn's elapsed. Read-modify-write of the small dict; off-loop."""
    timings = _get_timings(tid)
    timings[str(ordinal)] = round(seconds)
    _atomic_write(_timings_path(tid), json.dumps(timings))


# --- "unseen AI response" badge state -------------------------------------
# A completed turn normally marks its response/draft unseen until the user
# OPENS that thread's page. A quiet ready result skips adding this marker but
# leaves any earlier marker intact. Two representations of
# the one bit, kept in sync (see docs/2026-07-03-unread-badge.org):
#   - a marker file per thread (durable — survives restart),
#   - the _UNSEEN set (the badge READ PATH — render_index tests membership per row,
#     O(1), no FS stat; Pierre's cache to keep list page-loads fast).
# Read-receipt identities distinguish repeated marks, including urgent-only updates.
# The short lock pairs marker/set mutations with conditional phone acknowledgments;
# history and Git reads never run under it. Cache reads remain O(1).
_NOTIFICATION_LOCK = threading.RLock()
_NOTIFICATION_EPOCH = secrets.token_hex(16)
_NOTIFICATION_REVISIONS: dict[str, str] = {}


def _notification_revision(tid: str) -> str:
    """Return the opaque read-receipt identity, including after process restart."""
    with _NOTIFICATION_LOCK:
        return _NOTIFICATION_REVISIONS.get(tid, _NOTIFICATION_EPOCH)


_UNSEEN: set[str] = set()


def _unseen_path(tid: str) -> str:
    return os.path.join(MANAGER.thread_dir(tid), "unseen_response")


def _mark_unseen_response(tid: str) -> None:
    """Record an AI response the user hasn't seen: the live set + an idempotent
    marker file (existence is the whole signal — touch, tolerate exists)."""
    with _NOTIFICATION_LOCK:
        _NOTIFICATION_REVISIONS[tid] = secrets.token_hex(16)
        _UNSEEN.add(tid)
        # The durable marker is BEST-EFFORT: this runs in the terminal path (via
        # _set_status on ready/awaiting_approval), so a file-write OSError must NEVER
        # propagate and flip an otherwise-successful turn to error. The in-memory set
        # carries the badge this session; on write failure we just lose restart-survival.
        try:
            open(_unseen_path(tid), "w").close()
        except OSError:
            pass


def _clear_unseen_response(tid: str) -> None:
    """Mark ``tid`` seen (its page was opened): drop the set entry + the marker.
    Missing-ok unlink paired with the in-memory flag under the marker lock."""
    with _NOTIFICATION_LOCK:
        _UNSEEN.discard(tid)
        # Missing files and durable-marker failures must not fail a thread view.
        try:
            os.remove(_unseen_path(tid))
        except OSError:
            pass


def _has_unseen_response(tid: str) -> bool:
    return tid in _UNSEEN


def load_unseen_cache() -> None:
    """Rebuild _UNSEEN from the on-disk markers at startup, so a scheduled/SMS
    response's badge survives a restart.  One stat per thread, once.  A true
    REBUILD — clears first, so it's idempotent and drops stale entries if ever
    re-invoked with a non-empty set."""
    _UNSEEN.clear()
    for tid in MANAGER.list():
        try:
            if os.path.isfile(_unseen_path(tid)):
                _UNSEEN.add(tid)
                _NOTIFICATION_REVISIONS[tid] = secrets.token_hex(16)
        except OSError:
            pass  # a per-thread dir hiccup must not abort startup


# --- "urgent" (agent notify-flagged) badge state --------------------------
# The notify() agent tool flags a thread URGENT — a STRONGER signal than v1's
# "unseen".  Same durable-marker + in-memory-set + startup-rebuild pattern as
# _UNSEEN, sharing its marker mutation lock and read-receipt identity.
# Read path: _has_urgent (the thread-list "urgent" pill).
_URGENT: set[str] = set()


def _urgent_path(tid: str) -> str:
    return os.path.join(MANAGER.thread_dir(tid), "urgent_response")


def _phone_alert(tid: str) -> dict | None:
    """Read a bounded reasoned marker; empty legacy badges have no phone alert."""
    try:
        with open(_urgent_path(tid)) as source:
            raw = source.read(2049)
    except FileNotFoundError:
        return None
    if not raw.strip():
        return None
    value = json.loads(raw)
    if (len(raw) > 2048 or not isinstance(value, dict)
            or not isinstance(value.get('id'), str) or len(value['id']) != 32
            or any(char not in '0123456789abcdef' for char in value['id'])
            or not valid_reason(value.get('reason')) or not isinstance(value.get('phone_ack'), bool)):
        raise ValueError('invalid phone alert marker')
    return value


def _mark_urgent(tid: str, reason: str | None = None) -> str:
    """Persist one reasoned phone alert per urgent cycle; legacy badge callers remain valid."""
    if reason is not None and not valid_reason(reason):
        raise ValueError('invalid phone alert reason')
    with _NOTIFICATION_LOCK:
        if reason is not None:
            previous = _phone_alert(tid)
            value = previous or {'id': secrets.token_hex(16), 'phone_ack': False}
            value['reason'] = reason
            _atomic_write(_urgent_path(tid), json.dumps(value, ensure_ascii=False), create_parent=False)
            result = ('handled' if value['phone_ack'] else 'pending') if previous else 'queued'
        else:
            # Existing non-notify badge callers do not invent a reason or buzz.
            try:
                if not os.path.exists(_urgent_path(tid)):
                    _atomic_write(_urgent_path(tid), '', create_parent=False)
            except OSError:
                pass  # Legacy badge-only callers remain best effort.
            result = 'pending'
        _NOTIFICATION_REVISIONS[tid] = secrets.token_hex(16)
        _URGENT.add(tid)
        return result


_PHONE_NOTIFICATION_CURSOR = ""


def _phone_notifications() -> dict:
    """Rotate bounded pending batches so a failed phone receipt cannot starve others."""
    global _PHONE_NOTIFICATION_CURSOR
    with _NOTIFICATION_LOCK:
        pending = []
        ordered = sorted(_URGENT)
        ordered = ([tid for tid in ordered if tid > _PHONE_NOTIFICATION_CURSOR]
                   + [tid for tid in ordered if tid <= _PHONE_NOTIFICATION_CURSOR])
        for tid in ordered:
            _PHONE_NOTIFICATION_CURSOR = tid
            try:
                value = _phone_alert(tid)
            except (OSError, ValueError):
                continue
            if value is not None and not value['phone_ack']:
                pending.append({'thread_id': tid, 'id': value['id'], 'reason': value['reason']})
                if len(pending) == 16:
                    break
        return {'notifications': pending}


def _ack_phone_notification(tid: str, notification_id: str) -> dict:
    """Acknowledge only this current cycle, never recreate a cleared or newer alert."""
    with _NOTIFICATION_LOCK:
        value = _phone_alert(tid)
        if value is None or value['id'] != notification_id:
            return {'acknowledged': False}
        if not value['phone_ack']:
            value['phone_ack'] = True
            _atomic_write(_urgent_path(tid), json.dumps(value, ensure_ascii=False), create_parent=False)
        return {'acknowledged': True}


def _clear_urgent(tid: str) -> bool:
    """Clear the durable urgent cycle before memory; return false on storage failure."""
    with _NOTIFICATION_LOCK:
        try:
            os.remove(_urgent_path(tid))
        except FileNotFoundError:
            pass
        except OSError:
            return False
        _URGENT.discard(tid)
        return True


def _has_urgent(tid: str) -> bool:
    return tid in _URGENT


def load_urgent_cache() -> None:
    """Rebuild _URGENT from the on-disk markers at startup (mirror of
    load_unseen_cache) — a notify-flagged urgent survives a restart."""
    _URGENT.clear()
    for tid in MANAGER.list():
        try:
            if os.path.isfile(_urgent_path(tid)):
                _URGENT.add(tid)
                _NOTIFICATION_REVISIONS[tid] = secrets.token_hex(16)
        except OSError:
            pass


def _thread_title(tid: str) -> str:
    """Display title for a thread; placeholder if still initializing."""
    status = _get_status(tid)
    if status.get("stage") in BUSY_STAGES:
        if status.get("origin") == "continuation":
            # A background follow-up turn: the pending text is the AGENT's task
            # note, not the user's words — show the thread's real description.
            # CACHE/FILE READ ONLY, never get_cached_description's generating
            # path: this runs on the event loop while the single LLM slot is
            # GUARANTEED busy (the continuation turn holds it) — a cache-miss
            # generation here would park the whole server behind that turn.
            if tid in DESCRIPTION_CACHE:
                return DESCRIPTION_CACHE[tid]
            try:
                with open(os.path.join(MANAGER.thread_dir(tid),
                                       "description.txt")) as f:
                    return f.read()
            except OSError:
                return "Following up..."
        pending = (status.get("pending_message") or "").strip()
        if pending:
            short = pending.splitlines()[0]
            return short[:60] + ("..." if len(short) > 60 or len(pending) > len(short) else "")
        return "New thread"
    return get_cached_description(tid)


def get_cached_description(tid: str) -> str:
    """Get thread description from cache, or read from FS and cache if miss."""
    if tid in DESCRIPTION_CACHE:
        return DESCRIPTION_CACHE[tid]

    # Cache miss - read the saved description, else generate one (which also
    # writes + caches it via set_description, so the two write paths stay one).
    try:
        description_file = os.path.join(MANAGER.thread_dir(tid), "description.txt")
        if os.path.isfile(description_file):
            with open(description_file, 'r') as f:
                DESCRIPTION_CACHE[tid] = f.read()
        elif (engine := read_thread_engine(MANAGER.thread_dir(tid)).name) in {"pi", "hermes"}:
            return "Pi thread" if engine == "pi" else "Hermes thread"
        else:
            set_description(tid, MANAGER.get(tid).description())
        return DESCRIPTION_CACHE[tid]
    except Exception:
        return tid


def set_description(tid: str, description: str) -> None:
    """Persist a user-set thread description (the displayed title) and refresh
    the cache. Because ``get_cached_description`` only generates when
    description.txt is ABSENT, a value written here is never auto-regenerated —
    the rename sticks across later turns."""
    with DESCRIPTION_LOCK:
        _write_description(tid, description)


def set_description_if_absent(tid: str, description: str) -> bool:
    """Persist an initial title only when no user or system title exists yet."""
    with DESCRIPTION_LOCK:
        path = os.path.join(MANAGER.thread_dir(tid), "description.txt")
        if os.path.exists(path):
            return False
        try:
            _write_description(tid, description)
        except FileNotFoundError:
            return False  # deletion won; never recreate a thread for its title
        return True


def _write_description(tid: str, description: str) -> None:
    """Write one caller-authorized title while holding ``DESCRIPTION_LOCK``."""
    _atomic_write(os.path.join(MANAGER.thread_dir(tid), "description.txt"), description,
                  create_parent=False)
    DESCRIPTION_CACHE[tid] = description


THREAD_ASSISTANTS = ("general-agent", "dispatch-agent")


def set_thread_assistant(tid: str, assistant: str) -> None:
    """Stamp a thread's assistant identity once, at creation.

    Immutable by construction: a thread never changes assistant later, and
    the single-dispatch-thread invariant is enforced at the UI layer.
    """
    _atomic_write(os.path.join(MANAGER.thread_dir(tid), "assistant.txt"),
                  assistant, create_parent=False)


def thread_assistant(tid: str) -> str:
    """The thread's assistant; ``general-agent`` when unstamped or unknown.

    A missing or unreadable sidecar is the ordinary no-assistant thread.
    """
    try:
        with open(os.path.join(MANAGER.thread_dir(tid), "assistant.txt")) as f:
            value = f.read().strip()
    except OSError:
        return "general-agent"
    return value if value in THREAD_ASSISTANTS else "general-agent"


def _dispatch_record_path(dispatcher_tid: str, dispatch_key: str) -> str:
    return os.path.join(MANAGER.thread_dir(dispatcher_tid), "dispatches",
                        hashlib.sha256(dispatch_key.encode()).hexdigest()[:32]
                        + ".json")


def dispatch_record(dispatcher_tid: str, dispatch_key: str) -> dict | None:
    """The dispatcher's record for one dispatch key; ``None`` when absent.

    A turn run whose key has no record never wakes anyone through that key.
    A same-work continuation (which carries no key, or only its own
    unregistered one) is resolved through ``dispatch_records_for_thread``
    instead, and startup reconciliation replays every record whose logical
    work reached a terminal run.
    """
    try:
        with open(_dispatch_record_path(dispatcher_tid, dispatch_key)) as f:
            record = json.load(f)
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def dispatchers_of(dispatch_key: str) -> list[str]:
    """Every thread whose dispatch registry records ``dispatch_key``.

    The wake hook knows the finishing target run, not its dispatcher, so it
    scans registries; the key is globally unique (it embeds the dispatcher's
    work id), so at most one registry matches.
    """
    found = []
    for candidate in MANAGER.list():
        if os.path.isfile(_dispatch_record_path(candidate, dispatch_key)):
            found.append(candidate)
    return found


def record_dispatch(dispatcher_tid: str, dispatch_key: str, target_tid: str,
                    target_run_id: str) -> None:
    """Record a dispatch in the dispatcher's registry.

    One file per key, so concurrent fan-out dispatches from one dispatcher
    never read-modify-write a shared registry.  The record is written as
    soon as the target's run exists, before the target is scheduled to
    execute; the crash gap between persisting the run and writing the
    record is recovered by the replay path, which restores the association
    and reconciles any settled logical work.  A wake lost between the
    target's terminal write and the hook is replayed by startup
    reconciliation, and a same-work continuation resolves its association
    through this record rather than by copying the key.

    The registry is owned by the dispatcher's lifetime: the registry
    directory is created here non-recursively under the already-existing
    dispatcher, and the leaf is published with ``create_parent=False``.
    A dispatcher deleted between the check and the creation surfaces as
    ``FileNotFoundError`` from the mkdir instead of being resurrected by
    a recursive parent create.
    """
    if not os.path.isdir(MANAGER.thread_dir(dispatcher_tid)):
        raise FileNotFoundError(
            f"dispatcher {dispatcher_tid} has no thread directory; its "
            "dispatch registry died with it")
    registry_dir = os.path.dirname(
        _dispatch_record_path(dispatcher_tid, dispatch_key))
    try:
        os.mkdir(registry_dir)
    except FileExistsError:
        pass
    _atomic_write(_dispatch_record_path(dispatcher_tid, dispatch_key),
                  json.dumps({"dispatch_key": dispatch_key,
                              "target_tid": target_tid,
                              "target_run_id": target_run_id,
                              "created_at": datetime.now().isoformat(timespec="seconds")}),
                  create_parent=False)


def _each_dispatch_record():
    """Yield ``(dispatcher_tid, record)`` for every registry record on disk.

    The record file name hashes the dispatch key, so the key itself is
    recovered from the record body; a malformed or unreadable record is
    skipped.  The file name is the only index, so resolving a target back to
    its dispatcher is a scan — the registry is read on the completion path,
    never the hot turn path.
    """
    for dispatcher in MANAGER.list():
        directory = os.path.join(MANAGER.thread_dir(dispatcher), "dispatches")
        try:
            names = os.listdir(directory)
        except OSError:
            continue
        for name in sorted(names):
            path = os.path.join(directory, name)
            if not name.endswith(".json") or not os.path.isfile(path):
                continue
            try:
                with open(path) as f:
                    record = json.load(f)
            except (OSError, ValueError):
                continue
            if (isinstance(record, dict) and record.get("dispatch_key")
                    and record.get("target_tid") and record.get("target_run_id")):
                yield dispatcher, record


def dispatch_records_for_thread(target_tid: str) -> list[tuple[str, dict]]:
    """Every ``(dispatcher, record)`` whose registry points at this target.

    A same-work continuation (fairness handoff, restart recovery, approval
    slice) carries no dispatch key or only its own unregistered one, so the
    completion hook resolves the association through the registry instead.
    """
    return [(dispatcher, record) for dispatcher, record in _each_dispatch_record()
            if record.get("target_tid") == target_tid]


def iter_dispatch_records() -> list[tuple[str, dict]]:
    """Every ``(dispatcher, record)`` in the registries, for startup
    reconciliation of wakes lost between a terminal write and the hook."""
    return list(_each_dispatch_record())


def _recover_interrupted_threads() -> None:
    """Worker-thread startup migration + recovery queueing.

    Run-store locks, legacy-journal reads, and checkpoint inspection are blocking, so
    lifespan invokes this function through ``run_in_threadpool`` before serving. A
    running busy status is first projected to paused so a live submit cannot outrun
    the recovered head. ``initializing`` and ``cloning`` stay intact: they record
    that the accepted first Run still needs its repository setup.
    ``queue_recovery_runs`` then imports legacy tickets and queues durable work in
    dependency order.
    """
    from manage.web.threads import queue_recovery_runs
    for tid in MANAGER.list():
        status = _get_status(tid)
        if (status.get("stage") in BUSY_STAGES
                and status.get("stage") not in {"initializing", "cloning"}):
            _set_status(tid, "paused",
                        **{k: v for k, v in status.items() if k != "stage"})
    queue_recovery_runs()


def _verify_shutdown_sandboxes() -> None:
    """Refuse exit while this process retains a sandbox or browser session."""
    if SandboxManager._containers:
        raise RuntimeError("sandbox generation still tracked")
    from assist.browser.manager import BrowserManager
    if BrowserManager._sessions:
        raise RuntimeError("browser session still tracked")


async def _hold_unsafe_shutdown(error: Exception) -> None:
    """A failed shutdown prerequisite leaves the process alive for recovery."""
    reason = str(error)[:256]
    if reason not in {"sandbox generation still tracked", "browser session still tracked"}:
        reason = "details withheld"
    logging.getLogger(__name__).critical(
        "Intentional stop withheld: %s: %s; inspect retained sandbox and browser state",
        type(error).__name__, reason)
    never = asyncio.Event()
    while True:
        try:
            await never.wait()
        except asyncio.CancelledError:
            logging.getLogger(__name__).critical("Unsafe shutdown cancellation ignored")


@asynccontextmanager
async def lifespan(app: FastAPI):
    RUN_GATE.reopen()
    # Ensure thread root exists at startup
    os.makedirs(ROOT, exist_ok=True)
    # Confirm old-process sandbox removal before recovery or listener admission.
    await run_in_threadpool(SandboxManager.reap_orphans, MANAGER.root_dir)

    # Recover threads a previous server run left busy, instead of erroring them
    # (extracted so the test pins the REAL scan, not a copy).
    from manage.web.threads import start_scheduler, stop_scheduler
    from manage.voice.service import VoiceConfig, VoiceService
    from manage.voice.wire import configure_call_runner
    try:
        config = VoiceConfig.from_environ()
    except ValueError as exc:
        logging.getLogger(__name__).error("voice runner disabled: %s", exc)
        config = None
    configure_call_runner(VoiceService(config) if config else None)
    await run_in_threadpool(_recover_interrupted_threads)

    # Populate description cache at startup
    for tid in MANAGER.list():
        get_cached_description(tid)
    # Rebuild the "unseen AI response" badge cache from on-disk markers, so a
    # scheduled/SMS response's badge survives a restart.
    load_unseen_cache()
    load_urgent_cache()
    # Worker ownership and recovery scan touch the private capture filesystem.
    # Keep them out of the single-worker event loop just like shutdown below.
    await anyio.to_thread.run_sync(
        CAPTURE_WORKER.start, limiter=CAPTURE_THREAD_LIMITER)
    # Start the schedule poll loop + the serial worker that drains recovery jobs.
    start_scheduler()
    try:
        yield
    finally:
        configure_call_runner(None)
        try:
            # Uvicorn has closed admission and awaited full ASGI BackgroundTasks.
            # The scheduler and geo callbacks can still create Runs off-loop.
            await run_in_threadpool(stop_scheduler)
            await run_in_threadpool(RUN_GATE.close_when_idle)
            from assist.browser.manager import BrowserManager
            await run_in_threadpool(BrowserManager.cleanup_all)
            await run_in_threadpool(SandboxManager.cleanup_all)
            await run_in_threadpool(_verify_shutdown_sandboxes)
        except Exception as error:
            await _hold_unsafe_shutdown(error)
        try:
            await anyio.to_thread.run_sync(
                CAPTURE_WORKER.stop, limiter=CAPTURE_THREAD_LIMITER)
        except Exception:
            logging.getLogger(__name__).warning("capture worker shutdown failed", exc_info=True)
        # Close shared resources (e.g., sqlite connection) to avoid leaks
        try:
            MANAGER.close()
        except Exception:
            pass
