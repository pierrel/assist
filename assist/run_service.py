"""Durable Agent Protocol-shaped runs.

A persisted ``pending`` run is the dispatch acceptance commit. A direct owner
event may first be ``revocation_pending`` while browser safety reset completes.
Dispatch queues and web status are projections of this store.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import stat
import threading
import uuid
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from typing import Literal

from assist.backlog import PendingMessage
from assist.record_store import PerThreadJsonStore, RecordNotFound


RunStatus = Literal[
    "revocation_pending", "pending", "running", "success", "error", "timeout", "interrupted",
    "cancelled", "awaiting_approval",
]
RunMode = Literal["turn", "child"]
CancelCleanup = Literal["pending", "complete"]
ObservationToken = tuple[int, int, int, int, int]

RUNS_FILE = "runs.json"
JOB_ACTIVE_LIMIT_MS = 8 * 60 * 60 * 1000
# ``interrupted`` is terminal for that protocol invocation. Logical work continues in
# a new run sharing work_id; recovery still reconciles interrupted parents explicitly.
NONTERMINAL_STATUSES = frozenset({"revocation_pending", "pending", "running"})
AWAITING_APPROVAL_STATUSES = frozenset({"awaiting_approval"})
TERMINAL_STATUSES = frozenset(
    {"success", "error", "timeout", "interrupted", "cancelled"})
_STATUSES = NONTERMINAL_STATUSES | AWAITING_APPROVAL_STATUSES | TERMINAL_STATUSES
_MODES = frozenset({"turn", "child"})


class RunNotFound(RecordNotFound):
    """No run with the requested id exists on the thread."""


class InvalidRunTransition(ValueError):
    """A requested status change is not valid for the run's current state."""


class RunStoreUnavailable(RuntimeError):
    """The durable Run store could not provide a readable or writable snapshot."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


ApprovalState = Literal["pending", "accepted", "rejected", "consumed", "completed"]


@dataclass(frozen=True)
class Approval:
    """One immutable review/decision identity with a checkpoint-backed lifecycle.

    The parked Run owns proposal revisions. Execution slices reference ``id``;
    status cards and dispatch keys do not authorize checkpoint resumption.
    Completion describes the continuation, not success of an external effect.
    """

    id: str
    thread_id: str
    work_id: str
    owner_run_id: str
    interrupt_id: str | None
    checkpoint_id: str | None
    checkpoint_ns: str
    action: dict
    requests: tuple[dict, ...]
    proposal: dict
    state: ApprovalState = "pending"
    decision: dict | None = None
    decisions: tuple[dict, ...] = ()
    proposal_id: str | None = None
    legacy_binding: bool = False
    accepted_run_id: str | None = None
    execution_run_id: str | None = None
    consumed_checkpoint_id: str | None = None
    completed_checkpoint_id: str | None = None
    recovery_checkpoint_id: str | None = None
    blocked_reason: str | None = None
    outcome: str | None = None

    @classmethod
    def from_dict(cls, value: dict) -> "Approval":
        if value.get("state") not in {"pending", "accepted", "rejected", "consumed", "completed"}:
            raise ValueError("invalid approval state")
        data = dict(value)
        for name in ("id", "thread_id", "work_id", "owner_run_id"):
            Run._required_opaque_id(data.get(name), "approval " + name)
        for name in ("interrupt_id", "checkpoint_id", "proposal_id", "accepted_run_id", "execution_run_id",
                     "consumed_checkpoint_id", "completed_checkpoint_id", "recovery_checkpoint_id"):
            Run._optional_opaque_id(data.get(name), "approval " + name)
        if not isinstance(data.get("checkpoint_ns"), str):
            raise ValueError("invalid approval checkpoint namespace")
        for name in ("action", "proposal"):
            if not isinstance(data.get(name), dict):
                raise ValueError("invalid approval " + name)
        for name in ("requests", "decisions"):
            if not isinstance(data.get(name), list | tuple) or any(
                    not isinstance(item, dict) for item in data[name]):
                raise ValueError("invalid approval " + name)
            data[name] = tuple(data[name])
        if not isinstance(data["action"].get("name"), str) or not isinstance(
                data["action"].get("args"), dict):
            raise ValueError("invalid approval action")
        if not isinstance(data.get("legacy_binding", False), bool):
            raise ValueError("invalid approval legacy binding")
        Run._optional_mapping(data.get("decision"), "approval decision")
        for name in ("blocked_reason", "outcome"):
            Run._optional_text(data.get(name), "approval " + name)
        return cls(**data)


@dataclass(frozen=True)
class Run:
    """One durable unit of agent work.

    Execution context is explicit rather than an open-ended metadata mapping so
    callers cannot select an undeclared tool profile or host resource.
    """

    thread_id: str
    assistant_id: str
    text: str | None
    id: str
    work_id: str
    status: RunStatus
    mode: RunMode
    parent_thread_id: str | None
    parent_run_id: str | None
    dispatch_key: str | None
    sender: str | None
    rider: dict | None
    origin: str | None
    resume: bool
    resume_decision: dict | None
    pending_text: str | None
    active_ms: float
    consumed_by: str | None
    error: str | None
    result: str | None
    multitask_strategy: str
    created_at: str
    updated_at: str
    # For delegate slices only: brief-form URLs canonically matched to owner Runs
    # already accepted at admission, without added or changed userinfo.
    delegate_user_urls: tuple[str, ...] = ()
    # Private host-side location snapshot for this visible run. It is excluded
    # from protocol responses and is only reconstructed into tool configuration.
    location: dict | None = None
    # A cancellation receipt belongs to the immutable accepted handle, not a
    # successor slice.  Its absence keeps historical records unchanged.
    cancel_cleanup: CancelCleanup | None = None
    # Only a directly admitted human turn mints its own immutable Run ID here.
    # A same-work successor may carry that ID; synthetic follow-ups do not.
    user_event_id: str | None = None
    # Direct-owner events have a durable per-thread ordering sequence. Historical
    # Runs without this field retain zero and cannot outrank a new event.
    admission_sequence: int = 0
    # Host-admitted steering targets an existing logical execution. Unlike
    # consumed_by, this is recorded before a model/checkpoint receives it.
    interjection_work_id: str | None = None
    revocation_retry_at: str | None = None
    browser_reset_notice: bool = False
    browser_reset_run_id: str | None = None
    # A cancelled held phone Run still owes exact browser teardown before
    # cancellation cleanup may dispatch a follower.
    browser_cancel_reset: bool = False
    quiet_requested: bool = False
    approval_id: str | None = None
    approvals: tuple[Approval, ...] = ()
    # The exact diff accepted by a web review, checked again after Git preflight.
    review_snapshot: dict | None = None

    # Host-only original-job identity and exclusive queue budget. Historical Runs
    # have no identity and are not retroactively charged at deployment.
    job_root: tuple[str, str] | None = None
    job_active_ms: float = 0.0
    job_stopped: bool = False

    _MAX_OPAQUE_ID_CHARS = 256

    @staticmethod
    def _required_opaque_id(value: object, name: str) -> str:
        """Return one bounded durable identifier without coercing corrupt values."""
        if (not isinstance(value, str) or not value
                or len(value) > Run._MAX_OPAQUE_ID_CHARS):
            raise ValueError(f"invalid {name}")
        return value

    @staticmethod
    def _optional_opaque_id(value: object, name: str) -> str | None:
        """Return an absent or bounded durable identifier without coercion."""
        if value is None or value == "":
            return None
        return Run._required_opaque_id(value, name)

    @staticmethod
    def _optional_text(value: object, name: str) -> str | None:
        """Accept only persisted text, never a lossy string coercion."""
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError(f"invalid {name}")
        return value

    @staticmethod
    def _optional_mapping(value: object, name: str) -> dict | None:
        """Accept only the map shape dispatch later dereferences."""
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ValueError(f"invalid {name}")
        return dict(value)

    @staticmethod
    def _validated_review_snapshot(value: object) -> dict:
        """Reject a corrupt review identity instead of silently losing its fence."""
        if (not isinstance(value, dict)
                or set(value) != {"base_oid", "head_oid", "diff_digest"}):
            raise ValueError("invalid review snapshot")
        for name, length in (("base_oid", 40), ("head_oid", 40),
                             ("diff_digest", 64)):
            item = value[name]
            if not isinstance(item, str) or re.fullmatch(rf"[0-9a-f]{{{length}}}", item) is None:
                raise ValueError("invalid review snapshot")
        return dict(value)

    def to_dict(self) -> dict:
        value = asdict(self)
        if self.job_root is None:
            value.pop("job_root")
        if not self.job_active_ms:
            value.pop("job_active_ms")
        if not self.job_stopped:
            value.pop("job_stopped")
        if not self.delegate_user_urls:
            value.pop("delegate_user_urls")
        if self.location is None:
            value.pop("location")
        if self.cancel_cleanup is None:
            value.pop("cancel_cleanup")
        if self.user_event_id is None:
            value.pop("user_event_id")
        if self.admission_sequence == 0:
            value.pop("admission_sequence")
        if self.interjection_work_id is None:
            value.pop("interjection_work_id")
        if self.revocation_retry_at is None:
            value.pop("revocation_retry_at")
        if not self.browser_reset_notice:
            value.pop("browser_reset_notice")
        if self.browser_reset_run_id is None:
            value.pop("browser_reset_run_id")
        if not self.browser_cancel_reset:
            value.pop("browser_cancel_reset")
        if not self.quiet_requested:
            value.pop("quiet_requested")
        if self.approval_id is None:
            value.pop("approval_id")
        if self.review_snapshot is None:
            value.pop("review_snapshot")
        if not self.approvals:
            value.pop("approvals")
        return value

    @staticmethod
    def from_dict(value: dict) -> "Run":
        if not isinstance(value, dict):
            raise TypeError("run record must be an object")
        if value.get("status") not in _STATUSES:
            raise ValueError(f"invalid run status: {value.get('status')!r}")
        if value.get("mode", "turn") not in _MODES:
            raise ValueError(f"invalid run mode: {value.get('mode')!r}")
        cancel_cleanup = value.get("cancel_cleanup")
        if cancel_cleanup not in {None, "pending", "complete"}:
            raise ValueError(f"invalid cancellation cleanup: {cancel_cleanup!r}")
        quiet_requested = value.get("quiet_requested", False)
        if not isinstance(quiet_requested, bool):
            raise ValueError("invalid quiet request")
        delegate_user_urls = value.get("delegate_user_urls") or ()
        if (not isinstance(delegate_user_urls, list | tuple)
                or any(not isinstance(url, str) or len(url) > 4096
                       for url in delegate_user_urls)):
            raise ValueError("invalid delegate user URLs")
        active_ms = value.get("active_ms", 0.0)
        if (isinstance(active_ms, bool) or not isinstance(active_ms, int | float)
                or not math.isfinite(active_ms) or active_ms < 0):
            raise ValueError("invalid active milliseconds")
        job_root = value.get("job_root")
        if job_root is not None:
            if not isinstance(job_root, (tuple, list)) or len(job_root) != 2:
                raise ValueError("invalid job root")
            job_root = (Run._required_opaque_id(job_root[0], "job root thread"),
                        Run._required_opaque_id(job_root[1], "job root run"))
        job_active_ms = value.get("job_active_ms", 0.0)
        if (isinstance(job_active_ms, bool) or not isinstance(job_active_ms, (float, int))
                or not math.isfinite(job_active_ms) or job_active_ms < 0):
            raise ValueError("invalid job active milliseconds")
        job_stopped = value.get("job_stopped", False)
        if not isinstance(job_stopped, bool):
            raise ValueError("invalid job stopped flag")
        resume = value.get("resume", False)
        if not isinstance(resume, bool):
            raise ValueError("invalid resume flag")
        sequence = value.get("admission_sequence", 0)
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise ValueError("invalid admission sequence")
        browser_reset_notice = value.get("browser_reset_notice", False)
        if not isinstance(browser_reset_notice, bool):
            raise ValueError("invalid browser reset notice")
        browser_cancel_reset = value.get("browser_cancel_reset", False)
        if not isinstance(browser_cancel_reset, bool):
            raise ValueError("invalid browser cancellation reset")
        return Run(
            thread_id=Run._required_opaque_id(value["thread_id"], "thread id"),
            assistant_id=Run._required_opaque_id(value["assistant_id"], "assistant id"),
            text=Run._optional_text(value.get("text"), "text"),
            id=Run._required_opaque_id(value["id"], "run id"),
            work_id=Run._required_opaque_id(
                value.get("work_id") or value["id"], "work id"),
            status=value["status"],
            mode=value.get("mode", "turn"),
            parent_thread_id=Run._optional_opaque_id(
                value.get("parent_thread_id"), "parent thread id"),
            parent_run_id=Run._optional_opaque_id(value.get("parent_run_id"), "parent run id"),
            dispatch_key=Run._optional_opaque_id(value.get("dispatch_key"), "dispatch key"),
            sender=Run._optional_opaque_id(value.get("sender"), "sender"),
            rider=Run._optional_mapping(value.get("rider"), "rider"),
            origin=Run._optional_opaque_id(value.get("origin"), "origin"),
            resume=resume,
            resume_decision=Run._optional_mapping(
                value.get("resume_decision"), "resume decision"),
            pending_text=Run._optional_text(value.get("pending_text"), "pending text"),
            active_ms=float(active_ms), job_root=job_root,
            job_active_ms=float(job_active_ms), job_stopped=job_stopped,
            consumed_by=Run._optional_opaque_id(value.get("consumed_by"), "consumed by"),
            error=Run._optional_text(value.get("error"), "error"),
            result=Run._optional_text(value.get("result"), "result"),
            multitask_strategy=Run._required_opaque_id(
                value.get("multitask_strategy", "enqueue"), "multitask strategy"),
            created_at=Run._required_opaque_id(value["created_at"], "created at"),
            updated_at=Run._required_opaque_id(value["updated_at"], "updated at"),
            delegate_user_urls=tuple(delegate_user_urls),
            location=Run._optional_mapping(value.get("location"), "location"),
            cancel_cleanup=cancel_cleanup,
            user_event_id=Run._optional_opaque_id(
                value.get("user_event_id"), "user event id"),
            admission_sequence=sequence,
            interjection_work_id=Run._optional_opaque_id(
                value.get("interjection_work_id"), "interjection work id"),
            revocation_retry_at=Run._optional_text(
                value.get("revocation_retry_at"), "revocation retry at"),
            browser_reset_notice=browser_reset_notice,
            browser_reset_run_id=Run._optional_opaque_id(
                value.get("browser_reset_run_id"), "browser reset run id"),
            browser_cancel_reset=browser_cancel_reset,
            quiet_requested=quiet_requested,
            approval_id=Run._optional_opaque_id(value.get("approval_id"), "approval id"),
            approvals=tuple(Approval.from_dict(item) for item in value.get("approvals", ())),
            review_snapshot=(Run._validated_review_snapshot(value["review_snapshot"])
                             if "review_snapshot" in value else None),
        )


def browser_reset_owed(run: Run) -> bool:
    """Whether this journal entry still fences later same-thread work."""
    return (run.status == "revocation_pending" or
            (run.status == "cancelled" and run.browser_cancel_reset
             and run.cancel_cleanup == "pending"))


_TRANSITIONS: dict[RunStatus, frozenset[RunStatus]] = {
    "revocation_pending": frozenset({"pending", "cancelled", "error"}),
    # ``pending -> success`` is the interjection handoff: the accepted follower is
    # checkpointed into the active run, then terminalized with ``consumed_by`` so a
    # restart can never dispatch it as a second answer.
    "pending": frozenset({"running", "success", "timeout", "cancelled"}),
    "running": frozenset({"pending", "success", "error", "timeout",
                           "interrupted", "cancelled", "awaiting_approval"}),
    # A protocol run that interrupts never becomes running again. Resumption creates a
    # NEW run on the same thread with the same logical work_id.
    "interrupted": frozenset({"cancelled"}),
    # A resolution starts a NEW execution slice. The parked invocation remains
    # parked while its owned Approval record tracks the decision's lifecycle.
    "awaiting_approval": frozenset({"cancelled"}),
    "success": frozenset(),
    "error": frozenset(),
    "timeout": frozenset(),
    "cancelled": frozenset(),
}


class RunService(PerThreadJsonStore[Run]):
    """Atomic per-thread run persistence and lifecycle operations."""

    FILENAME = RUNS_FILE
    NOTFOUND_EXC = RunNotFound

    def __init__(self, root_dir: str):
        super().__init__(root_dir)
        self._revisions: dict[str, int] = {}
        self._revision_lock = threading.Lock()

    def _write(self, thread_id: str, runs: list[Run]) -> None:
        """Persist RUNS before incrementing their process-local invalidation revision."""
        super()._write(thread_id, runs)

        with self._revision_lock:
            self._revisions[thread_id] = self._revisions.get(thread_id, 0) + 1

    def revision(self, thread_id: str) -> int:
        """Return THREAD-ID's process-local durable-write invalidation revision."""
        with self._revision_lock:
            return self._revisions.get(thread_id, 0)

    def list_with_revision(self, thread_id: str) -> tuple[list[Run], int]:
        """Read one durable snapshot and its invalidation revision atomically."""
        runs, revision, _token = self.list_with_revision_and_token(thread_id)
        return runs, revision

    def list_with_revision_and_token(
            self, thread_id: str
    ) -> tuple[list[Run], int, ObservationToken | None]:
        """Read one coherent durable snapshot, revision, and file observation token."""
        with self._lock:
            runs, token = self._read_with_token(thread_id)
            return runs, self.revision(thread_id), token

    @property
    def root_dir(self) -> str:
        return self._root

    @staticmethod
    def _from_dict(value: dict) -> Run:
        return Run.from_dict(value)

    @staticmethod
    def _token(metadata: os.stat_result) -> ObservationToken:
        return (metadata.st_dev, metadata.st_ino, metadata.st_size,
                metadata.st_mtime_ns, metadata.st_ctime_ns)

    @classmethod
    def _regular_token(cls, metadata: os.stat_result) -> ObservationToken:
        if not stat.S_ISREG(metadata.st_mode):
            raise RunStoreUnavailable("Run store is unavailable")
        return cls._token(metadata)

    def _open_observation_fd(self, thread_id: str) -> int:
        """Open one private durable file without following a crafted final symlink."""
        flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
        return os.open(self._path(thread_id), flags)

    def observation_token(self, thread_id: str) -> ObservationToken | None:
        """Probe one durable file in O(1), without parsing its Run history."""
        try:
            fd = self._open_observation_fd(thread_id)
        except FileNotFoundError:
            return None
        except OSError as error:
            raise RunStoreUnavailable("Run store is unavailable") from error
        try:
            return self._regular_token(os.fstat(fd))
        except OSError as error:
            raise RunStoreUnavailable("Run store is unavailable") from error
        finally:
            os.close(fd)

    def _read_with_token(self, thread_id: str) -> tuple[list[Run], ObservationToken | None]:
        """Parse one coherent no-follow snapshot, retrying one in-place mutation."""
        for _attempt in range(2):
            try:
                fd = self._open_observation_fd(thread_id)
            except FileNotFoundError:
                return [], None
            except OSError as error:
                raise RunStoreUnavailable("Run store is unavailable") from error
            try:
                before = self._regular_token(os.fstat(fd))
                with os.fdopen(fd, "r", encoding="utf-8", closefd=False) as stream:
                    values = json.load(stream)
                after = self._regular_token(os.fstat(fd))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
                raise RunStoreUnavailable("Run store is unavailable") from error
            finally:
                os.close(fd)
            if before != after:
                continue
            try:
                if not isinstance(values, list):
                    raise TypeError("run store must be a list")
                return [Run.from_dict(value) for value in values], before
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                raise RunStoreUnavailable("Run store is unavailable") from error
        raise RunStoreUnavailable("Run store is unavailable")

    def _read(self, thread_id: str) -> list[Run]:
        try:
            runs, _token = self._read_with_token(thread_id)
            return runs
        except RunStoreUnavailable:
            raise

    def create(
        self,
        thread_id: str,
        assistant_id: str,
        text: str | None,
        *,
        work_id: str | None = None,
        mode: RunMode = "turn",
        parent_thread_id: str | None = None,
        parent_run_id: str | None = None,
        dispatch_key: str | None = None,
        sender: str | None = None,
        rider: dict | None = None,
        origin: str | None = None,
        resume: bool = False,
        resume_decision: dict | None = None,
        pending_text: str | None = None,
        active_ms: float = 0.0,
        run_id: str | None = None,
        cancel_pending: bool = False,
        max_runs: int | None = None,
        max_pending: int | None = None,
        multitask_strategy: str = "enqueue",
        delegate_user_urls: tuple[str, ...] = (),
        location: dict | None = None,
        user_origin: bool = False,
        user_event_id: str | None = None,
        revocation_pending: bool = False,
        browser_reset_run_id: str | None = None,
        approval_id: str | None = None,
        review_snapshot: dict | None = None,
        interjection_work_id: str | None = None,
        job_root: tuple[str, str] | None = None,
    ) -> Run:
        """Persist a direct held event or a dispatchable pending Run."""
        if not assistant_id:
            raise ValueError("assistant_id is required")
        if active_ms < 0:
            raise ValueError("active_ms cannot be negative")
        if mode == "child" and (not parent_thread_id or not parent_run_id
                                or not dispatch_key):
            raise ValueError(
                "a child run requires parent_thread_id, parent_run_id, and dispatch_key")
        if mode == "child" and not thread_id.startswith("sub-"):
            raise ValueError("a child run requires a sub- thread id")
        if mode == "turn" and (parent_thread_id or parent_run_id):
            raise ValueError("a turn run cannot have parent fields")
        rid = run_id or uuid.uuid4().hex
        if user_origin:
            if (user_event_id is not None or mode != "turn" or origin is not None
                    or sender is not None or text is None or resume):
                raise ValueError("only a fresh direct user turn can create user provenance")
            user_event_id = rid
        if revocation_pending and not user_origin:
            raise ValueError("only a direct owner event can await browser revocation")
        if interjection_work_id is not None and (not user_origin or revocation_pending):
            raise ValueError("only a pending direct owner event can steer active work")
        now = _now()
        run = Run(
            thread_id=thread_id, assistant_id=assistant_id, text=text, id=rid,
            work_id=work_id or rid,
            status="revocation_pending" if revocation_pending else "pending", mode=mode,
            parent_thread_id=parent_thread_id, parent_run_id=parent_run_id,
            dispatch_key=dispatch_key, sender=sender,
            rider=dict(rider) if rider else None, origin=origin, resume=resume,
            resume_decision=(dict(resume_decision) if resume_decision else None),
            pending_text=pending_text,
            active_ms=float(active_ms), consumed_by=None, error=None,
            result=None,
            multitask_strategy=multitask_strategy,
            created_at=now, updated_at=now,
            delegate_user_urls=tuple(delegate_user_urls),
            location=dict(location) if location else None,
            user_event_id=user_event_id,
            interjection_work_id=interjection_work_id,
            browser_reset_run_id=browser_reset_run_id,
            approval_id=approval_id,
            review_snapshot=(Run._validated_review_snapshot(review_snapshot)
                             if review_snapshot is not None else None),
        )
        with self._lock:
            if mode == "child":
                directory = os.path.dirname(self._path(thread_id))
                marker = os.path.join(directory, ".subagent")
                new_child_directory = not os.path.exists(directory)
                if os.path.exists(directory) and not os.path.isfile(marker):
                    if os.listdir(directory):
                        raise ValueError("a child run cannot use a visible thread")
            runs = self._read(thread_id)
            if dispatch_key:
                existing = next((candidate for candidate in runs
                                 if candidate.dispatch_key == dispatch_key), None)
                if existing is not None:
                    if (existing.assistant_id != assistant_id
                            or existing.text != text or existing.mode != mode
                            or existing.parent_thread_id != parent_thread_id
                            or existing.parent_run_id != parent_run_id):
                        raise ValueError(
                            f"dispatch key conflicts with persisted run: {dispatch_key}")
                    return existing
            if cancel_pending:
                if any(candidate.status in {"running", "interrupted"}
                       for candidate in runs):
                    raise InvalidRunTransition(
                        "running or interrupted work cannot be replaced")
                runs = [replace(candidate, status="cancelled", updated_at=now)
                        if candidate.status in {"pending", "revocation_pending"} else candidate
                        for candidate in runs]
            if max_runs is not None and len(runs) >= max_runs:
                raise InvalidRunTransition("run history limit reached")
            if (max_pending is not None
                    and sum(candidate.status in {"pending", "revocation_pending"}
                            for candidate in runs)
                    >= max_pending):
                raise InvalidRunTransition("pending run limit reached")
            if any(existing.id == rid for existing in runs):
                raise ValueError(f"run already exists: {rid}")
            prior = next((item for item in runs if item.work_id == run.work_id), None)
            run = replace(run, job_root=(prior.job_root if prior is not None else job_root))
            if run.job_root is not None and run.job_root != (thread_id, rid):
                self._require_open_job(run)
            if mode == "child":
                os.makedirs(directory, exist_ok=True)
                with open(marker, "a"):
                    pass
            if user_origin:
                run = replace(run, admission_sequence=max(
                    (candidate.admission_sequence for candidate in runs), default=0) + 1)
            runs.append(run)
            try:
                self._write(thread_id, runs)
            except Exception:
                if mode == "child" and new_child_directory:
                    shutil.rmtree(directory, ignore_errors=True)
                raise
        return run

    def _job_records(self, identity: tuple[str, str]) -> tuple[list[Run], Run] | None:
        """Read under the store lock; a confirmed deleted directory retires its job."""
        tid, rid = identity
        records = self._read(tid)
        if not records and not os.path.isdir(os.path.dirname(self._path(tid))):
            return None
        return records, self._find(records, rid)

    def _require_open_job(self, run: Run) -> None:
        """Reject exhausted or retired job execution while holding this store's lock."""
        if run.job_root is not None:
            state = self._job_records(run.job_root)
            if (state is None or state[1].job_stopped
                    or state[1].job_active_ms >= JOB_ACTIVE_LIMIT_MS):
                raise InvalidRunTransition(
                    "This job reached its active execution limit. Its saved approval "
                    "cannot execute; start a new job to continue.")

    def job_remaining_ms(self, run: Run, limit_ms: float) -> float:
        """Read the durable remaining budget; queue admission rechecks it after waiting."""
        if run.job_root is None:
            return limit_ms
        with self._lock:
            state = self._job_records(run.job_root)
            if state is None:
                return 0.0
            root = state[1]
            return 0.0 if root.job_stopped else max(0.0, limit_ms - root.job_active_ms)

    def charge_job(self, run: Run, active_ms: float) -> None:
        """Charge one exclusive hold before another queue holder can start."""
        if run.job_root is None:
            return
        tid, rid = run.job_root
        with self._lock:
            state = self._job_records(run.job_root)
            if state is None:
                return
            runs, root = state
            runs[runs.index(root)] = replace(
                root, job_active_ms=root.job_active_ms + active_ms, updated_at=_now())
            try:
                self._write(tid, runs)
            except FileNotFoundError:
                if os.path.isdir(os.path.dirname(self._path(tid))):
                    raise
                # Deletion can win after the read; retired work must release.

    def stop_exhausted_job(self, run: Run, limit_ms: float, reason: str) -> Run | None:
        """Fence future work and cancel only this job's pending tickets once.

        Approval records and terminal history remain intact. An already-running
        slice owns its cleanup; its next queue entry cannot regain model access.
        """
        if run.job_root is None:
            return None
        with self._lock:
            tid, rid = run.job_root
            state = self._job_records(run.job_root)
            if state is None:
                return None
            roots, root = state
            if root.job_stopped or root.job_active_ms < limit_ms:
                return None
            index = roots.index(root)
            root = replace(root, job_stopped=True, updated_at=_now())
            roots[index] = root
            self._write(tid, roots)
            affected = {tid} | {child.thread_id for child in self._read_children()
                                if child.job_root == run.job_root}
            for thread_id in affected:
                records = self._read(thread_id)
                changed = []
                for item in records:
                    if item.job_root == run.job_root:
                        approvals = tuple(replace(card, blocked_reason=reason)
                                          if card.state != "completed" else card
                                          for card in item.approvals)
                        item = replace(item, approvals=approvals,
                            **({"status":"cancelled", "error":reason, "updated_at":_now()}
                               if item.status == "pending" else {}))
                    changed.append(item)
                if changed != records:
                    self._write(thread_id, changed)
            return root

    def get(self, thread_id: str, run_id: str) -> Run:
        with self._lock:
            return self._find(self._read(thread_id), run_id)

    def list(self, thread_id: str) -> list[Run]:
        return self.for_thread(thread_id)

    def peek(self, thread_id: str) -> list[Run]:
        """Lock-free read for event-loop render paths.

        Atomic replacement means readers see the whole old or whole new file.
        A concurrent disappearance or unreadable projection renders no runs.
        """
        try:
            return self._read(thread_id)
        except RunStoreUnavailable:
            return []

    @staticmethod
    def _find(runs: list[Run], run_id: str) -> Run:
        for run in runs:
            if run.id == run_id:
                return run
        raise RunNotFound(run_id)

    @staticmethod
    def _approval_in(runs: list[Run], approval_id: str) -> Approval | None:
        for owner in runs:
            for approval in owner.approvals:
                if approval.id == approval_id:
                    if (approval.owner_run_id != owner.id or approval.work_id != owner.work_id
                            or approval.thread_id != owner.thread_id):
                        raise RunStoreUnavailable("Approval owner does not match its Run")
                    return approval
        return None

    @staticmethod
    def _put_approval(runs: list[Run], approval: Approval) -> None:
        owner = RunService._find(runs, approval.owner_run_id)
        records = tuple(item for item in owner.approvals if item.id != approval.id)
        if len(records) >= 64:
            raise ValueError("Approval revision limit reached")
        if len(json.dumps(asdict(approval)).encode()) > 2 * 1024 * 1024:
            raise ValueError("Approval exceeds the durable record size limit")
        runs[runs.index(owner)] = replace(owner, approvals=(*records, approval), updated_at=_now())

    def approval(self, thread_id: str, approval_id: str) -> Approval | None:
        """Read the exact proposal, including a previously accepted decision."""
        with self._lock:
            return self._approval_in(self._read(thread_id), approval_id)

    def pending_approval(self, thread_id: str) -> Approval | None:
        """Read the unanswered proposal independently of its status projection."""
        with self._lock:
            return next((item for run in reversed(self._read(thread_id))
                         for item in reversed(run.approvals) if item.state == "pending"), None)

    def unfinished_approval_continuation(self, thread_id: str) -> Approval | None:
        """Return the continuation fence, including blocked work with no runnable job."""
        with self._lock:
            return next((item for run in self._read(thread_id) for item in run.approvals
                         if item.state in {"accepted", "rejected", "consumed"}), None)

    def publish_approval(self, thread_id: str, owner_run_id: str, *, action: dict,
                         requests: list[dict], proposal: dict, interrupt_id: str | None,
                         checkpoint_id: str | None = None, checkpoint_ns: str = "",
                         approval_id: str | None = None) -> Approval:
        """Park a proposal atomically; revisions retain distinct review identities.

        Publication after a continuation's new gate closes its previous approval
        in the same write. Callers inspect the checkpoint under queue ownership.
        """
        with self._lock:
            runs = self._read(thread_id)
            owner = self._find(runs, owner_run_id)
            if approval_id is not None and self._approval_in(runs, approval_id) is not None:
                raise InvalidRunTransition("Review identity already exists")
            if any(item.decision is not None and item.state != "completed"
                   and not (owner.approval_id == item.id and item.execution_run_id == owner.id)
                   for item in owner.approvals):
                raise InvalidRunTransition("Accepted proposal cannot be refreshed")
            existing = next((item for run in runs for item in run.approvals
                             if item.state == "pending" and item.owner_run_id == owner_run_id
                             and item.interrupt_id == interrupt_id and item.action == action
                             and item.requests == tuple(requests) and item.proposal == proposal), None)
            if existing is not None:
                return existing
            for run in tuple(runs):
                for old in run.approvals:
                    if old.state == "pending" or (old.id == owner.approval_id
                                                 and old.state != "completed"):
                        self._put_approval(runs, replace(old, state="completed",
                            completed_checkpoint_id=checkpoint_id, outcome="new_proposal"))
            previous = self._approval_in(runs, owner.approval_id) if owner.approval_id else None
            proposal_id = next((item.proposal_id or item.id for item in owner.approvals
                                if item.interrupt_id == interrupt_id and item.action == action), None)
            if previous is not None and previous.interrupt_id == interrupt_id and previous.action == action:
                proposal_id = previous.proposal_id or previous.id
            approval = Approval(approval_id or uuid.uuid4().hex, thread_id, owner.work_id,
                                owner.id, interrupt_id, checkpoint_id, checkpoint_ns,
                                deepcopy(action), tuple(deepcopy(requests)), deepcopy(proposal),
                                proposal_id=proposal_id or uuid.uuid4().hex)
            self._put_approval(runs, approval)
            parked = self._find(runs, owner_run_id)
            if parked.status not in {"running", "awaiting_approval"}:
                raise InvalidRunTransition("Approval publication requires a running or parked owner")
            runs[runs.index(parked)] = replace(parked, status="awaiting_approval", updated_at=_now())
            self._write(thread_id, runs)
            return approval

    def accept_approval(self, thread_id: str, approval_id: str, decision: dict,
                        decisions: list[dict], *, legacy: Approval | None = None) -> tuple[Run, bool]:
        """Persist an immutable decision and exactly one execution Run in one commit.

        ``legacy`` imports an already-visible pre-record card at admission. Its
        missing original interrupt binding requires fresh review. An exact legacy
        interrupt is bound to its checkpoint under queue ownership before execution.
        New cards are published before admission.
        """
        with self._lock:
            runs = self._read(thread_id)
            approval = self._approval_in(runs, approval_id)
            new_owner = False
            if approval is None:
                if legacy is None or legacy.id != approval_id or legacy.thread_id != thread_id:
                    raise InvalidRunTransition("Approval is unavailable or stale")
                approval = legacy
                owner = next((run for run in runs if run.id == approval.owner_run_id), None)
                if owner is None:
                    new_owner = True
                    now = _now()
                    owner = Run(thread_id, "general-agent", None, approval.owner_run_id,
                        approval.work_id, "awaiting_approval", "turn", None, None, None,
                        None, None, None, False, None, None, 0.0, None, None, None,
                        "enqueue", now, now)
                    runs.append(owner)
            else:
                owner = self._find(runs, approval.owner_run_id)
            if approval.decision is not None:
                if approval.decision != decision or approval.decisions != tuple(decisions):
                    raise InvalidRunTransition("Approval already has a different decision")
                return self._find(runs, approval.accepted_run_id), True
            self._require_open_job(owner)
            if approval.state != "pending" or owner.status != "awaiting_approval":
                raise InvalidRunTransition("Approval is no longer pending")
            # A legacy non-Run card needs only one acceptance Run, which also owns
            # its imported record. Modern proposals already have a parked owner.
            rid = owner.id if new_owner else uuid.uuid4().hex
            execution = replace(owner, id=rid, text=None, status="pending", resume=False,
                resume_decision=deepcopy(decision), dispatch_key="approval:" + approval.id,
                approvals=(), approval_id=approval.id, error=None, result=None,
                created_at=_now(), updated_at=_now())
            accepted = replace(approval, state="rejected" if decision["type"] == "reject" else "accepted",
                               decision=deepcopy(decision), decisions=tuple(deepcopy(decisions)),
                               accepted_run_id=rid, execution_run_id=rid)
            if rid == owner.id:
                runs[runs.index(owner)] = execution
                self._put_approval(runs, accepted)
            else:
                self._put_approval(runs, accepted)
                runs.append(execution)
            self._write(thread_id, runs)
            return self._find(runs, rid), False

    def adopt_legacy_approval(self, thread_id: str, approval: Approval) -> Approval:
        """One-time import of an exact pre-record decision and its existing Run slices."""
        with self._lock:
            runs = self._read(thread_id)
            existing = self._approval_in(runs, approval.id)
            if existing is not None:
                return existing
            owner = self._find(runs, approval.owner_run_id)
            accepted = self._find(runs, approval.accepted_run_id)
            active = self._find(runs, approval.execution_run_id)
            if (any(item.work_id != approval.work_id or item.thread_id != thread_id
                    for item in (owner, accepted, active))
                    or accepted.resume_decision != approval.decision):
                raise InvalidRunTransition("Legacy approval ownership is inconsistent")
            self._put_approval(runs, approval)
            for run_id in {accepted.id, active.id}:
                item = self._find(runs, run_id)
                runs[runs.index(item)] = replace(item, approval_id=approval.id, updated_at=_now())
            if approval.blocked_reason and active.status in {"pending", "running"}:
                linked = self._find(runs, active.id)
                runs[runs.index(linked)] = replace(linked,
                    status="cancelled" if linked.status == "pending" else "error",
                    error=approval.blocked_reason, updated_at=_now())
            self._write(thread_id, runs)
            return approval

    def bind_legacy_requests(self, thread_id: str, approval_id: str, requests: list[dict], *,
                             checkpoint_id: str, checkpoint_ns: str) -> Approval:
        """Bind an old exact interrupt's ordered unseen rejections before execution.

        Only imported pre-record approvals carry a legacy binding. The worker
        verifies their original interrupt and selected action under queue ownership.
        """
        with self._lock:
            runs = self._read(thread_id)
            approval = self._approval_in(runs, approval_id)
            if approval is None or not approval.legacy_binding or approval.state not in {"accepted", "rejected"}:
                raise InvalidRunTransition("Legacy approval cannot be bound")
            if approval.checkpoint_id and approval.checkpoint_id != checkpoint_id:
                raise InvalidRunTransition("Legacy approval checkpoint changed")
            selected = requests.index(approval.action)
            decision = {key:value for key,value in approval.decision.items()
                        if key not in {"approval_interrupt_id", "email_review_identity"}}
            decisions = tuple(decision if index == selected else {
                "type":"reject", "message":"This action was not displayed for approval. Propose it separately."}
                for index in range(len(requests)))
            changed = replace(approval, checkpoint_id=checkpoint_id, checkpoint_ns=checkpoint_ns,
                              requests=tuple(deepcopy(requests)), decisions=deepcopy(decisions))
            self._put_approval(runs, changed)
            self._write(thread_id, runs)
            return changed

    def reconcile_approval(self, thread_id: str, approval_id: str, *, checkpoint_id: str | None,
                           consumed: bool = False, completed: bool = False,
                           blocked_reason: str | None = None, outcome: str | None = None) -> Approval:
        """Record checkpoint progress; END does not finalize the execution Run.

        The worker retains running ownership through Git finalization. A new HITL
        gate instead parks that slice, which cannot finalize Git yet.
        """
        if (consumed or completed) and not checkpoint_id:
            raise InvalidRunTransition("Checkpoint progress requires an observed checkpoint identity")
        with self._lock:
            runs = self._read(thread_id)
            approval = self._approval_in(runs, approval_id)
            if approval is None or approval.decision is None:
                raise InvalidRunTransition("No accepted approval to reconcile")
            if approval.state == "completed":
                return approval
            changed = replace(approval,
                state="completed" if completed else "consumed" if consumed else approval.state,
                consumed_checkpoint_id=(checkpoint_id if consumed else approval.consumed_checkpoint_id),
                completed_checkpoint_id=(checkpoint_id if completed else approval.completed_checkpoint_id),
                blocked_reason=blocked_reason or approval.blocked_reason,
                outcome=outcome or approval.outcome)
            self._put_approval(runs, changed)
            if blocked_reason:
                active = self._find(runs, changed.execution_run_id)
                if active.status in {"pending", "running", "interrupted"}:
                    runs[runs.index(active)] = replace(active,
                        status="cancelled" if active.status == "pending" else "error" if active.status == "running" else "interrupted",
                        error=blocked_reason, updated_at=_now())
            elif completed and outcome == "new_gate":
                active = self._find(runs, changed.execution_run_id)
                if active.status == "running":
                    runs[runs.index(active)] = replace(active, status="awaiting_approval", updated_at=_now())
            self._write(thread_id, runs)
            return changed

    def fresh_review_approval(self, thread_id: str, approval_id: str, *, action: dict,
                              requests: list[dict], proposal: dict, interrupt_id: str,
                              checkpoint_id: str, checkpoint_ns: str) -> Approval:
        """Atomically close blocked work and park a checked proposal for fresh review.

        The caller verifies checkpoint ownership under the queue. The old decision
        is never copied to the new record or applied to the graph.
        """
        with self._lock:
            runs = self._read(thread_id)
            old = self._approval_in(runs, approval_id)
            if old is None or not old.blocked_reason or old.state == "completed":
                raise InvalidRunTransition("Approval is not blocked")
            self._require_open_job(self._find(runs, old.owner_run_id))
            previous = self._find(runs, old.execution_run_id)
            owner = replace(previous, id=uuid.uuid4().hex, status="awaiting_approval", text=None,
                resume=False, resume_decision=None, dispatch_key=None, approval_id=None,
                approvals=(), error=None, result=None, created_at=_now(), updated_at=_now())
            same_proposal = old.interrupt_id == interrupt_id and old.action["name"] == action["name"]
            fresh = Approval(uuid.uuid4().hex, thread_id, old.work_id, owner.id,
                interrupt_id, checkpoint_id, checkpoint_ns, deepcopy(action), tuple(deepcopy(requests)),
                deepcopy(proposal), proposal_id=old.proposal_id if same_proposal else uuid.uuid4().hex)
            self._put_approval(runs, replace(old, state="completed", completed_checkpoint_id=checkpoint_id,
                                             outcome="fresh_review"))
            runs.append(owner)
            self._put_approval(runs, fresh)
            self._write(thread_id, runs)
            return fresh

    def repair_approval(self, thread_id: str, approval_id: str, *, checkpoint_id: str) -> Run:
        """Unblock through a new slice after the caller verifies checkpoint ownership.

        This explicit operator path never runs from startup or automatic dispatch.
        The worker rechecks the same checkpoint authority before applying a decision.
        """
        with self._lock:
            runs = self._read(thread_id)
            approval = self._approval_in(runs, approval_id)
            if approval is None or not approval.blocked_reason or approval.state == "completed":
                raise InvalidRunTransition("Approval is not blocked")
            self._require_open_job(self._find(runs, approval.owner_run_id))
            previous = self._find(runs, approval.execution_run_id)
            if previous.status not in {"error", "cancelled", "interrupted"}:
                raise InvalidRunTransition("Blocked approval still has an active Run")
            successor = replace(previous, id=uuid.uuid4().hex, status="pending", text=None,
                resume=True, resume_decision=None, dispatch_key=None, approvals=(),
                error=None, result=None, created_at=_now(), updated_at=_now())
            self._put_approval(runs, replace(approval, blocked_reason=None, execution_run_id=successor.id, recovery_checkpoint_id=checkpoint_id))
            runs.append(successor)
            self._write(thread_id, runs)
            return successor

    def continue_approval(self, thread_id: str, run_id: str, *, active_ms: float = 0.0) -> Run:
        """Link a recovery/quantum slice atomically, preserving its exact approval."""
        with self._lock:
            runs = self._read(thread_id)
            previous = self._find(runs, run_id)
            self._require_open_job(previous)
            approval = self._approval_in(runs, previous.approval_id)
            if approval is None or approval.state == "completed" or approval.blocked_reason:
                raise InvalidRunTransition("Approval continuation is unavailable")
            active = self._find(runs, approval.execution_run_id)
            if active.id != previous.id and active.status in {"pending", "running"}:
                return active
            if previous.status not in {"running", "interrupted"}:
                raise InvalidRunTransition("Only abandoned/paused approval work can continue")
            successor = replace(previous, id=uuid.uuid4().hex, status="pending", text=None,
                resume=True, resume_decision=None, dispatch_key=None, approvals=(),
                active_ms=active_ms, error=None, result=None, created_at=_now(), updated_at=_now())
            if previous.status == "running":
                runs[runs.index(previous)] = replace(previous, status="interrupted", updated_at=_now())
            self._put_approval(runs, replace(approval, execution_run_id=successor.id))
            runs.append(successor)
            self._write(thread_id, runs)
            return successor

    def transition(
        self,
        thread_id: str,
        run_id: str,
        status: RunStatus,
        *,
        active_ms: float | None = None,
        consumed_by: str | None = None,
        error: str | None = None,
        rider: dict | None = None,
        result: str | None = None,
        revocation_retry_at: str | None = None,
        browser_reset_notice: bool = False,
        browser_reset_run_id: str | None = None,
    ) -> Run:
        """Move a run to ``status``; repeating the same transition is a no-op."""
        if active_ms is not None and active_ms < 0:
            raise ValueError("active_ms cannot be negative")
        with self._lock:
            runs = self._read(thread_id)
            current = self._find(runs, run_id)
            if status == current.status:
                changed = replace(
                    current,
                    active_ms=(current.active_ms if active_ms is None
                               else float(active_ms)),
                    consumed_by=(current.consumed_by if consumed_by is None
                                 else consumed_by),
                    error=current.error if error is None else error,
                    rider=current.rider if rider is None else dict(rider),
                    result=current.result if result is None else result,
                    revocation_retry_at=(current.revocation_retry_at
                                         if revocation_retry_at is None else revocation_retry_at),
                    browser_reset_notice=current.browser_reset_notice or browser_reset_notice,
                    browser_reset_run_id=(current.browser_reset_run_id
                                          if browser_reset_run_id is None
                                          else browser_reset_run_id),
                )
                if changed == current:
                    return current
                changed = replace(changed, updated_at=_now())
                runs[runs.index(current)] = changed
                self._write(thread_id, runs)
                return changed
            if status not in _TRANSITIONS[current.status]:
                raise InvalidRunTransition(
                    f"cannot transition run {run_id} from {current.status} to {status}")
            if (status == "running" or
                    (status == "success" and current.status == "pending")) and any(
                    browser_reset_owed(prior) for prior in runs[:runs.index(current)]):
                raise InvalidRunTransition(
                    f"cannot advance run {run_id} before browser safety reset")
            changed = replace(
                current,
                status=status,
                active_ms=current.active_ms if active_ms is None else float(active_ms),
                consumed_by=consumed_by if consumed_by is not None else current.consumed_by,
                error=error,
                rider=current.rider if rider is None else dict(rider),
                result=current.result if result is None else result,
                revocation_retry_at=revocation_retry_at,
                browser_reset_notice=current.browser_reset_notice or browser_reset_notice,
                browser_reset_run_id=(current.browser_reset_run_id
                                      if browser_reset_run_id is None
                                      else browser_reset_run_id),
                updated_at=_now(),
            )
            runs[runs.index(current)] = changed
            self._write(thread_id, runs)
            return changed

    def claim(self, thread_id: str, run_id: str) -> Run:
        """Atomically claim pending work for execution; repeated claims are safe."""
        return self.transition(thread_id, run_id, "running")

    def request_quiet(self, thread_id: str, run_id: str) -> bool:
        """Record quiet only for the running normal visible turn named by the host."""
        with self._lock:
            runs = self._read(thread_id)
            try:
                current = self._find(runs, run_id)
            except RunNotFound:
                return False
            if (current.status != "running" or current.mode != "turn"
                    or current.assistant_id != "general-agent" or current.sender
                    or current.resume_decision is not None):
                return False
            if not current.quiet_requested:
                runs[runs.index(current)] = replace(
                    current, quiet_requested=True, updated_at=_now())
                self._write(thread_id, runs)
            return True

    def work_is_quiet(self, thread_id: str, work_id: str) -> bool:
        """Read a quiet choice made in any slice of this logical turn."""
        with self._lock:
            return any(run.mode == "turn" and run.work_id == work_id
                       and run.quiet_requested for run in self._read(thread_id))

    def cancel(self, thread_id: str, run_id: str) -> Run:
        """Move any transition-eligible run to cancelled; repeats are idempotent."""
        return self.transition(thread_id, run_id, "cancelled")

    def cancel_pending(self, thread_id: str, run_id: str) -> Run:
        """Cancel ``run_id`` only while it is still pending."""
        with self._lock:
            runs = self._read(thread_id)
            current = self._find(runs, run_id)
            if current.status != "pending":
                raise InvalidRunTransition(
                    f"cannot cancel non-pending run {run_id}: {current.status}")
            changed = replace(current, status="cancelled", updated_at=_now())
            runs[runs.index(current)] = changed
            self._write(thread_id, runs)
            return changed

    def cancel_logical(self, thread_id: str, accepted_id: str, *,
                       browser_owner_run_id: str | None = None) -> list[Run]:
        """Atomically cancel a pending or held logical slice and receipt cleanup.

        The accepted handle owns the receipt so a retry can distinguish its
        incomplete cleanup from an unrelated terminal cancellation.  The
        returned records are the durable post-write snapshot.
        """
        with self._lock:
            runs = self._read(thread_id)
            accepted = self._find(runs, accepted_id)
            work = [run for run in runs if run.work_id == accepted.work_id]
            selected = work[-1]
            if selected.status not in {"pending", "revocation_pending"}:
                raise InvalidRunTransition(
                    f"cannot cancel non-pending logical run {selected.id}: {selected.status}")
            held = selected.status == "revocation_pending"
            now = _now()
            updated = []
            for run in runs:
                changes = {}
                if run.id == selected.id or (
                        run.work_id == accepted.work_id and run.status == "interrupted"):
                    changes.update(status="cancelled", updated_at=now)
                if run.id == accepted_id:
                    changes["cancel_cleanup"] = "pending"
                    if held or browser_owner_run_id is not None:
                        changes["browser_cancel_reset"] = True
                        changes["browser_reset_run_id"] = (
                            selected.browser_reset_run_id if held else browser_owner_run_id)
                    changes.setdefault("updated_at", now)
                updated.append(replace(run, **changes) if changes else run)
            self._write(thread_id, updated)
            return updated

    def complete_cancel_cleanup(self, thread_id: str, accepted_id: str) -> Run:
        """Durably record that ACCEPTED-ID's idempotent cancellation cleanup ended."""
        with self._lock:
            runs = self._read(thread_id)
            accepted = self._find(runs, accepted_id)
            if accepted.cancel_cleanup == "complete":
                return accepted
            if accepted.cancel_cleanup != "pending":
                raise InvalidRunTransition(
                    f"run {accepted_id} has no pending cancellation cleanup")
            completed = replace(accepted, cancel_cleanup="complete", updated_at=_now())
            runs[runs.index(accepted)] = completed
            self._write(thread_id, runs)
            return completed

    def fail_initialization(
            self, thread_id: str, run_id: str, error: str
    ) -> list[Run]:
        """Atomically mark the failed initializer and its pending followers erroneous."""
        with self._lock:
            runs = self._read(thread_id)
            self._find(runs, run_id)
            now = _now()
            changed = False
            failed = []
            updated_runs = []
            for run in runs:
                should_fail = run.id == run_id or run.status in {
                    "pending", "revocation_pending"}
                if should_fail and run.status in {"pending", "revocation_pending", "running"}:
                    run = replace(run, status="error", error=error, updated_at=now)
                    changed = True
                if should_fail and run.status == "error":
                    failed.append(run)
                updated_runs.append(run)
            if changed:
                self._write(thread_id, updated_runs)
            return failed

    def scan_all(self) -> list[Run]:
        """Return runs across visible and hidden thread directories."""
        return self.all()

    def _read_children(self) -> list[Run]:
        try:
            thread_ids = os.listdir(self._root)
        except FileNotFoundError:
            return []
        found = []
        for thread_id in thread_ids:
            directory = os.path.join(self._root, thread_id)
            if os.path.isfile(os.path.join(directory, ".subagent")):
                try:
                    found.extend(self._read(thread_id))
                except (FileNotFoundError, NotADirectoryError):
                    continue
        return found

    def scan_children(self) -> list[Run]:
        """Return child runs without parsing visible thread histories."""
        with self._lock:
            return self._read_children()

    def import_legacy(
        self,
        thread_id: str,
        records: list[PendingMessage],
        *,
        assistant_id: str = "general-agent",
    ) -> list[Run]:
        """Import legacy pending messages once, preserving their ticket ids.

        Existing ids are returned unchanged, making restart retries idempotent.
        This method never writes the legacy journal; removing it is the caller's
        responsibility after every imported run is durable.
        """
        with self._lock:
            runs = self._read(thread_id)
            by_id = {run.id: run for run in runs}
            imported = []
            changed = False
            for record in records:
                if record.thread_id != thread_id:
                    raise ValueError("legacy record belongs to another thread")
                run = by_id.get(record.id)
                if run is None:
                    now = _now()
                    run = Run(
                        thread_id=thread_id, assistant_id=assistant_id,
                        text=record.text, id=record.id, work_id=record.id,
                        status="pending", mode="turn", parent_thread_id=None,
                        parent_run_id=None, dispatch_key=None,
                        sender=record.sender, rider=dict(record.rider) if record.rider else None,
                        origin=record.origin, resume=False, resume_decision=None,
                        pending_text=None, active_ms=0.0,
                        consumed_by=None, error=None, result=None,
                        multitask_strategy="enqueue",
                        created_at=record.enqueued_at or now, updated_at=now,
                    )
                    runs.append(run)
                    by_id[run.id] = run
                    changed = True
                elif (run.text != record.text or run.sender != record.sender
                      or run.rider != record.rider or run.origin != record.origin):
                    raise ValueError(
                        f"legacy record {record.id} conflicts with persisted run")
                imported.append(run)
            if changed:
                self._write(thread_id, runs)
            return imported
