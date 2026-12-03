"""Per-thread LLM-affinity queue.

Serializes access at the ``Thread.message()`` or native dispatch boundary so concurrent
threads don't thrash llama.cpp's ``--parallel 1`` KV cache.  When two
agents alternate turns through the slot, every turn pays a full
prefill from scratch — prefill cost grows from O(T) to O(T²) per
agent.  Holding the queue for one full ``Thread.message()`` keeps the
slot's cached prefix matched, so prefill stays a per-turn delta.

Affinity, then fairness under contention:

- Affinity: holding the slot for one full turn keeps the KV prefix matched.
- Fairness: a holder that has held the slot for ``quantum_s`` AND has a
  waiter in the model queue or another thread's dispatch notification behind
  it is asked to PAUSE at its next checkpoint or native safe point (cooperative,
  via ``pause_requested`` -> :class:`ThreadPauseRequested`), so a quick turn
  isn't blocked for the full length of a long research turn.  The paused
  turn is requeued by the Run scheduler under its priority and FIFO rules.
  Graph callers resume a durable checkpoint; native callers retain the same
  process across slices and end without replay after process loss. UNCONTENDED,
  the holder is never paused (the tick just re-arms), so a long turn with nobody
  waiting runs uninterrupted.
- User work precedes background work; each tier is FIFO.  Promotion can move an
  already-waiting paused parent into the user tier, but never displaces the
  current holder.
- Same ``thread_id`` re-acquiring is a no-op (re-entrant by id).

Failure-fast bounds:

- ``hold_timeout_s`` — a cap on CUMULATIVE ACTIVE hold (summed across a turn's
  slices; paused/queued wall-time is excluded, and it can't be dodged by
  pausing).  On breach the holder is flagged ``expired`` so the cooperative
  cancel point in :class:`ThreadQueueMiddleware` raises :class:`ThreadHoldExpired`
  between LLM calls (terminal — a runaway backstop, not resumable), AND the slot
  is vacated immediately for ordinary checkpoint callers. A caller supplying
  ``before_release`` retains the slot until that callback succeeds, including
  after expiry. A native caller may instead revoke and drain its provider relay,
  then release its exact handle while retaining unresolved cleanup ownership.
  The queue does not silently retry infrastructure failures. For ordinary checkpoint
  callers the cap timer releases at the active-time limit; cancellation is detected at
  the next middleware boundary. A ``wrap_model_call`` retry inside
  :class:`EmptyResponseRecoveryMiddleware` or
  :class:`BadRequestRetryMiddleware` can run one or two more LLM calls
  past the boundary before ``after_model`` next fires.  Forcible slot
  release for those callers happens regardless, logged at WARNING. Deep web
  jobs install a before-release accounting fence: their expired holder instead
  retains the slot until its cooperative boundary, cleanup and durable charge.
  An original job also has a separate eight-hour aggregate allowance across
  parent/child/follow-up holds; queued and approval waiting time is excluded.
- ``wait_timeout_s`` — a waiter that can't acquire raises
  :class:`QueueWaitTimeout` and the thread errors.

After an ordinary caller's force-release (cap breach) its thread may still be
unwinding its ``with`` block while a waiter is already running; the identity
guard in :meth:`_release_if_holder` prevents the unwinding holder's late
cleanup from clobbering the new holder.

Single-process scope:

The queue is a module-level singleton.  It coordinates background
tasks within one ``manage.web`` process.  Eval CLIs that import
``assist.thread`` in a separate process get their own (empty) queue
— intentional: they're not sharing the prod LLM slot anyway.
"""

import contextvars
import logging
import os
import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Callable, Iterator

logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


DEFAULT_HOLD_TIMEOUT_S = _env_float("ASSIST_THREAD_HOLD_TIMEOUT_S", 7200.0)
DEFAULT_WAIT_TIMEOUT_S = _env_float("ASSIST_THREAD_QUEUE_WAIT_S", 14400.0)
# Fair-scheduling quantum: a holder that has held the slot for this long AND has a
# waiter behind it yields at its next superstep (cooperative pause), so a quick turn
# isn't blocked for the full length of a long research turn.  Uncontended, it just
# re-arms — no pause when nobody is waiting.  The 2h HOLD_TIMEOUT is a separate,
# terminal cap on *cumulative active* hold (see ``_on_cap``).
DEFAULT_QUANTUM_S = _env_float("ASSIST_THREAD_QUANTUM_S", 600.0)


class QueueWaitTimeout(Exception):
    """A waiter exceeded ``wait_timeout_s`` before reaching the head."""


class ThreadHoldExpired(Exception):
    """The holder exceeded ``hold_timeout_s`` of cumulative active hold; the turn is
    terminated (a runaway backstop — NOT resumable)."""


class ThreadPauseRequested(Exception):
    """The holder's quantum expired with a waiter present.  NON-terminal: the run
    path catches it OUTSIDE the acquire block, does not finalize the turn, marks it
    paused, and hands it to the resume scheduler.  Distinct from ThreadHoldExpired
    (terminal) so the two never share a catch clause."""


_job_budget: contextvars.ContextVar[
    tuple[Callable[[], float], Callable[[float], None]] | None
] = contextvars.ContextVar("job_budget", default=None)


@contextmanager
def job_budget(remaining_ms: Callable[[], float],
               charge_ms: Callable[[float], None]) -> Iterator[None]:
    """Bind host-owned job accounting to outer exclusive holds in this context."""
    token = _job_budget.set((remaining_ms, charge_ms))
    try:
        yield
    finally:
        _job_budget.reset(token)


class _Handle:
    __slots__ = (
        "thread_id", "expired", "acquired_at", "acquired_monotonic", "pause_requested",
        "accumulated_active_ms", "quantum_s", "hold_timeout_s", "timer", "cap_timer",
        "completed_hold_ms", "before_release",
    )

    def __init__(
        self, thread_id: str, quantum_s: float, hold_timeout_s: float,
        accumulated_active_ms: float = 0.0,
        before_release: Callable[[], None] | None = None,
    ) -> None:
        self.thread_id = thread_id
        self.expired = False
        self.acquired_at = time.time()            # start of THIS active slice
        self.acquired_monotonic = time.monotonic()
        self.pause_requested = False
        # Active hold from PRIOR slices (0 for a fresh turn; a resumed turn is
        # seeded with what it already burned, so the 2h cap can't be dodged by
        # pausing).  Never counts paused/queued wall-time.
        self.accumulated_active_ms = accumulated_active_ms
        self.completed_hold_ms = 0.0
        self.before_release = before_release
        self.quantum_s = quantum_s
        self.hold_timeout_s = hold_timeout_s
        self.timer: threading.Timer | None = None
        self.cap_timer: threading.Timer | None = None


class _Waiter:
    __slots__ = ("thread_id", "user_priority")

    def __init__(self, thread_id: str, user_priority: bool) -> None:
        self.thread_id = thread_id
        self.user_priority = user_priority


_active_handle: contextvars.ContextVar = contextvars.ContextVar(
    "thread_queue_active_handle", default=None
)


class ThreadAffinityQueue:
    def __init__(
        self,
        hold_timeout_s: float = DEFAULT_HOLD_TIMEOUT_S,
        wait_timeout_s: float = DEFAULT_WAIT_TIMEOUT_S,
        quantum_s: float = DEFAULT_QUANTUM_S,
    ) -> None:
        self._cond = threading.Condition()
        self._holder: _Handle | None = None
        self._user_waiters: deque[_Waiter] = deque()
        self._background_waiters: deque[_Waiter] = deque()
        self._dispatch_waiters: Callable[[str], int] = lambda _tid: 0
        self._default_hold_timeout = hold_timeout_s
        self._default_wait_timeout = wait_timeout_s
        self._default_quantum = quantum_s

    @contextmanager
    def acquire(
        self,
        thread_id: str,
        on_state_change: Callable[[str], None] | None = None,
        wait_timeout_s: float | None = None,
        hold_timeout_s: float | None = None,
        quantum_s: float | None = None,
        accumulated_active_ms: float = 0.0,
        user_priority: bool = False,
        before_release: Callable[[], None] | None = None,
    ) -> Iterator[_Handle]:
        """Acquire this thread's single-flight slot for the ``with`` block.

        ``before_release`` runs outside the queue lock before handing the slot
        to a competitor. Failure retains the slot: unconfirmed native teardown
        cannot authorize another model user. Expiry still flags the handle,
        but this caller must stop and pass its release check before handoff.

        Context-affine: the context manager sets a ``ContextVar`` token on entry
        and resets it on exit, so it must be entered, resumed across ``yield``,
        and exited in the SAME execution context.  If the wrapped generator is
        advanced/closed in a different context — e.g. driven across threads via
        ``run_in_executor`` on the default pool, since each thread has its own
        context — the token reset raises ``ValueError: <token> was created in a
        different Context``.  Drive it from a single thread/context.  (The
        ``threading.Condition`` is always used under its own lock, so it is safe
        across threads; the contextvar token is the hard constraint.)
        """
        cb = on_state_change or (lambda _: None)
        wait_timeout = (
            self._default_wait_timeout if wait_timeout_s is None else wait_timeout_s
        )
        hold_timeout = (
            self._default_hold_timeout if hold_timeout_s is None else hold_timeout_s
        )
        quantum = self._default_quantum if quantum_s is None else quantum_s

        with self._cond:
            # Reentrant only if this caller is on the holder's own call
            # stack — i.e. the active contextvar is the holder's handle.
            # A second OS thread that happens to share `thread_id` (e.g.
            # a user double-clicking Send: two background tasks for one
            # tid) does NOT free-ride; the contextvar is unset across
            # threads, so it falls through to the wait path.
            if (
                self._holder is not None
                and self._holder.thread_id == thread_id
                and _active_handle.get() is self._holder
            ):
                reentrant_holder = self._holder
            else:
                reentrant_holder = None
                # An awakened waiter does not own the Condition until it
                # reacquires the lock. A fresh caller arriving in that window
                # must join the queues instead of barging ahead.
                if self._holder is not None or self._next_waiter() is not None:
                    cb("queued")
                    waiter = _Waiter(thread_id, user_priority)
                    (self._user_waiters if user_priority
                     else self._background_waiters).append(waiter)
                    deadline = time.time() + wait_timeout
                    try:
                        while self._holder is not None or (
                            self._next_waiter() is not waiter
                        ):
                            remaining = deadline - time.time()
                            if remaining <= 0:
                                raise QueueWaitTimeout(
                                    f"thread {thread_id} waited {wait_timeout}s for queue"
                                )
                            self._cond.wait(timeout=remaining)
                        queue_for_waiter = (self._user_waiters
                                            if waiter.user_priority
                                            else self._background_waiters)
                        queue_for_waiter.popleft()
                    except BaseException:
                        for waiters in (self._user_waiters,
                                        self._background_waiters):
                            try:
                                waiters.remove(waiter)
                            except ValueError:
                                pass
                        self._cond.notify_all()
                        raise

                handle = _Handle(
                    thread_id, quantum, hold_timeout,
                    accumulated_active_ms=accumulated_active_ms,
                    before_release=before_release,
                )
                self._holder = handle
                cb("running")

                tick = threading.Timer(handle.quantum_s, self._on_tick,
                                       args=(handle,))
                tick.daemon = True
                handle.timer = tick
                cap_timer = threading.Timer(
                    max(0.0, hold_timeout - accumulated_active_ms / 1000.0),
                    self._on_cap, args=(handle,))
                cap_timer.daemon = True
                handle.cap_timer = cap_timer

        # Reentrant no-op fast path — yield OUTSIDE ``self._cond``.  Holding the
        # Condition across this yield (the old shape) silently blocked ``_on_tick``
        # and ``_on_cap`` (both need the lock) for the ENTIRE turn, so the pause AND the
        # 2h cap never fired for any turn that re-acquires — which is every turn
        # (``Thread._run`` re-acquires inside ``_process_message``'s hold).
        if reentrant_holder is not None:
            yield reentrant_holder
            return

        budget = _job_budget.get()
        remaining_ms = None
        if budget is not None:
            try:
                remaining_ms = budget[0]()
                handle.hold_timeout_s = min(
                    handle.hold_timeout_s,
                    accumulated_active_ms / 1000.0 + remaining_ms / 1000.0)
                cap_timer.interval = min(cap_timer.interval, max(0.0, remaining_ms / 1000.0))
                job_started = handle.acquired_monotonic
                original_release = handle.before_release

                def release_job_hold() -> None:
                    if original_release is not None:
                        original_release()
                    budget[1]((time.monotonic() - job_started) * 1000.0)

                # Preserve the slot until its actual hold is durably charged.
                # Timers still mark expiry; normal boundary cleanup releases it.
                handle.before_release = release_job_hold
            except BaseException:
                self._release_if_holder(handle)
                raise

        # Start the tick outside the lock so a near-zero quantum (used in tests)
        # doesn't fire while we're still in __enter__.
        tick.start()
        cap_timer.start()
        token = _active_handle.set(handle)
        try:
            if remaining_ms is not None and remaining_ms <= 0:
                handle.expired = True
                raise ThreadHoldExpired("Original job exceeded its active execution budget")
            yield handle
        finally:
            # `_active_handle.reset(token)` requires same-Context exit
            # (the docstring above defines the contract).  Callers that
            # iterate across thread boundaries must bind via
            # ``contextvars.Context.run`` — see `Thread.stream_message`'s
            # `_ContextBoundIterator` for the in-tree pattern.  If the
            # contract is violated, ordinary callers still have a cap timer;
            # Native callers retain the slot until their model-release fence
            # is verified.
            _active_handle.reset(token)
            if handle.before_release is not None:
                try:
                    handle.before_release()
                except BaseException:
                    with self._cond:
                        handle.expired = True
                        if handle.timer is not None:
                            handle.timer.cancel()
                        if handle.cap_timer is not None:
                            handle.cap_timer.cancel()
                    raise
            with self._cond:
                # Cancel both timers; persist this slice's active time so a
                # resume carries it toward the 2h cap; release the slot — all under
                # one lock so an in-flight tick can't interleave (it would see
                # `_holder is not handle` and no-op).
                if handle.timer is not None:
                    handle.timer.cancel()
                if handle.cap_timer is not None:
                    handle.cap_timer.cancel()
                # Save on this handle so another same-thread slice cannot
                # overwrite its carry before the paused worker reads it.
                # A force-released terminal slice has no resumable carry.
                if self._holder is handle:
                    slice_ms = (time.time() - handle.acquired_at) * 1000.0
                    handle.completed_hold_ms = handle.accumulated_active_ms + slice_ms
                self._release_if_holder(handle)

    def _release_if_holder(self, handle: _Handle) -> bool:
        """Vacate the slot iff ``handle`` is still the current holder.

        Idempotent across ``acquire``'s ``finally``, :meth:`_on_tick`,
        :meth:`_on_cap`, and native cleanup after a failed release proof;
        whichever wins the
        lock first releases, the other sees ``_holder is not handle`` and
        returns False without clobbering a newly-promoted holder.
        """
        with self._cond:
            if self._holder is handle:
                self._holder = None
                self._cond.notify_all()
                return True
            return False

    def _on_tick(self, handle: _Handle) -> None:
        """Re-arming fairness timer callback; the separate cap timer is authoritative.
        Runs on a :class:`threading.Timer` daemon thread.
        The durable dispatch probe runs outside ``self._cond``; the holder and cap
        are checked under the lock before changing its state.

        Order (terminal expiry wins at the next middleware boundary even if a
        pause was requested earlier):
          - cumulative active hold >= ``hold_timeout_s`` -> ``expired`` (terminal
            kill), retaining native callers until their release check succeeds.
            Ordinary callers force-release. ``expired`` is read by
            :class:`ThreadQueueMiddleware`, which raises :class:`ThreadHoldExpired`.
          - else this slice >= ``quantum_s`` AND a model or dispatch waiter is
            present -> request ``pause_requested`` (read by the middleware -> non-terminal
            :class:`ThreadPauseRequested`).  Uncontended, we do NOT pause.
          - else re-arm for another quantum.
        """
        with self._cond:
            if self._holder is not handle:
                return  # already released; a stale tick.
            probe = self._dispatch_waiters
            model_waiters = len(self._user_waiters) + len(self._background_waiters)
        try:
            dispatch_waiters = 0 if model_waiters else probe(handle.thread_id)
        except Exception:
            logger.exception("fair-sched dispatch waiter probe failed")
            dispatch_waiters = 0
        with self._cond:
            if self._holder is not handle:
                return
            waiter_count = (len(self._user_waiters) + len(self._background_waiters)
                            + dispatch_waiters)
            slice_s = time.time() - handle.acquired_at
            cumulative_s = handle.accumulated_active_ms / 1000.0 + slice_s
            logger.debug(
                "fair-sched tick: holder=%s slice=%.0fs cumulative=%.0fs waiters=%d "
                "quantum=%.0fs cap=%.0fs", handle.thread_id, slice_s, cumulative_s,
                waiter_count, handle.quantum_s, handle.hold_timeout_s)
            if cumulative_s >= handle.hold_timeout_s:
                handle.expired = True
                if handle.before_release is None:
                    self._release_if_holder(handle)
                logger.warning(
                    "thread %s hit the %.0fs cumulative-active cap — terminating",
                    handle.thread_id, handle.hold_timeout_s,
                )
                return  # terminal — do NOT re-arm.
            if slice_s >= handle.quantum_s and waiter_count:
                if not handle.pause_requested:
                    logger.info(
                        "fair-sched: requesting pause of %s (held %.0fs >= quantum %.0fs, "
                        "%d waiting); will yield at next superstep",
                        handle.thread_id, slice_s, handle.quantum_s,
                        waiter_count)
                handle.pause_requested = True
                # Keep checking until the holder yields; the cap timer marks
                # expiry independently and also releases unprotected callers.
            tick = threading.Timer(handle.quantum_s, self._on_tick,
                                   args=(handle,))
            tick.daemon = True
            handle.timer = tick
            tick.start()

    def _on_cap(self, handle: _Handle) -> None:
        """Enforce the active hold cap independently of a slow dispatch probe."""
        with self._cond:
            if self._holder is not handle:
                return
            remaining = (handle.hold_timeout_s - handle.accumulated_active_ms / 1000.0
                         - (time.time() - handle.acquired_at))
            if remaining > 0:
                timer = threading.Timer(remaining, self._on_cap, args=(handle,))
                timer.daemon = True
                handle.cap_timer = timer
                timer.start()
                return
            handle.expired = True
            if handle.before_release is None:
                self._release_if_holder(handle)
            logger.warning(
                "thread %s hit the %.0fs cumulative-active cap — terminating",
                handle.thread_id, handle.hold_timeout_s,
            )

    def pop_hold(self, handle: _Handle) -> float:
        """Consume this completed slice's cumulative active hold once.

        A paused worker seeds its resume with this value; a terminal worker
        discards it. The owning handle retains the value even if a later slice
        for the same thread completes before it is consumed. Unconsumed values
        disappear with their handles, without a queue-wide bookkeeping map.
        """
        with self._cond:
            saved = handle.completed_hold_ms
            handle.completed_hold_ms = 0.0
            return saved

    def _next_waiter(self) -> _Waiter | None:
        """Return the next waiter. Caller must hold ``self._cond``."""
        if self._user_waiters:
            return self._user_waiters[0]
        return self._background_waiters[0] if self._background_waiters else None

    def promote(self, thread_id: str) -> None:
        """Move this thread's parked background waiters into the user tier.

        Promotion is stable: existing user waiters remain first and promoted
        waiters retain their relative arrival order.  The active holder is
        deliberately untouched.
        """
        with self._cond:
            promoted = [waiter for waiter in self._background_waiters
                        if waiter.thread_id == thread_id]
            if not promoted:
                return
            self._background_waiters = deque(
                waiter for waiter in self._background_waiters
                if waiter.thread_id != thread_id)
            for waiter in promoted:
                waiter.user_priority = True
                self._user_waiters.append(waiter)
            self._cond.notify_all()

    def request_pause(self, thread_id: str) -> bool:
        """Ask the current holder to yield at its next model boundary."""
        with self._cond:
            if self._holder is None or self._holder.thread_id != thread_id:
                return False
            self._holder.pause_requested = True
            return True

    def current_handle(self) -> _Handle | None:
        with self._cond:
            return self._holder

    def peek_holder(self) -> str | None:
        """Lock-free, best-effort read of the current holder's thread id.

        Unlike :meth:`current_handle`, this does **not** take ``self._cond``.
        It exists so callers on the asyncio event-loop thread can check who
        holds the slot WITHOUT risking a blocking lock acquire there — a
        single contended/held queue lock on the event loop freezes the whole
        web server (observed 2026-06-10: a synchronous ``current_handle()``
        in the message-POST path wedged the event loop under a long research
        turn).  The reference read is atomic under the GIL, and ``_Handle``'s
        ``thread_id`` is immutable, so the worst case is a momentarily stale
        value — fine for its only use: picking an initial UI status label
        that the background task then refines.
        """
        holder = self._holder  # atomic ref read; deliberately no lock
        return holder.thread_id if holder is not None else None

    def waiter_count(self) -> int:
        with self._cond:
            return len(self._user_waiters) + len(self._background_waiters)

    def set_dispatch_waiter_probe(self, probe: Callable[[str], int]) -> None:
        """Include queued dispatch notifications for other threads in fairness ticks."""
        with self._cond:
            self._dispatch_waiters = probe


def active_handle() -> _Handle | None:
    """Return the holder handle visible to the current execution context.

    Set by :meth:`ThreadAffinityQueue.acquire` for the duration of the
    ``with`` block, scoped via :mod:`contextvars` so sub-agent calls in
    the same call stack see it but unrelated background work does not.
    """
    return _active_handle.get()


THREAD_QUEUE = ThreadAffinityQueue()
