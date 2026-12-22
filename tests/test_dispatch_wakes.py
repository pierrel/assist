"""Dispatch wake settlement against the real RunService contract.

Causal regressions for the five settlement paths: per-target response
reads (a global scan leaks unrelated results), per-thread wake
deduplication, same-work association for a successor whose own key is
unregistered, startup reconciliation of a logical work's outcome (not
only the registered run), and replay of an already-terminal worker after
a crash before its registry record.  Synthetic ids throughout.

The R2 admission-path regressions (record_dispatch resurrection,
empty-reservation re-adoption, dispatch provenance) reuse the same
fixture against the real creation core.  The R2 selector regressions
replay an accepted key after a catalog reorder: only an UNACCEPTED
numbered selection with no retained listing asks for a fresh list, and an
accepted key's replay must resolve the original target from the registry
before the selector's resolution is trusted — reusing the host's pending
scheduling and settled-work completion-wake reconciliation.
"""
import json
import os
import shutil
from types import SimpleNamespace

import pytest

from assist.catalog import ThreadCatalog
from assist.dispatch import (DispatchContext, dispatch_context,
                             dispatch_tools)
from manage.web import state, threads

DISPATCHER = "20261221000000-dispatcher"
TARGET = "20261221000001-target"
WORK = "logical-work"
DISPATCH_KEY = "dispatch:dispatcher-work:call-1"
APPROVAL_KEY = "approval:slice-1"


@pytest.fixture
def dispatch_world(tmp_path, monkeypatch):
    """Real thread dirs, one relocated ThreadManager, one real RunService.

    ``threads.MANAGER`` is the same object as ``state.MANAGER``, so one
    root relocation moves the run service, the registry paths, and the
    completion hook's directory checks together.
    """
    root = str(tmp_path)
    for tid in (DISPATCHER, TARGET):
        os.makedirs(os.path.join(root, tid), exist_ok=True)
    monkeypatch.setattr(state.MANAGER, "root_dir", root)
    monkeypatch.setattr(state.MANAGER, "list", lambda: [DISPATCHER, TARGET])
    monkeypatch.setattr(threads, "_dispatch_pending_after", lambda *_args: None)
    state.DESCRIPTION_CACHE.clear()
    yield state
    threads._RUN_SERVICES_BY_ROOT.pop(root, None)
    state.DESCRIPTION_CACHE.clear()


def _pending(tid, *, work_id=None, dispatch_key=None, run_id=None,
             assistant_id="general-agent"):
    return threads._runs().create(tid, assistant_id, "brief",
                                  run_id=run_id,
                                  work_id=work_id, dispatch_key=dispatch_key,
                                  origin="dispatch")


def _settle(tid, run, status, *, result=None, error=None):
    """A real settlement: a claimed run moves to any terminal status.
    ``pending`` only permits running/success/timeout/cancelled, so every
    other status (interrupted, error) is claimed first."""
    if status not in ("running", "success", "timeout", "cancelled"):
        threads._runs().claim(tid, run.id)
    return threads._runs().transition(tid, run.id, status,
                                      result=result, error=error)




def _wakes(dispatcher=DISPATCHER):
    return [run for run in threads._runs().list(dispatcher)
            if run.origin == "dispatch-completion"]


def test_read_response_reads_target_thread_runs_not_global_scan(dispatch_world):
    target_run = _pending(TARGET, work_id=WORK, dispatch_key=DISPATCH_KEY)
    _settle(TARGET, target_run, "success", result="target answer")
    state.record_dispatch(DISPATCHER, DISPATCH_KEY, TARGET, target_run.id)
    # A hidden child settles after the target; a global scan would let it
    # outrank the target's work.
    child = threads._runs().create(
        "sub-hidden0000000001", "general-agent", "child brief",
        mode="child", parent_thread_id=TARGET, parent_run_id=target_run.id,
        dispatch_key="sub:hidden0000000001")
    threads._runs().claim("sub-hidden0000000001", child.id)
    threads._runs().transition("sub-hidden0000000001", child.id, "success",
                               result="unrelated private result")
    # The hidden child is the most recent run globally; a global scan would
    # let it outrank the target's work.
    assert any(run.result == "unrelated private result"
               for run in threads._runs().scan_all())
    assert threads._dispatch_read_response(TARGET) == "target answer"


def test_read_response_reports_terminal_error_without_checkpoint(dispatch_world):
    run = _pending(TARGET, work_id=WORK, dispatch_key=DISPATCH_KEY)
    _settle(TARGET, run, "error", error="worker crashed")
    assert (threads._dispatch_read_response(TARGET)
            == f"Dispatched thread {TARGET} finished as error: worker crashed")


def test_completion_wakes_dispatcher_once_and_dedupes(dispatch_world):
    target_run = _pending(TARGET, work_id=WORK, dispatch_key=DISPATCH_KEY)
    settled = _settle(TARGET, target_run, "success", result="target answer")
    state.record_dispatch(DISPATCHER, DISPATCH_KEY, TARGET, settled.id)
    wake = threads._complete_dispatch_handoff(settled)
    assert wake is not None
    assert wake.thread_id == DISPATCHER
    assert wake.dispatch_key == f"dispatch-completion:{settled.id}"
    assert threads._complete_dispatch_handoff(settled) is None
    assert len(_wakes()) == 1


def test_approval_successor_resolves_through_registry(dispatch_world):
    registered = _pending(TARGET, work_id=WORK, dispatch_key=DISPATCH_KEY)
    state.record_dispatch(DISPATCHER, DISPATCH_KEY, TARGET, registered.id)
    successor = _pending(TARGET, work_id=WORK,
                         dispatch_key="approval:slice-1")
    _settle(TARGET, successor, "success", result="approved answer")
    dispatcher, resolved = threads._dispatch_association(successor)
    assert dispatcher == DISPATCHER
    assert resolved.id == registered.id
    # An ordinary run with no registry record is not a dispatch.
    plain = _pending(TARGET, work_id="other")
    assert threads._dispatch_association(plain) == (None, plain)


def test_startup_reconciles_the_logical_work_not_only_the_registered_run(dispatch_world):
    registered = _pending(TARGET, work_id=WORK, dispatch_key=DISPATCH_KEY)
    _settle(TARGET, registered, "interrupted")
    state.record_dispatch(DISPATCHER, DISPATCH_KEY, TARGET, registered.id)
    successor = _pending(TARGET, work_id=WORK, dispatch_key="approval:slice-1")
    _settle(TARGET, successor, "success", result="approved answer")
    threads._reconcile_dispatch_wakes()
    wakes = _wakes()
    assert len(wakes) == 1
    assert wakes[0].dispatch_key == f"dispatch-completion:{registered.id}"
    assert wakes[0].result is None
    # Re-running reconciliation is a no-op: the wake key deduplicates.
    threads._reconcile_dispatch_wakes()
    assert len(_wakes()) == 1


def test_startup_reconciliation_waits_for_unsettled_work(dispatch_world):
    registered = _pending(TARGET, work_id=WORK, dispatch_key=DISPATCH_KEY)
    _settle(TARGET, registered, "interrupted")
    state.record_dispatch(DISPATCHER, DISPATCH_KEY, TARGET, registered.id)
    threads._reconcile_dispatch_wakes()
    assert _wakes() == []


def test_replay_reconciles_an_already_terminal_worker(dispatch_world,
                                                      monkeypatch):
    run_id = "replayed-worker"
    run = _pending(TARGET, work_id=WORK, dispatch_key=DISPATCH_KEY,
                   run_id=run_id)
    _settle(TARGET, run, "success",
            result="worker finished before the crash")
    # The resumed dispatcher turn replays the tool call; the core's
    # dispatch-key dedupe returns the existing worker.
    monkeypatch.setattr(threads, "create_thread_with_message_core",
                        lambda *args, **kwargs: (TARGET, run_id, "domain"))
    ctx = DispatchContext(dispatcher_tid=DISPATCHER,
                          dispatcher_work_id="dispatcher-work",
                          on_dispatch=threads._dispatch_on_target,
                          on_new=threads._dispatch_on_new_thread,
                          on_read=threads._dispatch_read_response)
    with dispatch_context(ctx):
        result = threads._dispatch_on_new_thread("domain", "brief", "call-1")
    assert result == {"thread_id": TARGET, "status": "dispatched",
                      "run_id": run_id}
    key = f"dispatch:{ctx.dispatcher_work_id}:call-1"
    record = state.dispatch_record(DISPATCHER, key)
    assert record is not None and record["target_run_id"] == run_id
    wakes = _wakes()
    assert len(wakes) == 1
    assert wakes[0].dispatch_key == f"dispatch-completion:{run_id}"
    # A second replay restores the same association without a second wake.
    with dispatch_context(ctx):
        threads._dispatch_on_new_thread("domain", "brief", "call-1")
    assert len(_wakes()) == 1


def test_replay_reconciles_a_terminal_existing_target(dispatch_world,
                                                      monkeypatch):
    """Crash gap on an existing target: the Run persisted, the record not,
    startup finished the target, the resumed dispatcher replays the tool
    call.  The replay restores the association and must deliver the lost
    completion wake, not merely schedule nothing.
    """
    run_id = "existing-target-worker"
    run = _pending(TARGET, work_id=WORK, dispatch_key=DISPATCH_KEY,
                   run_id=run_id)
    _settle(TARGET, run, "success",
            result="finished before the crash, no record written")
    monkeypatch.setattr(threads, "_dispatch_target_assistant",
                        lambda tid: "general-agent")
    ctx = DispatchContext(dispatcher_tid=DISPATCHER,
                          dispatcher_work_id="dispatcher-work",
                          on_dispatch=threads._dispatch_on_target,
                          on_new=threads._dispatch_on_new_thread,
                          on_read=threads._dispatch_read_response)
    with dispatch_context(ctx):
        result = threads._dispatch_on_target(TARGET, "brief", "call-1")
    assert result == {"thread_id": TARGET, "status": "dispatched",
                      "run_id": run_id}
    key = f"dispatch:{ctx.dispatcher_work_id}:call-1"
    record = state.dispatch_record(DISPATCHER, key)
    assert record is not None and record["target_run_id"] == run_id
    wakes = _wakes()
    assert len(wakes) == 1
    assert wakes[0].dispatch_key == f"dispatch-completion:{run_id}"
    # A second replay is idempotent: no second wake.
    with dispatch_context(ctx):
        threads._dispatch_on_target(TARGET, "brief", "call-1")
    assert len(_wakes()) == 1


def test_replay_reconciles_a_settled_successor_of_an_interrupted_original(
        dispatch_world, monkeypatch):
    """Crash gap on a new target whose original Run was interrupted at
    startup: a same-work successor finished the logical work.  The replay
    must resolve the logical work's settled outcome, not only the
    registered physical Run's status.
    """
    run_id = "interrupted-original"
    registered = _pending(TARGET, work_id=WORK, dispatch_key=DISPATCH_KEY,
                          run_id=run_id)
    _settle(TARGET, registered, "interrupted")
    successor = _pending(TARGET, work_id=WORK,
                         dispatch_key="approval:slice-1")
    _settle(TARGET, successor, "success", result="successor finished it")
    monkeypatch.setattr(threads, "create_thread_with_message_core",
                        lambda *args, **kwargs: (TARGET, run_id, "domain"))
    ctx = DispatchContext(dispatcher_tid=DISPATCHER,
                          dispatcher_work_id="dispatcher-work",
                          on_dispatch=threads._dispatch_on_target,
                          on_new=threads._dispatch_on_new_thread,
                          on_read=threads._dispatch_read_response)
    with dispatch_context(ctx):
        result = threads._dispatch_on_new_thread("domain", "brief", "call-1")
    assert result == {"thread_id": TARGET, "status": "dispatched",
                      "run_id": run_id}
    key = f"dispatch:{ctx.dispatcher_work_id}:call-1"
    record = state.dispatch_record(DISPATCHER, key)
    assert record is not None and record["target_run_id"] == run_id
    wakes = _wakes()
    assert len(wakes) == 1
    # The wake stands for the registered run (the association's anchor).
    assert wakes[0].dispatch_key == f"dispatch-completion:{run_id}"


# --- R2 admission-path regressions -------------------------------------


def test_record_dispatch_does_not_resurrect_a_deleted_dispatcher(
        dispatch_world):
    """The registry is owned by the dispatcher's lifetime.

    A recursive parent create would resurrect a dispatcher deleted
    between the check and the write, leaving an orphan ``dispatches/``
    tree.  The leaf must publish under an existing dispatcher only.
    """
    root = state.MANAGER.root_dir
    state.record_dispatch(DISPATCHER, DISPATCH_KEY, TARGET, "run-1")
    record = state.dispatch_record(DISPATCHER, DISPATCH_KEY)
    assert record is not None and record["target_run_id"] == "run-1"
    assert os.path.isfile(
        state._dispatch_record_path(DISPATCHER, DISPATCH_KEY))

    shutil.rmtree(os.path.join(root, DISPATCHER))
    with pytest.raises(FileNotFoundError):
        state.record_dispatch(DISPATCHER, "dispatch:dispatcher-work:call-2",
                              TARGET, "run-2")
    # The dead dispatcher stays dead: no directory, no record.
    assert not os.path.exists(os.path.join(root, DISPATCHER))
    assert state.dispatch_record(DISPATCHER,
                                 "dispatch:dispatcher-work:call-2") is None


def test_dispatcher_deleted_between_check_and_registry_creation(
        dispatch_world, monkeypatch):
    """The deletion race the pre-check test misses: the dispatcher
    directory is deleted *after* the existence check returns True and
    *before* the registry directory is created.  A recursive parent
    create would resurrect it; the non-recursive mkdir must fail with
    ``FileNotFoundError`` and leave the dispatcher dead.
    """
    root = state.MANAGER.root_dir
    dispatcher_dir = os.path.join(root, DISPATCHER)
    # The first record warms the registry (dispatches/ already exists),
    # exactly as production does before the raced call.
    state.record_dispatch(DISPATCHER, DISPATCH_KEY, TARGET, "run-1")
    real_isdir = os.path.isdir
    raced = []

    def race_isdir(path):
        result = real_isdir(path)
        if (result and not raced
                and os.path.normpath(path) == os.path.normpath(dispatcher_dir)):
            raced.append(True)
            shutil.rmtree(dispatcher_dir)
        return result

    monkeypatch.setattr(state.os.path, "isdir", race_isdir)
    with pytest.raises(FileNotFoundError):
        state.record_dispatch(DISPATCHER, "dispatch:dispatcher-work:call-2",
                              TARGET, "run-2")
    assert raced == [True]
    # The dead dispatcher stays dead: no directory, no record.
    assert not os.path.exists(dispatcher_dir)
    assert state.dispatch_record(DISPATCHER,
                                 "dispatch:dispatcher-work:call-2") is None


def test_empty_reservation_is_re_adopted_not_replayed_as_work(
        dispatch_world):
    """A crash right after ``reserve_visible`` leaves a reserved directory
    with no status.  The retry must restore initialization ownership
    (re-project ``initializing`` with its ``pending_run_id``) instead of
    replaying a bare directory as accepted work.
    """
    thread_id = "20261221000009-reserved"
    tid = state.MANAGER.reserve_visible("deepagents", thread_id)
    assert tid == thread_id
    assert not state._has_persisted_status(tid)

    tid2, run_id, _ = threads.create_thread_with_message_core(
        "brief", None, thread_id=thread_id)
    assert tid2 == thread_id
    status = state._get_status(tid)
    assert status["stage"] == "initializing"
    assert status["pending_run_id"] == run_id
    assert threads._runs().get(tid, run_id).status == "pending"


def test_genuine_replay_keeps_the_persisted_status(dispatch_world):
    """The re-adoption guard must not fire on a real replay: a thread
    with a persisted status is never re-projected to ``initializing``,
    and the dispatch-key dedupe returns the same accepted Run.
    """
    thread_id = "20261221000010-replayed"
    tid, run_id, _ = threads.create_thread_with_message_core(
        "brief", None, thread_id=thread_id, dispatch_key=DISPATCH_KEY)
    state._set_status(tid, "ready")

    tid2, run_id2, _ = threads.create_thread_with_message_core(
        "brief", None, thread_id=thread_id, dispatch_key=DISPATCH_KEY)
    assert run_id2 == run_id
    assert state._get_status(tid)["stage"] == "ready"
    assert state._get_status(tid).get("pending_run_id") is None


def test_dispatch_first_turn_is_not_user_provenance(dispatch_world):
    """A dispatch worker's first Run carries ``origin="dispatch"`` and no
    ``user_event_id``; an ordinary browser first turn keeps user
    provenance.  The old unconditional ``user_origin=True`` would have
    raised in the RunService provenance guard.
    """
    thread_id = "dispatch-" + "0" * 24
    tid, run_id, _ = threads.create_thread_with_message_core(
        "brief", None, thread_id=thread_id, dispatch_key=DISPATCH_KEY,
        origin="dispatch")
    run = threads._runs().get(tid, run_id)
    assert run.origin == "dispatch"
    assert run.user_event_id is None

    tid2, run_id2, _ = threads.create_thread_with_message_core("hello", None)
    run2 = threads._runs().get(tid2, run_id2)
    assert run2.origin is None
    assert run2.user_event_id == run2.id

def test_number_without_retained_listing_asks_for_a_fresh_list(
        dispatch_world, monkeypatch):
    """R2 finding 1, before acceptance: an UNACCEPTED numbered selector with
    no retained listing asks for a fresh list.  A rebuilt binding has no
    listing and the key is not yet accepted, so a number would resolve
    against the live — reordered — catalog and guess.  It must not reach
    admission.
    """
    worker_b = "20261221000002-worker-b"
    os.makedirs(os.path.join(state.MANAGER.root_dir, worker_b), exist_ok=True)
    monkeypatch.setattr(threads, "_dispatch_target_assistant",
                        lambda tid: "general-agent")
    order = [TARGET, worker_b, DISPATCHER]
    monkeypatch.setattr(state.MANAGER, "list", lambda: list(order))
    catalog = ThreadCatalog(state.MANAGER)
    runtime = SimpleNamespace(tool_call_id="call-unaccepted")

    ctx = DispatchContext(dispatcher_tid=DISPATCHER,
                          dispatcher_work_id="dispatcher-work",
                          on_dispatch=threads._dispatch_on_target,
                          on_new=threads._dispatch_on_new_thread,
                          on_read=threads._dispatch_read_response,
                          on_accepted=threads._dispatch_accepted)
    with dispatch_context(ctx):
        # a rebuilt binding: no list_threads call, so no retained listing.
        rebuilt = dispatch_tools(catalog, [],
                                 on_dispatch=threads._dispatch_on_target,
                                 on_new=threads._dispatch_on_new_thread,
                                 on_read=threads._dispatch_read_response,
                                 on_accepted=threads._dispatch_accepted)
        refusal = rebuilt[1]("1", "brief", runtime)

    assert isinstance(refusal, str) and "list_threads" in refusal
    assert not any(r.dispatch_key == "dispatch:dispatcher-work:call-unaccepted"
                   for r in threads._runs().scan_all())


def test_accepted_key_replay_resolves_the_original_target(
        dispatch_world, monkeypatch):
    """R2 finding 1, the causal replay through the real tool: dispatch A,
    reorder the catalog so A's number now means B, rebuild the tool with no
    listing, and replay the SAME tool-call key.  The host-owned accepted
    lookup answers before the mutable selector, so the replay recovers A's
    Run and acknowledges A — zero second Runs, no overwritten record.
    """
    worker_b = "20261221000002-worker-b"
    os.makedirs(os.path.join(state.MANAGER.root_dir, worker_b), exist_ok=True)
    with open(os.path.join(state.MANAGER.root_dir, TARGET,
                           "description.txt"), "w") as fh:
        fh.write("worker-a-topic\n")
    with open(os.path.join(state.MANAGER.root_dir, worker_b,
                           "description.txt"), "w") as fh:
        fh.write("worker-b-topic\n")
    monkeypatch.setattr(threads, "_dispatch_target_assistant",
                        lambda tid: "general-agent")
    order = [TARGET, worker_b, DISPATCHER]
    monkeypatch.setattr(state.MANAGER, "list", lambda: list(order))
    catalog = ThreadCatalog(state.MANAGER)
    key = "dispatch:dispatcher-work:call-1"
    runtime = SimpleNamespace(tool_call_id="call-1")

    def tools():
        return dispatch_tools(catalog, [],
                              on_dispatch=threads._dispatch_on_target,
                              on_new=threads._dispatch_on_new_thread,
                              on_read=threads._dispatch_read_response,
                              on_accepted=threads._dispatch_accepted)

    ctx = DispatchContext(dispatcher_tid=DISPATCHER,
                          dispatcher_work_id="dispatcher-work",
                          on_dispatch=threads._dispatch_on_target,
                          on_new=threads._dispatch_on_new_thread,
                          on_read=threads._dispatch_read_response,
                          on_accepted=threads._dispatch_accepted)
    with dispatch_context(ctx):
        first_binding = tools()
        # list_threads returns numbered TEXT, not JSON (the contract).
        assert first_binding[0]().startswith("1. ")
        first = json.loads(first_binding[1]("1", "brief", runtime))
        assert first["dispatched"] == TARGET
        record = state.dispatch_record(DISPATCHER, key)
        assert record is not None and record["target_tid"] == TARGET
        a_run = record["target_run_id"]

        # the catalog reorders and the tool set is rebuilt: no listing.
        order.reverse()
        second = tools()[1]("1", "brief", runtime)

    # the accepted key resolved before the selector: A's acknowledgement.
    ack = json.loads(second)
    assert ack["dispatched"] == TARGET
    assert ack["description"] == "worker-a-topic"
    # no second Run, no overwritten association.
    record2 = state.dispatch_record(DISPATCHER, key)
    assert record2["target_tid"] == TARGET
    assert record2["target_run_id"] == a_run
    keyed = [r for r in threads._runs().scan_all() if r.dispatch_key == key]
    assert len(keyed) == 1 and keyed[0].thread_id == TARGET


def test_host_backstop_record_wins_over_resolved_tid(
        dispatch_world, monkeypatch):
    """R2 finding 1, host backstop: a direct caller replays the same key
    against a different (reordered) target.  The host's own accepted lookup
    wins over the resolved tid — no second Run, no overwritten record, and a
    repeated accepted replay stays idempotent.
    """
    worker_b = "20261221000002-worker-b"
    os.makedirs(os.path.join(state.MANAGER.root_dir, worker_b), exist_ok=True)
    registered = _pending(TARGET, work_id=WORK, dispatch_key=DISPATCH_KEY)
    state.record_dispatch(DISPATCHER, DISPATCH_KEY, TARGET, registered.id)
    monkeypatch.setattr(threads, "_dispatch_target_assistant",
                        lambda tid: "general-agent")
    ctx = DispatchContext(dispatcher_tid=DISPATCHER,
                          dispatcher_work_id="dispatcher-work",
                          on_dispatch=threads._dispatch_on_target,
                          on_new=threads._dispatch_on_new_thread,
                          on_read=threads._dispatch_read_response,
                          on_accepted=threads._dispatch_accepted)
    with dispatch_context(ctx):
        for _ in range(2):  # repeated accepted replay
            result = threads._dispatch_on_target(worker_b, "brief", "call-1")
    assert result == {"thread_id": TARGET, "status": "dispatched",
                      "run_id": registered.id}
    assert threads._runs().list(worker_b) == []
    record = state.dispatch_record(DISPATCHER, DISPATCH_KEY)
    assert record["target_tid"] == TARGET
    assert record["target_run_id"] == registered.id


def test_accepted_replay_schedules_unfinished_work(dispatch_world,
                                                    monkeypatch):
    """R2 blocker 1, pending: the accepted Run is unfinished and the queue
    step was interrupted.  The replayed tool call routes the original target
    through the host's dispatch path, which schedules the unfinished work —
    without admitting a second Run.
    """
    with open(os.path.join(state.MANAGER.root_dir, TARGET,
                           "description.txt"), "w") as fh:
        fh.write("worker-a-topic\n")
    monkeypatch.setattr(threads, "_dispatch_target_assistant",
                        lambda tid: "general-agent")
    order = [TARGET, DISPATCHER]
    monkeypatch.setattr(state.MANAGER, "list", lambda: list(order))
    catalog = ThreadCatalog(state.MANAGER)
    key = "dispatch:dispatcher-work:call-1"
    runtime = SimpleNamespace(tool_call_id="call-1")
    scheduled = []
    monkeypatch.setattr(threads, "_dispatch_pending_after",
                        lambda *a: scheduled.append(a))

    def tools():
        return dispatch_tools(catalog, [],
                              on_dispatch=threads._dispatch_on_target,
                              on_new=threads._dispatch_on_new_thread,
                              on_read=threads._dispatch_read_response,
                              on_accepted=threads._dispatch_accepted)

    ctx = DispatchContext(dispatcher_tid=DISPATCHER,
                          dispatcher_work_id="dispatcher-work",
                          on_dispatch=threads._dispatch_on_target,
                          on_new=threads._dispatch_on_new_thread,
                          on_read=threads._dispatch_read_response,
                          on_accepted=threads._dispatch_accepted)
    with dispatch_context(ctx):
        first = tools()
        assert first[0]().startswith("1. ")
        ack = json.loads(first[1]("1", "brief", runtime))
        assert ack["dispatched"] == TARGET
        record = state.dispatch_record(DISPATCHER, key)
        a_run = record["target_run_id"]
        runs_before = threads._runs().list(TARGET)
        assert len(runs_before) == 1 and runs_before[0].status == "pending"

        # the queue step was interrupted: the accepted Run is still
        # pending.  A rebuilt tool with no listing replays the same key.
        scheduled.clear()
        replay = tools()[1]("1", "brief", runtime)

    replay_ack = json.loads(replay)
    assert replay_ack["dispatched"] == TARGET
    assert replay_ack["description"] == "worker-a-topic"
    # the original was scheduled, not re-admitted: one Run, no overwrite.
    assert scheduled and all(call[0] == TARGET for call in scheduled)
    assert len(threads._runs().list(TARGET)) == 1
    record2 = state.dispatch_record(DISPATCHER, key)
    assert record2["target_run_id"] == a_run


def test_accepted_replay_restores_the_missing_completion_wake(
        dispatch_world, monkeypatch):
    """R2 blocker 1, settled: the original's logical work settled without
    its completion wake firing.  The replayed tool call restores exactly one
    wake; a second replay stays at exactly one (the wake key dedupes).
    """
    with open(os.path.join(state.MANAGER.root_dir, TARGET,
                           "description.txt"), "w") as fh:
        fh.write("worker-a-topic\n")
    monkeypatch.setattr(threads, "_dispatch_target_assistant",
                        lambda tid: "general-agent")
    order = [TARGET, DISPATCHER]
    monkeypatch.setattr(state.MANAGER, "list", lambda: list(order))
    catalog = ThreadCatalog(state.MANAGER)
    key = "dispatch:dispatcher-work:call-1"
    runtime = SimpleNamespace(tool_call_id="call-1")

    def tools():
        return dispatch_tools(catalog, [],
                              on_dispatch=threads._dispatch_on_target,
                              on_new=threads._dispatch_on_new_thread,
                              on_read=threads._dispatch_read_response,
                              on_accepted=threads._dispatch_accepted)

    ctx = DispatchContext(dispatcher_tid=DISPATCHER,
                          dispatcher_work_id="dispatcher-work",
                          on_dispatch=threads._dispatch_on_target,
                          on_new=threads._dispatch_on_new_thread,
                          on_read=threads._dispatch_read_response,
                          on_accepted=threads._dispatch_accepted)
    with dispatch_context(ctx):
        first = tools()
        assert first[0]().startswith("1. ")
        ack = json.loads(first[1]("1", "brief", runtime))
        assert ack["dispatched"] == TARGET
        record = state.dispatch_record(DISPATCHER, key)
        a_run = record["target_run_id"]

        # the worker's logical work settled, but the completion hook never
        # fired: no wake exists yet.
        run = threads._runs().get(TARGET, a_run)
        _settle(TARGET, run, "success", result="worker finished")
        assert _wakes() == []

        # a rebuilt tool with no listing replays the same key.
        replay = tools()[1]("1", "brief", runtime)

    replay_ack = json.loads(replay)
    assert replay_ack["dispatched"] == TARGET
    assert replay_ack["description"] == "worker-a-topic"
    wakes = _wakes()
    assert len(wakes) == 1
    assert wakes[0].dispatch_key == f"dispatch-completion:{a_run}"
    # a second replay stays at exactly one wake.
    with dispatch_context(ctx):
        tools()[1]("1", "brief", runtime)
    assert len(_wakes()) == 1


def test_optional_on_accepted_does_not_raise(dispatch_world, monkeypatch):
    """R2 blocker 2: a default context (no on_accepted) must not raise
    TypeError.  The resolved lookup is unavailable, so the tool relays the
    directive rather than treating the key as unaccepted and re-guessing.
    """
    monkeypatch.setattr(threads, "_dispatch_target_assistant",
                        lambda tid: "general-agent")
    order = [TARGET, DISPATCHER]
    monkeypatch.setattr(state.MANAGER, "list", lambda: list(order))
    catalog = ThreadCatalog(state.MANAGER)
    runtime = SimpleNamespace(tool_call_id="call-1")

    ctx = DispatchContext(dispatcher_tid=DISPATCHER,
                          dispatcher_work_id="dispatcher-work",
                          on_dispatch=threads._dispatch_on_target,
                          on_new=threads._dispatch_on_new_thread,
                          on_read=threads._dispatch_read_response)
    tools = dispatch_tools(catalog, [],
                           on_dispatch=threads._dispatch_on_target,
                           on_new=threads._dispatch_on_new_thread,
                           on_read=threads._dispatch_read_response)
    with dispatch_context(ctx):
        result = tools[1]("1", "brief", runtime)

    assert isinstance(result, str) and "on_accepted" in result
    assert state.dispatch_record(
        DISPATCHER, "dispatch:dispatcher-work:call-1") is None
