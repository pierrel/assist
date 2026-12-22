"""Dispatch wake settlement against the real RunService contract.

Causal regressions for the five settlement paths: per-target response
reads (a global scan leaks unrelated results), per-thread wake
deduplication, same-work association for a successor whose own key is
unregistered, startup reconciliation of a logical work's outcome (not
only the registered run), and replay of an already-terminal worker after
a crash before its registry record.  Synthetic ids throughout.
"""
import os

import pytest

from assist.dispatch import DispatchContext, dispatch_context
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