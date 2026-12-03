"""Scheduled siblings survive a completion wake's fair execution slices."""
from types import SimpleNamespace

import pytest

from assist.browser import authority, manager as browser
from assist.thread_queue import ThreadAffinityQueue, ThreadPauseRequested
from manage.web import threads
from manage.web.protocol_service import SERVICE


@pytest.mark.parametrize("intervening", ["none", "new_user", "cancel_child", "owner_after_release"])
@pytest.mark.parametrize("earlier_user", [False, True])
def test_completion_wake_does_not_revoke_scheduled_sibling(monkeypatch, tmp_path, intervening, earlier_user):
    monkeypatch.setattr(threads.MANAGER, "root_dir", str(tmp_path))
    monkeypatch.setattr(threads, "THREAD_QUEUE", ThreadAffinityQueue())
    monkeypatch.setattr(threads, "EGRESS_STORE", None)
    monkeypatch.setattr(threads, "configured_directory", lambda: None)
    monkeypatch.setattr(browser, "configured_directory", lambda: None)
    monkeypatch.setattr(browser.BrowserManager, "_sessions", {})
    monkeypatch.setattr(browser.BrowserManager, "_reconciled_roots", {str(tmp_path)})
    monkeypatch.setattr(browser.BrowserManager, "reconcile_startup", lambda *_a: True)
    monkeypatch.setattr(browser.BrowserManager, "ready_for_browser", lambda *_a: False)
    monkeypatch.setattr(browser.SandboxManager, "_containers", {})
    def cleanup(work_dir, expected=None):
        container = browser.SandboxManager._containers.pop(work_dir, None)
        if container is not None:
            with authority.fence(str(tmp_path), "parent") as state:
                owner = state.lease["owner_run_id"]
                state.remove_generation(owner, container.id)
                state.clear(owner)
    monkeypatch.setattr(browser.SandboxManager, "cleanup", cleanup)
    monkeypatch.setattr(browser.BrowserSession, "_capture_storage", lambda _s: None)
    monkeypatch.setattr(browser, "_bounded_cli", lambda *_a, **_k: b"")
    monkeypatch.setattr(threads, "get_cached_description", lambda *_a: "Synthetic task")
    submitted, calls = [], []
    monkeypatch.setattr(threads._RESUME_SCHEDULER, "submit",
                        lambda run_id, tid, **_k: submitted.append((run_id, tid)))
    threads.MANAGER.reserve("parent")
    if earlier_user:
        earlier = threads._create_run("parent", "Earlier unrelated user request", user_origin=True)
        threads._runs().claim("parent", earlier.id)
        threads._runs().transition("parent", earlier.id, "success", result="done")
    parent = threads._create_run("parent", "Check two synthetic venues")
    assert parent.user_event_id is None
    threads._runs().claim("parent", parent.id)
    threads._runs().transition("parent", parent.id, "success", result="delegated")
    children = []
    for index in range(2):
        tid = f"sub-sibling-{index}"
        metadata = {"parent_thread_id": "parent", "parent_run_id": parent.id,
                    "dispatch_key": f"sibling-{index}"}
        SERVICE.create_thread(tid, metadata)
        children.append(SERVICE.create_run(tid, "context-agent", "Inspect venue", metadata=metadata))

    def backend(tid, **kwargs):
        container = SimpleNamespace(id="synthetic-generation")
        work_dir = threads.MANAGER.thread_default_working_dir(tid)
        browser.SandboxManager._containers[work_dir] = container
        with authority.fence(str(tmp_path), tid) as state:
            sequence = max((run.admission_sequence for run in threads._runs().list(tid)
                            if run.user_event_id == run.id), default=0)
            state.begin(kwargs["owner_run_id"], sequence)
            state.add_generation(kwargs["owner_run_id"], container.id)
        return SimpleNamespace(container=container)

    monkeypatch.setattr(threads, "_get_sandbox_backend", backend)

    class Chat:
        agent = None
        on_queue_state = None
        def __init__(self, tid):
            self.tid = tid
        def pending_reply(self):
            return None
        def message(self, _text):
            calls.append(self.tid)
            if self.tid == "parent":
                raise ThreadPauseRequested("synthetic fairness boundary")
            return "venue checked"
        def resume(self):
            calls.append("parent-resumed")
            return "first venue reviewed"

    monkeypatch.setattr(threads.MANAGER, "get", lambda tid, **_k: Chat(tid))
    # A real terminal child handoff creates an ordinary parent message. Its
    # model/sandbox are synthetic; Run admission and lifetime fencing are real.
    threads._execute_child_run(children[0])
    assert threads._runs().get(children[0].thread_id, children[0].id).status == "success"
    wake = next(run for run in threads._runs().list("parent")
                if run.origin == "task-completion")
    threads._execute_run(wake.id, "parent")
    assert threads._runs().get("parent", wake.id).status == "interrupted"
    session = browser.BrowserManager.current_session("parent")
    assert session is not None and session.paused
    parent_resume = next(run for run in threads._runs().list("parent")
                         if run.work_id == wake.work_id and run.resume)
    if intervening == "new_user":
        threads._create_run("parent", "A different user instruction", user_origin=True)
    elif intervening == "cancel_child":
        SERVICE.cancel_run(children[1].thread_id, children[1].id)
    threads._execute_run(children[1].id, children[1].thread_id)
    sibling = threads._runs().get(children[1].thread_id, children[1].id)
    if intervening in {"new_user", "cancel_child"}:
        assert sibling.status == ("error" if intervening == "new_user" else "cancelled")
        if intervening == "new_user":
            assert sibling.error == "child belongs to an earlier execution lifetime"
        assert (sibling.id, sibling.thread_id) not in session.held_runs
        assert calls == [children[0].thread_id, "parent"]
        return
    assert sibling.status == "pending", sibling.error
    assert (sibling.id, sibling.thread_id) in session.held_runs
    assert not any(run.dispatch_key == f"task-completion:{sibling.id}"
                   for run in threads._runs().list("parent"))
    threads._execute_run(parent_resume.id, "parent")
    assert threads._runs().get("parent", parent_resume.id).status == "success"
    assert browser.BrowserManager.current_session("parent") is None
    assert (sibling.id, sibling.thread_id) in submitted
    if intervening == "owner_after_release":
        new_owner = threads._create_run("parent", "A different user instruction", user_origin=True)
        threads._execute_run(new_owner.id, "parent")
        new_session = browser.BrowserManager.current_session("parent")
        assert new_session is not None and new_session.work_id == new_owner.work_id
    threads._execute_run(sibling.id, sibling.thread_id)
    sibling = threads._runs().get(sibling.thread_id, sibling.id)
    if intervening == "owner_after_release":
        assert sibling.status == "error"
        assert sibling.error == "child belongs to an earlier execution lifetime"
        assert browser.BrowserManager.current_session("parent") is new_session
        assert calls == [children[0].thread_id, "parent", "parent-resumed", "parent"]
        return
    assert sibling.status == "success", sibling.error
    assert calls == [children[0].thread_id, "parent", "parent-resumed", children[1].thread_id]
