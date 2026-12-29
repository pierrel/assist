"""End-to-end regression test for `_process_message`.

The 2026-05-30 sandbox-defer-until-queue PR (#117) initially shipped
with a `THREAD_QUEUE` NameError — the symbol was referenced in
`_process_message` but never imported in `manage/web/threads.py`.  The
existing test suite missed it because `tests/test_web_review.py` stubs
`_process_message` wholesale, and no other test actually runs the
function end-to-end.

This file plugs that gap.  It POSTs to the real
``/thread/{tid}/message`` route via FastAPI's `TestClient`, lets the
background task run, and asserts the thread reaches ``status="ready"``
without crashing inside ``_process_message``.

What this test runs FOR REAL (catches regressions in):
  - The FastAPI route handler and `BackgroundTasks` scheduling
  - `_process_message`'s top-level flow (imports, status writes,
    exception handling)
  - The `THREAD_QUEUE.acquire(...)` block (catches missing-import
    and contextvar-handling regressions)
  - The post-acquire status sequence
  - Browser generation readiness and ThreadManager skill/tool composition
    in the full-ID binding regression

What is STUBBED (NOT exercised here — would need an integration test
with real Docker + a real LLM):
  - `_get_sandbox_backend` — stubbed at the external Docker boundary,
    usually to None (Docker unavailable), or to raise after registration
    in the creation-failure regression
  - The model/graph construction — usually `MANAGER.get` returns a fake
    chat; the full-ID regression runs it and stubs the Thread constructor
  - The domain-manager sync and description-generation paths
"""
import os
import time

import pytest
from fastapi.testclient import TestClient

from manage import web
from manage.web import threads
from manage.web.state import _get_status, _set_status
from assist.location import LOCATION_CONTEXT_KEY, LocationStore


def test_browser_send_script_requests_a_fresh_location_fix():
    """Each submitted web turn asks the browser for a current, not cached, fix."""
    assert "maximumAge:0" in threads._GEO_SEND_SCRIPT
    assert 'name="location_token"' in threads._RIDER_HIDDEN_INPUTS


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Repoint the singleton ThreadManager at a tmp dir + create one
    thread directory.  Match the pattern from test_web_review.py.
    """
    tdir = tmp_path / "thread-e2e"
    tdir.mkdir()
    from assist.browser.authority import mark_new_thread
    mark_new_thread(str(tmp_path), "thread-e2e")
    monkeypatch.setattr(web.MANAGER, "root_dir", str(tmp_path))
    monkeypatch.setattr(
        web.MANAGER, "thread_dir", lambda tid: str(tmp_path / tid)
    )
    # _process_message also calls MANAGER.thread_default_working_dir
    # (in the SandboxContainerLostError branch); point it at the same dir.
    monkeypatch.setattr(
        web.MANAGER, "thread_default_working_dir", lambda tid: str(tmp_path / tid),
    )
    monkeypatch.setattr(threads, "LOCATION_STORE", LocationStore(str(tmp_path)))
    return TestClient(web.app)


def _wait_for_terminal_status(tid: str, deadline_s: float = 5.0) -> dict:
    """Poll status.json until stage in {ready, error}, or fail.

    *Important:* `_get_status` returns ``{"stage": "ready"}`` as its
    DEFAULT when the file doesn't exist yet (see
    ``manage/web/state.py``).  Treating that default as "terminal" would
    let this test pass without `_process_message` ever having run — a
    false positive that defeats the regression purpose.  So gate on
    ``os.path.isfile(_status_path(tid))`` first; only when the
    BackgroundTask has actually written status.json do we consider
    ``stage`` terminal."""
    from manage.web.state import _get_status, _status_path
    path = _status_path(tid)
    end = time.time() + deadline_s
    while time.time() < end:
        if os.path.isfile(path):
            st = _get_status(tid)
            if st.get("stage") in ("ready", "error"):
                return st
        time.sleep(0.05)
    return _get_status(tid)


def test_post_message_runs_process_message_without_crashing(
    client, monkeypatch
):
    """The full POST → BackgroundTask → _process_message → THREAD_QUEUE
    acquire → sandbox-backend lookup → chat.message → status="ready"
    path runs without raising.  Regression: PR #117's initial commit
    broke this with a `THREAD_QUEUE` NameError that no existing test
    caught."""
    # Stub the sandbox backend lookup so the test doesn't require Docker.
    # Returning None is the same shape `_get_sandbox_backend` returns when
    # Docker is unavailable on the host.  Patch both the source binding
    # AND the threads-module's already-imported reference; _process_message
    # calls the latter.
    monkeypatch.setattr(
        "manage.web.state._get_sandbox_backend", lambda tid, tz=None, **_kwargs: None,
    )
    monkeypatch.setattr(
        "manage.web.threads._get_sandbox_backend", lambda tid, tz=None, **_kwargs: None,
    )

    # Stub MANAGER.get to return a minimal fake chat whose `.message()`
    # returns a canned response without touching the LLM or langgraph.
    class _FakeChat:
        thread_id = "thread-e2e"
        agent = None
        on_queue_state = None
        def message(self, text):
            return "ok"
        def description(self):
            return "desc"
        def pending_reply(self):
            return None

        def get_messages(self):
            return [{"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "ok"}]

    monkeypatch.setattr(
        web.MANAGER, "get",
        lambda tid, sandbox_backend=None, on_queue_state=None, configurable=None, triage=False, continuation=False: _FakeChat(),
    )
    monkeypatch.setattr(web.MANAGER, "touch", lambda tid: None)

    # Stub the domain-manager hook so the post-message sync block is a no-op.
    monkeypatch.setattr(
        "manage.web.threads._get_domain_manager", lambda tid: None,
    )

    # Stub description generation so it doesn't try to network.
    # IMPORTANT: `_process_message` does `from manage.web.state import
    # ... get_cached_description`, so the live binding is the one in
    # `manage.web.threads`'s module namespace — patching only the source
    # module (`manage.web.state.get_cached_description`) would leave the
    # imported reference unchanged.
    monkeypatch.setattr(
        "manage.web.threads.get_cached_description", lambda tid: "stub",
    )

    r = client.post(
        "/thread/thread-e2e/message",
        data={"text": "hello"},
        follow_redirects=False,
    )
    assert r.status_code == 303, r.text

    # The BackgroundTask runs in the same TestClient request cycle once
    # the response is consumed (anyio.to_thread.run_sync semantics under
    # the test client are synchronous for our purposes).  Give it a
    # short poll window in case of timing.
    status = _wait_for_terminal_status("thread-e2e", deadline_s=5.0)
    assert status.get("stage") == "ready", (
        f"_process_message did not reach 'ready' — final status: {status!r}. "
        f"This usually means an exception in _process_message itself, e.g. "
        f"a missing import (NameError) or a stub that didn't match the "
        f"call shape."
    )


# --- per-turn container teardown ------------------------------------------------
#
# One container per turn: _process_message must tear down the turn's sandbox in
# a `finally`, so it runs on the success path AND every error path.  These pin
# the wiring (the symptom — a real container being reaped — is covered un-mocked
# by tests/test_sandbox_per_turn.py's real-Docker test).


from tests.approval_helpers import checkpoint_chat

def _stub_happy_path(monkeypatch, chat):
    """Stub the sandbox lookup, MANAGER.get, and the post-message hooks so
    _process_message runs end-to-end against `chat`."""
    monkeypatch.setattr("manage.web.state._get_sandbox_backend", lambda tid, tz=None, **_kwargs: None)
    monkeypatch.setattr("manage.web.threads._get_sandbox_backend", lambda tid, tz=None, **_kwargs: None)
    chat.thread_id = "thread-e2e"
    monkeypatch.setattr(
        web.MANAGER, "get",
        lambda tid, sandbox_backend=None, on_queue_state=None, configurable=None, triage=False, continuation=False: checkpoint_chat(chat, configurable),
    )
    monkeypatch.setattr(web.MANAGER, "touch", lambda tid: None)
    monkeypatch.setattr("manage.web.threads._get_domain_manager", lambda tid: None)
    monkeypatch.setattr("manage.web.threads.get_cached_description", lambda tid: "stub")


def _spy_cleanup(monkeypatch):
    calls = []
    monkeypatch.setattr(
        threads.SandboxManager, "cleanup",
        classmethod(lambda cls, work_dir, expected=None: calls.append(work_dir)),
    )
    return calls


@pytest.mark.parametrize("matching_generation", [True, False])
def test_browser_binding_uses_full_sandbox_generation(
    client, monkeypatch, tmp_path, matching_generation,
):
    """Real web admission and skill composition use the journal's full ID."""
    from types import SimpleNamespace
    from assist.browser import authority, manager as browser
    from assist.sandbox import DockerSandboxBackend
    from assist.thread_manager import ThreadManager

    tid = "thread-e2e"
    generation = "a" * 64
    sandbox = DockerSandboxBackend(SimpleNamespace(id=generation))
    captured = {}

    class _Chat:
        def message(self, text):
            session = browser.BrowserManager._sessions.get(tid)
            captured["session"] = session
            if session is not None:
                session._fence_command()
            return "ok"

        def pending_reply(self):
            return None

        def get_messages(self):
            return []

        def get_raw_messages(self):
            return []

    chat = _Chat()
    _stub_happy_path(monkeypatch, chat)
    _spy_cleanup(monkeypatch)
    monkeypatch.setattr(web.MANAGER, "_model", object())
    monkeypatch.setattr(
        web.MANAGER, "get",
        lambda thread_id, **kwargs: ThreadManager.get(web.MANAGER, thread_id, **kwargs),
    )

    def construct_thread(*_args, **kwargs):
        captured["spec"] = kwargs["spec"]
        return chat

    monkeypatch.setattr("assist.thread_manager.Thread", construct_thread)
    monkeypatch.setattr(browser.BrowserManager, "_sessions", {})
    monkeypatch.setattr(browser.BrowserManager, "_reconciled_roots", {str(tmp_path)})
    monkeypatch.setattr(browser, "configured_directory", lambda: str(tmp_path))
    monkeypatch.setattr(browser, "browser_records", lambda *_args: {})

    def create_sandbox(_tid, *, owner_run_id, browser_capable, **_kwargs):
        assert browser_capable
        run = threads._runs().get(tid, owner_run_id)
        with authority.fence(str(tmp_path), tid) as state:
            state.begin(owner_run_id, run.admission_sequence)
            state.add_generation(owner_run_id, generation if matching_generation else "b" * 64)
        return sandbox

    monkeypatch.setattr(threads, "_get_sandbox_backend", create_sandbox)
    response = client.post(f"/thread/{tid}/message", data={"text": "Use the browser"},
                           follow_redirects=False)
    assert response.status_code == 303
    terminal = _wait_for_terminal_status(tid)
    if not matching_generation:
        assert terminal["stage"] == "error"
        assert "generation changed" in terminal["error"]
        assert "spec" not in captured
        assert not browser.BrowserManager._sessions
        return
    assert terminal.get("stage") == "ready"
    assert sandbox.id == generation[:12]
    tool_names = {getattr(tool, "name", getattr(tool, "__name__", ""))
                  for tool in captured["spec"].tools}
    assert ("browser_open" in tool_names) is matching_generation
    assert ("/browser-skill/" in captured["spec"].skill_sources) is matching_generation
    if matching_generation:
        assert captured["session"].sandbox_generation == generation
        assert captured["session"].closed
    else:
        assert captured["session"] is None
    assert not browser.BrowserManager._sessions


def test_process_message_kills_container_at_turn_end_on_success(client, monkeypatch):
    class _Chat:
        def message(self, text):
            return "ok"

        def pending_reply(self):
            return None
    _stub_happy_path(monkeypatch, _Chat())
    calls = _spy_cleanup(monkeypatch)

    r = client.post("/thread/thread-e2e/message", data={"text": "hi"},
                    follow_redirects=False)
    assert r.status_code == 303, r.text
    assert _wait_for_terminal_status("thread-e2e").get("stage") == "ready"

    assert len(calls) == 1, f"expected exactly one per-turn teardown, got {calls}"
    assert calls[0].endswith("thread-e2e"), f"teardown targeted the wrong work_dir: {calls}"


def test_quiet_run_choice_suppresses_the_completed_turn_new_badge(client, monkeypatch):
    """The worker uses the configured Run ID to project a quiet ready result."""
    from manage.web import state

    class _Chat:
        def message(self, _text):
            return "All clear"

        def pending_reply(self):
            return None

    chat = _Chat()
    _stub_happy_path(monkeypatch, chat)
    original_get = web.MANAGER.get

    def get_and_request_quiet(tid, **kwargs):
        config = kwargs.get("configurable") or {}
        if config.get("web_run_id"):
            assert threads._runs().request_quiet(tid, config["web_run_id"])
        return original_get(tid, **kwargs)

    monkeypatch.setattr(web.MANAGER, "get", get_and_request_quiet)
    state._UNSEEN.discard("thread-e2e")
    response = client.post("/thread/thread-e2e/message", data={"text": "Check status"},
                           follow_redirects=False)
    assert response.status_code == 303
    assert _wait_for_terminal_status("thread-e2e")["stage"] == "ready"
    assert not state._has_unseen_response("thread-e2e")


def test_durable_worker_publishes_reserved_phone_deltas_then_finishes_journal(client, monkeypatch):
    """The real Run worker, not a route helper, owns live journal publication."""
    from manage.web.run_stream import RunStreamJournal

    class _ObservedChat:
        def observe_message(self, text, publish, _reset):
            assert text == "hello"
            publish("hello ")
            publish("world")
            return "hello world"

        def pending_reply(self):
            return None

        def get_messages(self):
            return [{"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "hello world"}]

    journal = RunStreamJournal()
    run = threads._create_run("thread-e2e", "hello", work_id="phone-work")
    assert journal.reserve("thread-e2e", "phone-work")
    assert journal.activate("thread-e2e", "phone-work")
    _stub_happy_path(monkeypatch, _ObservedChat())
    monkeypatch.setattr(threads, "RUN_STREAMS", journal)

    threads._execute_run(run.id, "thread-e2e")

    snapshot = journal.read("thread-e2e", "phone-work")
    assert snapshot == {"attempt": 1, "deltas": [
        {"attempt": 1, "index": 1, "text": "hello "},
        {"attempt": 1, "index": 2, "text": "world"}],
        "truncated": False, "terminal": True}
    assert threads._runs().get("thread-e2e", run.id).status == "success"


def test_search_reference_reaches_phone_stream_and_durable_run(client, monkeypatch):
    """A bound source survives the actual web worker's stream and result writes."""
    from langchain_core.messages import AIMessage
    from assist import thread as thread_module
    from assist.thread_datastore import ThreadDataStore, ReferenceBindingMiddleware, register_source
    from manage.web.run_stream import RunStreamJournal

    url = "https://source.example/articles/exact-result"
    store = ThreadDataStore(web.MANAGER.thread_datastore_path("thread-e2e"))
    record_id = register_source(store, url, "Source")
    monkeypatch.setattr("assist.thread_datastore._current_store", lambda: store)
    ordinary = (" [Owner](https://owner.example/home)"
                " [Mail](https://mail.google.com/mail/u/0/#inbox/abc)"
                " `curl https://api.example/v1`")
    raw = f"See [Source](ref:{record_id})." + ordinary
    saved = ReferenceBindingMiddleware().after_model(
        {"messages": [AIMessage(content=raw, id="reply-1")]}, None)["messages"][0]

    thread = object.__new__(thread_module.Thread)
    thread.thread_id = "thread-e2e"
    thread.on_queue_state = None
    thread.runconfig = {"configurable": {"thread_id": "thread-e2e"}}
    thread.thread_datastore_path = store.path
    thread.agent = object()

    def stream(_agent, _input, _config, receive, *, on_reset, **_kwargs):
        for part in ("See [Source](ref:", record_id[:7], record_id[7:], ").",
                     ordinary[:25], ordinary[25:65], ordinary[65:]):
            receive((AIMessage(content=part), {}))
        return {"messages": [saved]}

    monkeypatch.setattr(thread_module, "stream_with_rollback", stream)

    class _ObservedChat:
        def observe_message(self, text, publish, reset):
            assert text == "Which source?"
            return thread.observe_message(text, publish, reset)

        def pending_reply(self):
            return None

        def get_messages(self):
            return [{"role": "user", "content": "Which source?"},
                    {"role": "assistant", "content": saved.content}]

        def get_raw_messages(self):
            return [saved]

    journal = RunStreamJournal()
    run = threads._create_run("thread-e2e", "Which source?", work_id="source-work")
    assert journal.reserve("thread-e2e", "source-work")
    assert journal.activate("thread-e2e", "source-work")
    _stub_happy_path(monkeypatch, _ObservedChat())
    monkeypatch.setattr(threads, "RUN_STREAMS", journal)

    threads._execute_run(run.id, "thread-e2e")

    streamed = "".join(item["text"] for item in journal.read("thread-e2e", "source-work")["deltas"])
    assert streamed == saved.content == f"See [Source](<{url}>)." + ordinary
    assert threads._runs().get("thread-e2e", run.id).status == "success"
    assert _get_status("thread-e2e")["stage"] == "ready"


def test_completion_resolves_only_its_named_report(client, tmp_path):
    from assist.thread_datastore import ThreadDataStore, register_source

    tid = "thread-e2e"
    task_id = "sub-" + "a" * 24
    references = tmp_path / tid / "references"
    references.mkdir()
    url = "https://source.example/exact"
    store = ThreadDataStore(web.MANAGER.thread_datastore_path(tid))
    record_id = register_source(store, url)
    report = references / f"{task_id}.md"
    report.write_text(f"[Source](ref:{record_id})")
    unrelated = references / "user-notes.md"
    unrelated.write_text("[User link](https://unrelated.example/keep)")

    threads._bind_task_report(
        tid, threads._TASK_COMPLETION_RIDER + f"Task ID: {task_id}\nAgent: research-agent",
        str(tmp_path / tid))

    assert report.read_text() == f"[Source](<{url}>)"
    assert unrelated.read_text() == "[User link](https://unrelated.example/keep)"


def test_completion_binds_named_report_through_sandbox_transfer(client, tmp_path):
    from assist.thread_datastore import ThreadDataStore, register_source
    from tests.test_research_cleanup_sandbox import LocalSandboxTransport

    tid = "thread-e2e"
    task_id = "sub-" + "c" * 24
    refs = tmp_path / tid / "references"
    refs.mkdir()
    store = ThreadDataStore(web.MANAGER.thread_datastore_path(tid))
    url = "https://source.example/child-exact?a=1&b=2"
    record_id = register_source(store, url)
    report = refs / f"{task_id}.md"
    report.write_text(f"[Source](ref:{record_id})")
    sandbox = LocalSandboxTransport()
    sandbox.work_dir = str(tmp_path / tid)

    threads._bind_task_report(
        tid, f"Task ID: {task_id}\nAgent: research-agent",
        str(tmp_path / tid), sandbox)

    assert report.read_text() == f"[Source](<{url}>)"


def test_completion_worker_binds_report_written_during_parent_turn(
    client, monkeypatch, tmp_path,
):
    from assist.thread_datastore import ThreadDataStore, register_source

    tid = "thread-e2e"
    task_id = "sub-" + "b" * 24
    references = tmp_path / tid / "references"
    references.mkdir()
    url = "https://source.example/child-exact"
    store = ThreadDataStore(web.MANAGER.thread_datastore_path(tid))
    record_id = register_source(store, url)
    report = references / f"{task_id}.md"

    class Chat:
        def message(self, _text):
            assert not report.exists()
            report.write_text(f"[Child](ref:{record_id})")
            return "I used the report"

        def pending_reply(self):
            return None

        def get_messages(self):
            return []

    _stub_happy_path(monkeypatch, Chat())
    run = threads._create_run(
        tid, f"Task ID: {task_id}\nAgent: research-agent", origin="task-completion",
        work_id="completion-work")
    threads._execute_run(run.id, tid)
    assert threads._runs().get(tid, run.id).status == "success"
    assert report.read_text() == f"[Child](<{url}>)"


def test_resumed_completion_binds_report_written_after_pause(client, monkeypatch, tmp_path):
    from assist.thread_datastore import ThreadDataStore, register_source

    tid = "thread-e2e"
    task_id = "sub-" + "d" * 24
    refs = tmp_path / tid / "references"
    refs.mkdir()
    store = ThreadDataStore(web.MANAGER.thread_datastore_path(tid))
    url = "https://source.example/resumed-exact"
    record_id = register_source(store, url)
    report = refs / f"{task_id}.md"

    class Chat:
        def resume(self):
            report.write_text(f"[Child](ref:{record_id})")
            return "Report ready"

        def pending_reply(self):
            return None

        def get_messages(self):
            return []

    _stub_happy_path(monkeypatch, Chat())
    run = threads._create_run(
        tid, None, origin="task-completion", resume=True,
        pending_text=f"Task ID: {task_id}\nAgent: research-agent",
        work_id="resumed-completion-work")
    threads._execute_run(run.id, tid)
    assert threads._runs().get(tid, run.id).status == "success"
    assert report.read_text() == f"[Child](<{url}>)"


def test_process_message_kills_container_even_when_turn_errors(client, monkeypatch):
    """The teardown is in a `finally`, so a crash mid-turn still reaps the
    container — otherwise an erroring turn would leak its sandbox."""
    class _BoomChat:
        def message(self, text):
            raise RuntimeError("boom mid-turn")
    _stub_happy_path(monkeypatch, _BoomChat())
    calls = _spy_cleanup(monkeypatch)

    r = client.post("/thread/thread-e2e/message", data={"text": "hi"},
                    follow_redirects=False)
    assert r.status_code == 303, r.text
    assert _wait_for_terminal_status("thread-e2e").get("stage") == "error"

    assert len(calls) == 1, f"erroring turn must still tear down its container, got {calls}"


def test_browser_cleanup_failure_still_reaps_shell_container(client, monkeypatch):
    class _Chat:
        def message(self, text):
            return "ok"

        def pending_reply(self):
            return None

    _stub_happy_path(monkeypatch, _Chat())
    calls = _spy_cleanup(monkeypatch)
    monkeypatch.setattr(
        threads.BrowserManager, "cleanup",
        classmethod(lambda cls, tid, expected=None: (_ for _ in ()).throw(
            threads.BrowserUnavailable("browser stop unconfirmed"))))

    response = client.post("/thread/thread-e2e/message", data={"text": "hi"},
                           follow_redirects=False)
    assert response.status_code == 303
    assert _wait_for_terminal_status("thread-e2e").get("stage") == "error"
    assert len(calls) == 1


def test_recursion_limit_sets_error_status(client, monkeypatch):
    """The prod symptom pin: when the runaway backstop fires (GraphRecursionError,
    now terminal), the turn must reach a TERMINAL error status with narrow/split
    guidance — NOT stay wedged at 'processing' (the 70-min prod incident) and NOT
    dump a raw langgraph exception repr."""
    from langgraph.errors import GraphRecursionError

    class _RunawayChat:
        def pending_reply(self):
            return None

        def message(self, text):
            raise GraphRecursionError(
                "Recursion limit reached without hitting a stop condition")
    _stub_happy_path(monkeypatch, _RunawayChat())

    r = client.post("/thread/thread-e2e/message", data={"text": "hi"},
                    follow_redirects=False)
    assert r.status_code == 303, r.text
    status = _wait_for_terminal_status("thread-e2e")
    assert status.get("stage") == "error"
    assert "step limit" in (status.get("error") or "").lower(), status.get("error")


def test_process_message_reaps_registered_container_when_creation_then_raises(
        client, monkeypatch, tmp_path):
    """The exact round-1 gap: sandbox creation registers a container and THEN
    raises. The error path captures the registered generation even though no
    backend was returned, and the teardown `finally` proves it stopped before
    dropping the registry entry. (Copilot review, PR #139.)

    Cleanup is real; only its external generation-stop boundary is mocked.
    This CPU test asserts exact stop proof precedes releasing registration."""
    from unittest.mock import MagicMock
    from assist.sandbox_manager import SandboxManager

    work_dir = str(tmp_path / "thread-e2e")  # == MANAGER.thread_default_working_dir
    registered = MagicMock()
    registered.id = "creation-failure-generation"
    SandboxManager._containers[work_dir] = registered
    stopped = []

    def confirm_stopped(generation):
        assert SandboxManager.current_container(work_dir) is registered
        stopped.append(generation)

    monkeypatch.setattr(
        "assist.sandbox_manager.confirm_generation_stopped", confirm_stopped)
    monkeypatch.setattr(threads.BrowserManager, "reconcile_startup",
                        lambda _root: True)

    def _register_then_boom(tid, tz=None, **_kwargs):
        # The container is already in the registry (as get_sandbox_backend
        # leaves it); creation now fails before returning a usable backend.
        raise RuntimeError("sandbox creation failed after registering a container")
    monkeypatch.setattr("manage.web.state._get_sandbox_backend", _register_then_boom)
    monkeypatch.setattr("manage.web.threads._get_sandbox_backend", _register_then_boom)
    monkeypatch.setattr(web.MANAGER, "touch", lambda tid: None)
    monkeypatch.setattr("manage.web.threads._get_domain_manager", lambda tid: None)
    monkeypatch.setattr("manage.web.threads.get_cached_description", lambda tid: "stub")

    try:
        r = client.post("/thread/thread-e2e/message", data={"text": "hi"},
                        follow_redirects=False)
        assert r.status_code == 303, r.text
        assert _wait_for_terminal_status("thread-e2e").get("stage") == "error"

        assert stopped == [registered.id]
        assert work_dir not in SandboxManager._containers
    finally:
        SandboxManager._containers.pop(work_dir, None)


# --- _mark_pending: synchronous feedback so a queued message isn't lost -------
#
# Regression: the thread page has no polling, so feedback is gated on the
# status being a BUSY_STAGE at redirect-render time.  `post_message` left the
# first status write to the background task, which races (and under load
# loses to) the redirect render — the message vanished from the UI with no
# "waiting in queue" feedback.  `_mark_pending` writes it synchronously.


def test_mark_pending_sets_queued_when_another_thread_holds_slot(client, monkeypatch):
    monkeypatch.setattr(
        threads.THREAD_QUEUE, "peek_holder", lambda: "other-thread",
    )
    threads._mark_pending("thread-e2e", "hello there", busy=False)
    st = _get_status("thread-e2e")
    assert st.get("stage") == "queued", st
    assert st.get("pending_message") == "hello there", st


def test_mark_pending_sets_processing_when_slot_free(client, monkeypatch):
    # Free slot -> "processing" (a BUSY but NON-INIT stage): the existing
    # thread's history and input must stay visible on the redirect render.
    from manage.web.state import INIT_STAGES
    monkeypatch.setattr(threads.THREAD_QUEUE, "peek_holder", lambda: None)
    threads._mark_pending("thread-e2e", "hello", busy=False)
    st = _get_status("thread-e2e")
    assert st.get("stage") == "processing", st
    assert st.get("stage") not in INIT_STAGES, st
    assert st.get("pending_message") == "hello", st


def test_mark_pending_noop_when_thread_already_busy(client, monkeypatch):
    # An in-flight turn must not be clobbered by a second submission: the
    # caller's busy sample (True here — the same sample that journals the
    # follow-up) makes this a no-op.
    _set_status("thread-e2e", "processing", pending_message="first turn")
    threads._mark_pending("thread-e2e", "second turn", busy=True)
    st = _get_status("thread-e2e")
    assert st.get("stage") == "processing", st
    assert st.get("pending_message") == "first turn", st


def test_post_message_writes_busy_status_synchronously(client, monkeypatch):
    """The POST handler must persist a BUSY_STAGE + pending_message before it
    returns the redirect — so the redirect-GET renders feedback even when the
    background task hasn't run yet.  Stub `_process_message` to a no-op so we
    observe the endpoint's synchronous write, not a later overwrite."""
    monkeypatch.setattr(
        threads.THREAD_QUEUE, "peek_holder", lambda: "other-thread",
    )
    monkeypatch.setattr("manage.web.threads._execute_run",
                        lambda run_id, tid: None)

    r = client.post(
        "/thread/thread-e2e/message",
        data={"text": "queued message"},
        follow_redirects=False,
    )
    assert r.status_code == 303, r.text
    st = _get_status("thread-e2e")
    assert st.get("stage") == "queued", st
    assert st.get("pending_message") == "queued message", st


def test_pending_message_renders_at_top_as_latest(client, monkeypatch):
    """The just-submitted (pending) message must render at the TOP — as the
    latest message, right under the in-progress "..." placeholder — not
    stranded at the bottom under the prior conversation.  The page is
    newest-at-top and get_messages() is chronological, so the pending bubble
    must be appended (rendered first after the reverse), not inserted at 0."""
    class _FakeChat:
        def pending_reply(self):
            return None

        def get_messages(self):
            return [
                {"role": "user", "content": "OLD question"},
                {"role": "assistant", "content": "OLD answer"},
            ]
    monkeypatch.setattr(
        web.MANAGER, "get",
        lambda tid, sandbox_backend=None, on_queue_state=None, configurable=None, triage=False, continuation=False: _FakeChat(),
    )
    monkeypatch.setattr("manage.web.threads._get_domain_manager", lambda tid: None)

    _set_status("thread-e2e", "queued", pending_message="NEW pending message")
    html = client.get("/thread/thread-e2e").text

    pos_new = html.find("NEW pending message")
    pos_old = html.find("OLD question")
    assert pos_new != -1, "pending message not rendered at all"
    assert pos_old != -1, "prior conversation not rendered"
    # newest-at-top: the just-sent message must appear ABOVE the old one.
    assert pos_new < pos_old, (
        "pending message rendered below the prior conversation — it should be "
        "the latest message at the top"
    )


def test_pending_bubble_not_duplicated_when_already_persisted(client, monkeypatch):
    """Once the agent persists the just-submitted message into the
    conversation, the pending bubble must dedup against it — even when the
    persisted text carries trailing whitespace the stripped `pending` does not
    (review submissions end with a newline).  Otherwise the busy render shows
    the message twice."""
    persisted = "## Change review\n\nLooks solid to me\n"  # trailing newline, as _format_review_message emits
    class _FakeChat:
        def pending_reply(self):
            return None

        def get_messages(self):
            return [{"role": "user", "content": persisted}]
    monkeypatch.setattr(
        web.MANAGER, "get",
        lambda tid, sandbox_backend=None, on_queue_state=None, configurable=None, triage=False, continuation=False: _FakeChat(),
    )
    monkeypatch.setattr("manage.web.threads._get_domain_manager", lambda tid: None)

    # _mark_pending stores the message unstripped; the thread is mid-turn.
    _set_status("thread-e2e", "processing", pending_message=persisted)
    html = client.get("/thread/thread-e2e").text

    assert html.count("Looks solid to me") == 1, (
        f"duplicate pending bubble: the message rendered "
        f"{html.count('Looks solid to me')} times"
    )


def test_rider_flows_to_sandbox_tz_and_private_location_config(client, monkeypatch):
    """Symptom test: a POST carrying sent_at+tz reaches BOTH rider consumers —
    the sandbox TZ (so `date` is the user's local time) and the turn's
    `configurable` (so the middleware can render the time line). Location is
    persisted globally and supplied only as private tool configuration."""
    from assist.context_rider import CONTEXT_RIDER_KEY
    captured = {}
    monkeypatch.setattr("manage.web.threads._get_sandbox_backend",
                        lambda tid, tz=None, **_kwargs: captured.update(tz=tz) or None)

    class _FakeChat:
        def message(self, text):
            return "ok"
        def pending_reply(self):
            return None

        def get_messages(self):
            return [{"role": "user", "content": "hi"}]

    def _get(tid, sandbox_backend=None, on_queue_state=None, configurable=None, triage=False, continuation=False):
        captured["configurable"] = configurable
        return _FakeChat()

    monkeypatch.setattr(web.MANAGER, "get", _get)
    monkeypatch.setattr(web.MANAGER, "touch", lambda tid: None)
    monkeypatch.setattr("manage.web.threads._get_domain_manager", lambda tid: None)
    monkeypatch.setattr("manage.web.threads.get_cached_description", lambda tid: "stub")

    r = client.post(
        "/thread/thread-e2e/message",
        data={"text": "what's today?",
              "sent_at": "2026-06-29T21:05:00.000Z",  # real browser toISOString() format
              "tz": "America/Los_Angeles",
              "lat": "37.7749", "lon": "-122.4194",
              "location_token": threads._LOCATION_FORM_TOKEN},
        follow_redirects=False,
    )
    assert r.status_code == 303, r.text
    _wait_for_terminal_status("thread-e2e", deadline_s=5.0)

    assert captured.get("tz") == "America/Los_Angeles"
    rider = (captured.get("configurable") or {}).get(CONTEXT_RIDER_KEY)
    assert rider is not None and rider.tz == "America/Los_Angeles"
    assert rider.lat == 37.7749 and rider.lon == -122.4194  # coords flow to the rider too
    location = (captured.get("configurable") or {}).get(LOCATION_CONTEXT_KEY)
    assert location is not None and location.lat == 37.7749 and location.lon == -122.4194
    run = threads._runs().list("thread-e2e")[0]
    persisted = threads._location_from_fields(run.location)
    assert persisted == location
    from assist.frequency import FREQUENCY_RUN_ID_KEY
    assert (captured.get("configurable") or {}).get(FREQUENCY_RUN_ID_KEY) == run.work_id


def test_cross_site_style_coordinate_post_cannot_reach_location_admission(client, monkeypatch):
    """A form that cannot read the rendered token cannot poison the global fix."""
    captured = {}
    monkeypatch.setattr(threads, "_pi_message_admits", lambda tid: True)

    def admit(tid, text, rider):
        captured["rider"] = rider
        return None, True

    monkeypatch.setattr(
        threads, "_admit_message_with_location",
        admit,
    )

    response = client.post(
        "/thread/thread-e2e/message",
        data={"text": "forged", "lat": "40.0", "lon": "-70.0"},
        follow_redirects=False,
    )

    assert response.status_code == 303
    assert captured["rider"] is None


def test_child_turn_never_receives_global_location(client, monkeypatch):
    """A context/research child cannot read the visible agent's private location."""
    threads.LOCATION_STORE.record(37.7749, -122.4194)
    captured = {}

    class _FakeChat:
        def message(self, text):
            return "ok"
        def pending_reply(self):
            return None
        def get_messages(self):
            return [{"role": "user", "content": "child"}]

    monkeypatch.setattr("manage.web.threads._get_sandbox_backend", lambda tid, tz=None, **_kwargs: None)
    monkeypatch.setattr(
        web.MANAGER, "get",
        lambda *args, **kwargs: captured.update(configurable=kwargs.get("configurable")) or _FakeChat())
    monkeypatch.setattr(web.MANAGER, "touch", lambda tid: None)
    monkeypatch.setattr("manage.web.threads._get_domain_manager", lambda tid: None)
    monkeypatch.setattr("manage.web.threads.get_cached_description", lambda tid: "stub")

    threads._process_message("thread-e2e", "find local files", assistant_id="context-agent")
    assert LOCATION_CONTEXT_KEY not in (captured.get("configurable") or {})


def test_direct_main_turn_never_receives_global_location(client, monkeypatch):
    """Only an admitted visible Run may carry the browser snapshot to the main agent."""
    threads.LOCATION_STORE.record(37.7749, -122.4194)
    captured = {}

    class _FakeChat:
        def message(self, text):
            return "ok"
        def pending_reply(self):
            return None
        def get_messages(self):
            return [{"role": "user", "content": "continuation"}]

    monkeypatch.setattr("manage.web.threads._get_sandbox_backend", lambda tid, tz=None, **_kwargs: None)
    monkeypatch.setattr(
        web.MANAGER, "get",
        lambda *args, **kwargs: captured.update(configurable=kwargs.get("configurable")) or _FakeChat())
    monkeypatch.setattr(web.MANAGER, "touch", lambda tid: None)
    monkeypatch.setattr("manage.web.threads._get_domain_manager", lambda tid: None)
    monkeypatch.setattr("manage.web.threads.get_cached_description", lambda tid: "stub")

    threads._process_message("thread-e2e", "continue", origin="continuation")
    assert LOCATION_CONTEXT_KEY not in (captured.get("configurable") or {})


def test_new_thread_form_flows_rider(client, monkeypatch):
    """The index new-thread form carries its rider into isolated initialization."""
    from assist.context_rider import ContextRider  # noqa: F401
    captured = {}
    monkeypatch.setattr(threads._INITIALIZATION_SCHEDULER, "submit",
                        lambda run_id, tid, domain, rider=None: captured.update(rider=rider))

    class _FakeChat:
        thread_id = "thread-e2e"
    monkeypatch.setattr(web.MANAGER, "new", lambda: _FakeChat())

    r = client.post(
        "/threads/with-message",
        data={"text": "find a restaurant nearby",
              "sent_at": "2026-06-29T21:05:00.000Z", "tz": "America/Los_Angeles",
              "lat": "37.7749", "lon": "-122.4194",
              "location_token": threads._LOCATION_FORM_TOKEN},
        follow_redirects=False,
    )
    assert r.status_code == 303, r.text
    rider = captured.get("rider")
    assert rider is not None
    assert rider.tz == "America/Los_Angeles" and rider.lat == 37.7749 and rider.lon == -122.4194


def test_process_message_supersedes_pending_reply(client, monkeypatch):
    """A new inbound message while a reply is awaiting approval rejects that draft and runs
    ONE turn with the fold-into-a-single-reply rider (Pierre's preference), checked after the
    queue acquire so a quick second text can't race a still-processing turn."""
    class _Chat:
        def __init__(self):
            self.resumed, self.messaged, self._pending = [], [], True

        def pending_reply(self):
            return {"text": "old draft"} if self._pending else None

        def resume_reply(self, decision):
            self.resumed.append(decision); self._pending = False; return ""

        def message(self, text):
            self.messaged.append(text); return "combined reply"

    chat = _Chat()
    _stub_happy_path(monkeypatch, chat)
    # The pending draft is for the SAME sender → fold into one combined reply.
    _set_status("thread-e2e", "awaiting_approval", pending_sender="+15551234567")
    threads._process_message("thread-e2e", "second message", sender="+15551234567")
    assert chat.resumed and chat.resumed[0]["type"] == "reject"     # pending draft rejected
    assert chat.messaged and "ONE reply" in chat.messaged[0]        # fold rider present
    assert "second message" in chat.messaged[0]                     # + the new message


def test_process_message_supersede_different_sender_does_not_fold(client, monkeypatch):
    """A catch-all subscription funneling different senders must NOT mix conversations: the
    old draft is rejected but the new sender's message runs clean (no fold rider)."""
    class _Chat:
        def __init__(self):
            self.resumed, self.messaged, self._pending = [], [], True

        def pending_reply(self):
            return {"text": "draft for A"} if self._pending else None

        def resume_reply(self, decision):
            self.resumed.append(decision); self._pending = False; return ""

        def message(self, text):
            self.messaged.append(text); return "reply to B"

    chat = _Chat()
    _stub_happy_path(monkeypatch, chat)
    _set_status("thread-e2e", "awaiting_approval", pending_sender="+1AAAAAAAAAA")  # sender A
    threads._process_message("thread-e2e", "hi from B", sender="+1BBBBBBBBBB")      # sender B
    assert chat.resumed and chat.resumed[0]["type"] == "reject"     # A's draft dropped
    assert chat.messaged and "ONE reply" not in chat.messaged[0]    # NO fold (cross-sender)
    assert "hi from B" in chat.messaged[0]


def test_process_message_no_supersede_when_nothing_pending(client, monkeypatch):
    class _Chat:
        def __init__(self):
            self.resumed, self.messaged = [], []

        def pending_reply(self):
            return None

        def resume_reply(self, decision):
            self.resumed.append(decision); return ""

        def message(self, text):
            self.messaged.append(text); return "ok"

    chat = _Chat()
    _stub_happy_path(monkeypatch, chat)
    threads._process_message("thread-e2e", "hello", sender="+15551234567")
    assert chat.resumed == []                                       # nothing to supersede
    assert chat.messaged == ["hello"]                               # plain turn, no rider


def test_process_message_supersede_gives_up_after_cap_without_dropping(client, monkeypatch):
    """If the reject-turn keeps re-proposing past the cap, don't run a fresh turn on the
    still-interrupted graph (which langgraph would drop) — leave the draft pending + status
    awaiting_approval; the new message stays durably archived."""
    class _StubbornChat:
        def __init__(self):
            self.messaged = []
        def pending_reply(self):
            return {"text": "keeps re-proposing"}     # never clears
        def resume_reply(self, decision):
            return ""
        def message(self, text):
            self.messaged.append(text); return "should not run"
    chat = _StubbornChat()
    _stub_happy_path(monkeypatch, chat)
    _set_status("thread-e2e", "awaiting_approval", pending_sender="+15551234567")
    threads._process_message("thread-e2e", "new msg", sender="+15551234567")
    assert chat.messaged == []                          # never ran a turn on the stuck graph
    assert _get_status("thread-e2e").get("stage") == "awaiting_approval"


def test_email_proposal_is_published_before_the_queue_slot_is_released(client, monkeypatch):
    """A waiting follower sees the approval fence and exact original Run identity."""
    class Chat:
        def message(self, _text):
            return "Review this email"

        def pending_reply(self):
            return None

        def pending_email(self):
            return {"to": "person@example.test", "subject": "Subject", "body": "Full body"}

        def get_messages(self):
            return []

    _stub_happy_path(monkeypatch, Chat())
    run = threads._create_run("thread-e2e", "Email this person")
    original_status = threads._set_status
    publications = []
    successor_context = {"run_id": "successor-context", "claimed": []}

    def publish(tid, stage, **fields):
        if stage == "awaiting_approval":
            assert threads.THREAD_QUEUE.peek_holder() == tid
            assert fields["pending_email_run_id"] == run.id
            publications.append(fields)
        original_status(tid, stage, **fields)

    monkeypatch.setattr(threads, "_set_status", publish)
    monkeypatch.setattr(threads, "_dispatch_pending_after", lambda *args: None)

    def after_release(tid):
        assert threads.THREAD_QUEUE.peek_holder() is None
        status = _get_status(tid)
        assert status["pending_email_token"]
        assert threads._runs().get(tid, run.id).status == "awaiting_approval"
        resumed, _ = threads.email_decision_core(tid, "reject", threads.email_approval_preview(status)["token"])
        assert resumed.work_id == run.work_id
        threads._TURN_INTERJECTION[tid] = successor_context

    monkeypatch.setattr(web.MANAGER, "touch", after_release)
    threads._execute_run(run.id, "thread-e2e")
    assert len(publications) == 1
    assert _get_status("thread-e2e")["stage"] == "queued"
    assert threads._TURN_INTERJECTION.pop("thread-e2e") is successor_context


def test_touch_failure_does_not_erase_a_published_email_proposal(client, monkeypatch):
    class Chat:
        def message(self, _text):
            return "Review this email"

        def pending_reply(self):
            return None

        def pending_email(self):
            return {"to": "person@example.test", "subject": "Subject", "body": "Full body"}

        def get_messages(self):
            return []

    _stub_happy_path(monkeypatch, Chat())
    monkeypatch.setattr(web.MANAGER, "touch", lambda tid: (_ for _ in ()).throw(OSError("utime")))
    run = threads._create_run("thread-e2e", "Email this person")
    threads._execute_run(run.id, "thread-e2e")
    status = _get_status("thread-e2e")
    assert status["stage"] == "awaiting_approval"
    assert status["pending_email_body"] == "Full body"
    assert threads._runs().get("thread-e2e", run.id).status == "awaiting_approval"


def test_changed_delivery_identity_requires_fresh_review_without_resuming(client, monkeypatch):
    class Chat:
        resumed = False

        def pending_reply(self):
            return None

        def pending_email(self):
            return {"to": "person@example.test", "subject": "Subject", "body": "Full body"}

        def pending_actions(self):
            return [{"name":"send_email", "args":self.pending_email()}]

        def resume_actions(self, decisions):
            pytest.fail("Changed identity must not resume the interrupted checkpoint")

        def get_messages(self):
            return []

    _stub_happy_path(monkeypatch, Chat())
    monkeypatch.setattr(threads, "email_identity", lambda: ("Old <old@example.test>", "cc@example.test"))
    owner = threads._create_run("thread-e2e", "Email this person")
    threads._runs().claim("thread-e2e", owner.id)
    action = {"name":"send_email", "args":{"to":"person@example.test", "subject":"Subject", "body":"Full body"}}
    record = threads._runs().publish_approval("thread-e2e", owner.id, action=action, requests=[action],
        proposal={"kind":"send_email", "action":action, "from":"Old <old@example.test>", "cc":"cc@example.test"},
        interrupt_id="gmail-interrupt", checkpoint_id="proposal")
    run, _ = threads.email_decision_core("thread-e2e", "approve", record.id, phone_preview=True)
    monkeypatch.setattr(threads, "email_identity", lambda: ("New <new@example.test>", "cc@example.test"))
    threads._execute_run(run.id, "thread-e2e")
    status = _get_status("thread-e2e")
    assert status["stage"] == "awaiting_approval" and status["pending_email_token"]
    assert threads._runs().get("thread-e2e", run.id).status == "awaiting_approval"
    assert threads.email_approval_preview(status)["from"] == "New <new@example.test>"


def test_dispatch_completion_reads_its_own_work_not_a_later_turn(client, monkeypatch, tmp_path):
    """A completion wake answers with its dispatched work's captured result.

    A and B are two dispatched jobs on one target thread, captured through
    the real ``_process_message`` boundary (fake agent, real RunService and
    queue — nothing prefilled); C is an ordinary user turn that runs
    afterwards and advances the checkpoint.  Each trusted completion must
    read A/B, never C; the ordinary latest-response read still sees C.  A
    settled work with no captured result (historical) reports unavailable
    honestly; an unsettled one reports no response yet.
    """
    from langchain_core.messages import AIMessage, HumanMessage

    from assist.browser.authority import mark_new_thread
    from assist.dispatch import DISPATCH_CONTEXT

    class _Chat:
        def __init__(self, answers):
            self.answers = list(answers)
            self.raw = []

        def message(self, text):
            answer = self.answers.pop(0)
            self.raw.append(HumanMessage(content=text))
            self.raw.append(AIMessage(content=answer))
            return answer

        def pending_reply(self):
            return None

        def get_messages(self):
            return [{"role": m.type, "content": m.content} for m in self.raw]

        def get_raw_messages(self):
            return list(self.raw)

    (tmp_path / "thread-dispatcher").mkdir()
    mark_new_thread(str(tmp_path), "thread-dispatcher")
    chat = _Chat(["answer A", "answer B", "answer C"])
    _stub_happy_path(monkeypatch, chat)

    runs = threads._runs()
    historical = threads._create_run("thread-e2e", "old job", work_id="work-OLD")
    runs.transition("thread-e2e", historical.id, "success")
    job_a = threads._create_run("thread-e2e", "job A", work_id="work-A")
    threads._execute_run(job_a.id, "thread-e2e")
    job_b = threads._create_run("thread-e2e", "job B", work_id="work-B")
    threads._execute_run(job_b.id, "thread-e2e")
    turn_c = threads._create_run("thread-e2e", "C", work_id="work-C")
    threads._execute_run(turn_c.id, "thread-e2e")

    # The real capture path stored each executed turn's own answer.
    assert runs.get("thread-e2e", job_a.id).result == "answer A"
    assert runs.get("thread-e2e", job_b.id).result == "answer B"
    assert runs.get("thread-e2e", turn_c.id).result == "answer C"

    def read_via_completion(work_id):
        wake = threads._create_run(
            "thread-dispatcher", "completion wake",
            origin="dispatch-completion",
            work_id=f"dispatch-completion:{work_id}",
            assistant_id="dispatch-agent")
        with threads._dispatch_turn_context(wake):
            return DISPATCH_CONTEXT.get().on_read("thread-e2e")

    # Each completion reads its OWN dispatched work, never the later C.
    assert read_via_completion("work-A") == "answer A"
    assert read_via_completion("work-B") == "answer B"

    # A settled work with no captured result is unavailable, not C.
    historical_answer = read_via_completion("work-OLD")
    assert historical_answer is not None
    assert "answer C" not in historical_answer

    # An unsettled work reports no response yet.
    threads._create_run("thread-e2e", "job D", work_id="work-D")
    assert read_via_completion("work-D") is None

    # An ordinary dispatch-agent turn keeps the latest-response read.
    ad_hoc = threads._create_run(
        "thread-dispatcher", "check", assistant_id="dispatch-agent")
    with threads._dispatch_turn_context(ad_hoc):
        assert DISPATCH_CONTEXT.get().on_read("thread-e2e") == "answer C"


def test_completion_reader_follows_a_repaired_same_work_successor(client, monkeypatch, tmp_path):
    """An approval-repair successor supersedes a stale terminal answer.

    The supported same-work repair path (``RunService.repair_approval``,
    the path ``repair_approval_core`` rechecks through) appends a pending
    successor after an error predecessor whose approval went checkpoint-
    blocked.  While that successor is pending, the completion must report
    no response yet — not the failed predecessor's stale terminal state —
    and after the successor settles with its captured answer, the
    completion reads that.
    """
    from assist.dispatch import DISPATCH_CONTEXT
    from assist.browser.authority import mark_new_thread

    class _IdleChat:
        thread_id = "thread-e2e"

    (tmp_path / "thread-dispatcher").mkdir()
    mark_new_thread(str(tmp_path), "thread-dispatcher")
    _stub_happy_path(monkeypatch, _IdleChat())

    runs = threads._runs()
    tid = "thread-e2e"
    action = {"name": "send_email", "args": {"to": "x@example.test",
                                             "subject": "S", "body": "B"}}
    failed = threads._create_run(tid, "blocked job", work_id="work-R")
    runs.claim(tid, failed.id)
    record = runs.publish_approval(tid, failed.id, action=action,
                                   requests=[action],
                                   proposal={"kind": "send_email", "action": action},
                                   interrupt_id="gate", checkpoint_id="proposal")
    decision = {"type": "approve", "approval_interrupt_id": "gate",
                "email_review_identity": ("New <new@example.test>",
                                          "cc@example.test")}
    runs.accept_approval(tid, record.id, decision, [{"type": decision["type"]}])
    runs.reconcile_approval(tid, record.id, checkpoint_id=None,
                            blocked_reason="checkpoint fault")
    # reconcile_approval with blocked_reason cancelled the execution run;
    # repair_approval accepts a cancelled predecessor.
    successor = runs.repair_approval(tid, record.id, checkpoint_id="cp-new")
    assert successor.status == "pending" and successor.work_id == "work-R"

    wake = threads._create_run(
        "thread-dispatcher", "completion wake", origin="dispatch-completion",
        work_id="dispatch-completion:work-R", assistant_id="dispatch-agent")

    def read():
        with threads._dispatch_turn_context(wake):
            return DISPATCH_CONTEXT.get().on_read(tid)

    # Unsettled successor: no response yet, never the stale error's state.
    assert read() is None

    runs.transition(tid, successor.id, "success", result="repaired answer")
    assert read() == "repaired answer"
