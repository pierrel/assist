"""Queued web turns with a compiled Deep graph and delayed Docker startup."""
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest
from docker.errors import DockerException
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from assist.browser import authority, manager
from assist.sandbox_manager import SandboxManager
from assist.sandbox_startup import PromptFiles, StartingSandbox
from manage.web import threads
from manage.web.run_stream import RunStreamJournal


@pytest.mark.parametrize("case", [
    "execute", "no-tool", "unused-failure", "failure", "cancel", "browser",
    "skill-failure", "attribution", "journal", "fallback-journal", "lease", "stop-retry",
    "fallback-stop-retry",
    pytest.param("isolated", marks=pytest.mark.skipif(
        not os.getenv("ASSIST_STARTUP_TEST_IMAGE"), reason="requires an isolated Docker image")),
])
def test_model_overlaps_sandbox_startup(tmp_path, monkeypatch, request, case):
    no_tool = case in {"no-tool", "unused-failure"}
    fallback = case.startswith("fallback-")
    retry_stop = case.endswith("stop-retry")
    tid = "overlap"
    domain = tmp_path / tid / "domain"
    monkeypatch.setattr(threads.MANAGER, "root_dir", str(tmp_path))
    if no_tool:
        monkeypatch.setattr(threads, "DOMAINS", [])
        _, run_id, _ = threads.create_thread_with_message_core(
            "Where am I?", None, thread_id=tid)
    else:
        skill = domain / ".claude" / "skills" / "format-note"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            "---\nname: format-note\ndescription: Format a sample note.\n---\nBody")
        (domain / "AGENTS.md").write_text("Workspace note")
        agent = tmp_path / tid / "agent"
        agent.mkdir()
        (agent / "memory.md").write_text("Private thread note")
        authority.mark_new_thread(str(tmp_path), tid)
    monkeypatch.setattr(threads.MANAGER, "checkpointer", InMemorySaver())
    monkeypatch.setattr(threads, "get_cached_description", lambda *_: "test")
    monkeypatch.setattr(manager.BrowserManager, "_reconciled_roots", {str(tmp_path)})
    monkeypatch.setattr(manager, "_sandbox_generations", lambda *_: set())
    monkeypatch.setattr(manager, "configured_directory",
                        lambda: str(tmp_path) if case == "browser" else None)
    monkeypatch.setattr(manager, "browser_records", lambda *_: {})
    monkeypatch.setattr("assist.sandbox_expiry.arm", lambda *_args, **kw: None)
    monkeypatch.setattr("assist.sandbox_expiry.cancel", lambda *_: None)
    starting, release, asked, waiting = Event(), Event(), Event(), Event()
    starts, calls, prompts, stopped = [], [], [], []

    def delay():
        starting.set()
        assert release.wait(15)

    def setup_proxy(client):
        if case == "execute":
            delay()

    def attribute(*args, **kwargs):
        if case == "attribution":
            raise RuntimeError("attribution failed")

    if fallback:
        (agent / "alias").hardlink_to(agent / "memory.md")
    if case in {"journal", "lease"} or fallback or retry_stop:
        def fail_journal(*_):
            if case == "lease":
                delay()
            raise OSError("private diagnostics")

        method = "begin" if case == "lease" else "add_generation"
        monkeypatch.setattr(authority.Authority, method, fail_journal)
    monkeypatch.setattr(SandboxManager, "_ensure_egress_proxy_running", setup_proxy)
    monkeypatch.setattr(SandboxManager, "_record_egress_client", attribute)

    def execute(command, **kwargs):
        calls.append(command)
        return 0, b"/workspace"

    def start(image, **kwargs):
        if case != "execute":
            delay()
        if case in {"failure", "unused-failure", "skill-failure"}:
            raise DockerException("private diagnostics")
        if case == "isolated":
            import docker
            client = docker.from_env(timeout=5)
            kwargs.update(network="none", mem_limit="512m", pids_limit=64)
            container = client.containers.run(os.environ["ASSIST_STARTUP_TEST_IMAGE"], **kwargs)

            def remove():
                try:
                    container.remove(force=True)
                except docker.errors.NotFound:
                    pass

            request.addfinalizer(remove)
        else:
            container = SimpleNamespace(id="a" * 64, exec_run=execute)
        starts.append(container)
        return container

    if case != "isolated":
        def stop(generation):
            stopped.append(generation)
            if retry_stop and len(stopped) == 1:
                raise RuntimeError("first stop unconfirmed")

        monkeypatch.setattr("assist.sandbox_manager.confirm_generation_stopped", stop)
    client = SimpleNamespace(containers=SimpleNamespace(run=start))
    monkeypatch.setattr(SandboxManager, "_get_docker_client", lambda: client)

    # Observe the actual tool reaching its blocking call without replacing it.
    original = StartingSandbox.wait

    def wait_for_backend(self):
        waiting.set()
        return original(self)

    monkeypatch.setattr(StartingSandbox, "wait", wait_for_backend)

    class Model(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, **kwargs):
            prompts.append(messages)
            asked.set()
            return super()._generate(messages, **kwargs)

    responses = [AIMessage(content="Done")]
    if case == "browser":
        responses[:0] = [
            AIMessage(content="", tool_calls=[{
                "name": "load_skill", "args": {"name": "browse-website"}, "id": "load"}]),
            AIMessage(content="", tool_calls=[{
                "name": "browser_observe", "args": {"page_id": "test"}, "id": "observe"}])]
    elif case == "skill-failure":
        responses.insert(0, AIMessage(content="", tool_calls=[{
            "name": "load_skill", "args": {"name": "format-note"}, "id": "load"}]))
    elif not no_tool:
        responses.insert(0, AIMessage(content="", tool_calls=[{
            "name": "execute", "args": {"command": "pwd"}, "id": "where"}]))
    monkeypatch.setattr(threads.MANAGER, "_model", Model(responses=responses))
    if no_tool:
        run = threads._runs().get(tid, run_id)
        journal = RunStreamJournal()
        assert journal.reserve(tid, run.work_id) and journal.activate(tid, run.work_id)
        monkeypatch.setattr(threads, "RUN_STREAMS", journal)
        publish = journal.publish_delta

        def record(*args):
            delta = publish(*args)
            waiting.set()
            return delta

        monkeypatch.setattr(journal, "publish_delta", record)
    else:
        run = threads._create_run(tid, "Where am I?", user_origin=True)
    with ThreadPoolExecutor(1) as worker:
        if no_tool:
            turn = worker.submit(threads._initialize_thread, tid, run.id, None)
        else:
            turn = worker.submit(threads._execute_run, run.id, tid)
        try:
            assert starting.wait(5)
            if case != "lease" and not fallback:
                assert asked.wait(3), "first model call blocked by Docker"
                prompt = str(prompts[0][0].content)
                if not no_tool:
                    assert all(text in prompt for text in (
                        "Workspace note", "Private thread note", "Format a sample note."))
                assert waiting.wait(3)
                if no_tool:
                    assert journal.read(tid, run.work_id)["deltas"][0]["text"] == "Done"
                if case == "cancel":
                    threads._runs().cancel(tid, run.id)
            assert not calls and not turn.done()
            assert manager.BrowserManager.current_session(tid) is None
        finally:
            release.set()
            turn.result(timeout=15)
    result = threads._runs().get(tid, run.id)
    if case in {"lease", "failure", "unused-failure", "skill-failure"}:
        assert result.status == "error" and "sandbox is unavailable" in result.error
        assert "private diagnostics" not in result.error and not starts
        assert len(prompts) == (0 if case == "lease" else 1)
        return
    assert len(starts) == 1
    assert manager.BrowserManager.current_session(tid) is None
    assert SandboxManager.current_container(str(domain)) is None
    if case == "isolated":
        import docker
        with pytest.raises(docker.errors.NotFound):
            starts[0].reload()
    else:
        assert stopped == [starts[0].id] * (2 if retry_stop else 1)
    if case == "cancel":
        assert result.status == "cancelled" and not calls
    elif case in {"attribution", "journal"} or fallback or retry_stop:
        assert result.status == "error" and not calls
        assert "sandbox is unavailable" in result.error and "private diagnostics" not in result.error
        if fallback:
            assert not prompts
    else:
        assert result.status == "success", result.error
        if case == "browser":
            assert "open a page first" in prompts[2][-1].content
        elif not no_tool:
            assert "/workspace" in prompts[1][-1].content


@pytest.mark.parametrize("link", ["symlink", "hardlink", "directory", "fifo"])
def test_prompt_snapshot_refuses_untrusted_files(tmp_path, link):
    domain, agent = tmp_path / "domain", tmp_path / "agent"
    domain.mkdir()
    agent.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("private")
    memory = agent / "memory.md"
    if link == "directory":
        (domain / ".claude").symlink_to(tmp_path)
    elif link == "hardlink":
        memory.hardlink_to(outside)
    elif link == "fifo":
        os.mkfifo(memory)
    else:
        memory.symlink_to(outside)
    with pytest.raises((OSError, ValueError)):
        PromptFiles(domain, agent)
