"""Browser tools follow the existing shared execution."""
import json
from types import SimpleNamespace
from unittest.mock import patch

from assist.browser.manager import browser_tools
from assist.thread_manager import ThreadManager
from assist.thread_datastore import ThreadDataStore, source_url


def test_browser_observation_registers_exact_current_url(tmp_path):
    (tmp_path / "thread").mkdir()
    exact = "https://example.com/" + "a" * 600
    session = SimpleNamespace(thread_id="thread", threads_root=str(tmp_path),
                              command=lambda *_args, **_kwargs: {"result": {
                                  "url": exact[:512], "_source_url": exact,
                                  "snapshot": "Observed page"}})
    open_tool = browser_tools(session)[0]
    observed = json.loads(open_tool(exact))
    record_id = observed["result"]["source_id"][4:]
    assert "_source_url" not in observed["result"]
    assert source_url(ThreadDataStore(str(tmp_path / "thread" / "thread-data.sqlite")), record_id) == exact



def test_delegate_browser_source_resolves_in_executing_store(tmp_path):
    (tmp_path / 'parent').mkdir()
    (tmp_path / 'child').mkdir()
    url = 'https://synthetic.example/shows'
    session = SimpleNamespace(thread_id='parent', threads_root=str(tmp_path),
        command=lambda *_a, **_k: {'result': {'url': url, '_source_url': url}})
    def observe(_state):
        return json.loads(browser_tools(session)[0](url))
    from langgraph.graph import StateGraph, START, END
    from assist.thread_datastore import resolve_references
    graph = StateGraph(dict)
    graph.add_node('observe', observe)
    graph.add_edge(START, 'observe')
    graph.add_edge('observe', END)
    result = graph.compile().invoke({}, {'configurable': {
        'thread_datastore_path': str(tmp_path / 'child' / 'thread-data.sqlite')}})
    source = result['result']['source_id']
    rendered = resolve_references('[Show](' + source + ')',
        ThreadDataStore(str(tmp_path / 'child' / 'thread-data.sqlite')))
    assert url in rendered, rendered


def test_failed_browser_navigation_does_not_register_attempted_url(tmp_path):
    (tmp_path / "thread").mkdir()
    session = SimpleNamespace(thread_id="thread", threads_root=str(tmp_path),
                              command=lambda *_args, **_kwargs: {"result": {
                                  "url": "https://unreached.example/",
                                  "observation_errors": ["navigation_failed"]}})
    observed = json.loads(browser_tools(session)[0]("https://unreached.example/"))
    assert "source_id" not in observed["result"]


def test_browser_tools_and_skill_route_are_shared_with_delegates(tmp_path):
    manager = ThreadManager(str(tmp_path))
    manager._model = object()
    (tmp_path / "thread" / "domain").mkdir(parents=True)

    def browser_open(url: str):
        return url

    with patch("assist.thread_manager.Thread",
               side_effect=lambda *_args, **kwargs: kwargs["spec"]):
        main = manager.get("thread", browser_tools=(browser_open,))
        triage = manager.get("thread", triage=True,
                            browser_tools=(browser_open,))
        delegate = manager.get("thread", assistant_id="delegate-agent",
                              browser_tools=(browser_open,))

    assert browser_open in main.tools
    assert "/browser-skill/" in main.skill_sources
    assert browser_open not in triage.tools
    assert "/browser-skill/" not in triage.skill_sources
    assert browser_open in delegate.tools
    assert "/browser-skill/" in delegate.skill_sources


def test_managed_execution_binds_authority_and_persistent_agent_mount(tmp_path, monkeypatch):
    from manage.web import state
    from assist.sandbox_manager import SandboxManager

    monkeypatch.setattr(state.MANAGER, "root_dir", str(tmp_path))
    monkeypatch.setattr(state, "_get_domain_manager", lambda _tid: None)
    calls = []
    monkeypatch.setattr(SandboxManager, "get_sandbox_backend",
                        lambda work_dir, **kwargs: calls.append((work_dir, kwargs)))
    state._get_sandbox_backend("thread")
    assert len(calls) == 1
    for work_dir, kwargs in calls:
        assert work_dir == str(tmp_path / "thread" / "domain")
        assert kwargs["thread_scope"] == (str(tmp_path), "thread")
        assert kwargs["agent_dir"] == str(tmp_path / "thread" / "agent")


def test_web_browser_exposes_an_explicit_live_control_handoff(tmp_path):
    session = SimpleNamespace(threads_root=str(tmp_path), thread_id='thread',
                              work_dir=str(tmp_path / 'thread' / 'domain'))
    assert 'browser_handoff' in {tool.__name__ for tool in browser_tools(session)}
