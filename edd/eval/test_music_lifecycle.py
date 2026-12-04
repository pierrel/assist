"""Natural Music outcomes with real private ASGI task tools and Runs available.

The supervisor uses production main-guidance skills and skill routes.
Child research is synthetic. This does not guarantee a fairness interruption;
the deterministic test_music_completion_lifetime fixture covers that cause.
Natural acceptance does not require delegation; child coverage is recorded separately.
"""
import json
import re
from datetime import date
from types import SimpleNamespace

from langchain_core.messages import AIMessage, ToolMessage

from assist.agent import AgentHarness, create_agent
from assist.async_subagents import (
    AsyncTaskContext, async_task_context, async_task_tools,
    configure_async_subagent_app,
)
from assist.browser import manager as browser
from assist.model_manager import select_assistant_model
from assist.spec import AgentSpec
from assist.thread_queue import ThreadAffinityQueue
from assist.thread_manager import web_main_skill_sources
from manage.web import threads
import manage.web as web


PROMPT = (
    "Do the weekly music check using favorite-musicians.org and tracked-venues.org. "
    "Find new upcoming shows and releases, avoid anything already tracked, update "
    "the tracking files, and summarize San Francisco shows separately from nearby shows."
)
FINDINGS = (
    "Official synthetic source findings: Aster Choir plays Lantern Hall in San "
    "Francisco on 2027-01-18 (https://aster.example/shows). Its new EP Glass "
    "Harbor was released 2026-12-01 (https://aster.example/music). Beacon Trio "
    "plays Cedar Room in Oakland on 2027-01-20 (https://beacon.example/tour). "
    "Neither show nor the EP is already tracked."
)


def _music_page(_url, **_kwargs):
    links = '<nav>' + ''.join(
        f'<a href="https://{host}.example/{path}">{host} {path}</a>'
        for host, paths in (("aster", ("shows", "music")), ("beacon", ("tour",)))
        for path in paths) + '</nav>'
    return SimpleNamespace(
        text='<html><main>' + FINDINGS + links + '</main></html>',
        headers={"Content-Type": "text/html"}, status_code=200,
        raise_for_status=lambda: None, close=lambda: None)


def _assert_music_outcome(final, shows, releases):
    def has_date(text, value):
        day = date.fromisoformat(value)
        forms = (value, day.strftime("%b %-d, %Y"), day.strftime("%B %-d, %Y"))
        return any(form in text for form in forms)

    records = re.split(r"(?m)^(?=[^\n]*(?:Aster Choir|Beacon Trio))", shows)
    for artist, venue, city, day in (
        ("Aster Choir", "Lantern Hall", "San Francisco", "2027-01-18"),
        ("Beacon Trio", "Cedar Room", "Oakland", "2027-01-20"),
    ):
        matching = [record for record in records if artist in record]
        assert len(matching) == 1 and shows.count(artist) == 1
        assert venue in matching[0] and city in matching[0] and has_date(matching[0], day)
    assert releases.count("Glass Harbor") == 1
    assert "Aster Choir" in releases and "EP" in releases and has_date(releases, "2026-12-01")
    parts = re.split(r"(?im)^[#*\t ]*(San Francisco[^\n]*|SF shows[^\n]*|Nearby[^\n]*|Bay Area[^\n]*)\n", final)
    groups = {}
    for index in range(1, len(parts), 2):
        body = re.split(r"(?m)^(?:\*\*[^\n]+\*\*\s*$|#{1,6}\s+)", parts[index + 1], maxsplit=1)[0]
        groups["sf" if parts[index].lower().startswith(("san francisco", "sf")) else "nearby"] = body
    sf, nearby = groups.get("sf", ""), groups.get("nearby", "")
    assert "Aster Choir" in sf and "Lantern Hall" in sf and "Cedar Room" not in sf
    assert "Beacon Trio" in nearby and "Cedar Room" in nearby and "Oakland" in nearby
    assert "Lantern Hall" not in nearby
    assert has_date(sf, "2027-01-18") and has_date(nearby, "2027-01-20")
    assert "Glass Harbor" in final and has_date(final, "2026-12-01")
    assert not any(word in final.lower() for word in ("restart", "outage", "service failure"))


def test_natural_weekly_music_outcome(monkeypatch, tmp_path):
    """Complete the Music task and record any child coverage separately."""
    (tmp_path / "threads").mkdir()
    monkeypatch.setattr(threads.MANAGER, "root_dir", str(tmp_path / "threads"))
    monkeypatch.setattr(threads, "THREAD_QUEUE", ThreadAffinityQueue())
    monkeypatch.setattr(threads, "EGRESS_STORE", None)
    monkeypatch.setattr(threads, "configured_directory", lambda: None)
    monkeypatch.setattr(browser, "configured_directory", lambda: None)
    monkeypatch.setattr(browser.BrowserManager, "_sessions", {})
    monkeypatch.setattr(browser.BrowserManager, "ready_for_browser", lambda *_a: False)
    monkeypatch.setattr(threads, "_get_sandbox_backend", lambda *_a, **_k: SimpleNamespace(container=SimpleNamespace(id="synthetic-music-container")))
    monkeypatch.setattr(browser.SandboxManager, "cleanup", lambda *_a, **_k: None)
    monkeypatch.setattr(threads, "get_cached_description", lambda *_a: "Music check")
    def no_live_http(*_a, **_k):
        raise AssertionError("Music eval must use synthetic research, not live HTTP")
    monkeypatch.setattr("assist.tools.requests.get", no_live_http)
    monkeypatch.setattr("assist.tools.requests.post", no_live_http)
    monkeypatch.setattr("assist.tools.url_fetch.get", _music_page)
    submitted = []
    monkeypatch.setattr(threads._RESUME_SCHEDULER, "submit",
                        lambda rid, tid, **_k: submitted.append((rid, tid)))
    monkeypatch.setattr(threads, "_dispatch_pending_after", lambda *_a: None)
    def child_chat(_tid, **kwargs):
        result = ("\n".join(path.read_text() for path in workspace.iterdir() if path.is_file())
                  if kwargs["assistant_id"] == "context-agent" else FINDINGS)
        return SimpleNamespace(agent=None, message=lambda _text: result, pending_reply=lambda: None)
    monkeypatch.setattr(threads.MANAGER, "get", child_chat)
    threads.MANAGER.reserve("music")
    parent = threads._create_run("music", PROMPT)
    threads._runs().claim("music", parent.id)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    for name, content in {
        "favorite-musicians.org": "* Aster Choir\nhttps://aster.example\n* Beacon Trio\nhttps://beacon.example\n",
        "tracked-venues.org": "* Lantern Hall, San Francisco\n* Cedar Room, Oakland\n",
        "tracked-shows.org": "* Tracked shows\n",
        "tracked-releases.org": "* Tracked releases\n",
    }.items():
        (workspace / name).write_text(content)
    configure_async_subagent_app(web._agent_app)
    agent = AgentHarness(create_agent(select_assistant_model(0.1), str(workspace),
        spec=AgentSpec(async_subagent_tools=async_task_tools, web_main=True,
                       main_guidance_skills=True, skill_sources=web_main_skill_sources())))
    context = AsyncTaskContext("music", parent.id, parent.work_id)
    with async_task_context(context):
        replies = [agent.message(PROMPT)]
        threads._runs().transition("music", parent.id, "success", result=replies[-1])
        executed = set()
        for _ in range(3):
            children = [run for path in (tmp_path / "threads").iterdir() if path.is_dir()
                        for run in threads._runs().list(path.name)
                        if run.mode == "child" and run.id not in executed]
            assert len(executed) + len(children) <= 6, "unbounded research relaunch"
            if not children:
                break
            for child in children:
                executed.add(child.id)
                threads._execute_child_run(child)
                saved = threads._runs().get(child.thread_id, child.id)
                assert saved.status == "success", saved.error
            wakes = [run for run in threads._runs().list("music")
                     if run.origin == "task-completion" and run.status == "pending"]
            for wake in wakes:
                threads._runs().claim("music", wake.id)
                with async_task_context(AsyncTaskContext("music", wake.id, wake.work_id)):
                    replies.append(agent.message(wake.text))
                threads._runs().transition("music", wake.id, "success", result=replies[-1])
    messages = agent.all_messages()
    calls = [call for msg in messages if isinstance(msg, AIMessage)
             for call in msg.tool_calls]
    final = str(replies[-1])
    print(json.dumps({"prompt": PROMPT, "children": len(executed),
                      "child_lifecycle_exercised": bool(executed),
                      "tool_calls": [call["name"] for call in calls],
                      "fairness_triggered": False, "final": final}))
    assert any(isinstance(msg, ToolMessage)
               and msg.name in {"read_url", "get_async_task_result"}
               and "Glass Harbor" in str(msg.content)
               for msg in messages), "website findings were not retrieved through a tool"
    _assert_music_outcome(final, (workspace / "tracked-shows.org").read_text(),
                          (workspace / "tracked-releases.org").read_text())
