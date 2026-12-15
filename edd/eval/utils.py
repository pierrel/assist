import ast
import functools
import os
import re
import shutil
import subprocess
from contextlib import contextmanager
from unittest.mock import patch
from unittest import TestCase
from langchain_core.messages import ToolMessage, AIMessage
from langchain_core.runnables import RunnableLambda
# One source of truth for "the same URL" — the prod guard defines it, the eval
# imports it, so the spy's provenance accounting can't drift from the guard's.
from assist.middleware.url_provenance import normalize_url
from assist.domain_manager import clone_repo


def prompt_rewrite_web_main_spec(*, tools=(), interrupt_on=None):
    """Return the ordinary web-main shape for prompt-rewrite comparisons.

    The historical candidate switch compares the legacy prompt layout with the
    current web-main composition. The guidance-skills switch compares two
    production-shaped web-main profiles: the same lifecycle tools, web-only
    sources, and runtime mechanics, with the candidate alone receiving the
    compact core plus its grounding/research skill source. Neither switch can
    silently exercise the legacy in-process-subagent agent instead.
    """
    from assist.spec import AgentSpec
    from assist.thread_manager import _web_skill_sources
    # The production tools require an ASGI RunService.  The prompt-rewrite
    # journey supplies the same names, schemas, and visible lifecycle contract
    # through its deterministic local task fixture instead.
    from .test_async_subagents import _TOOLS

    guidance_skills = os.environ.get("ASSIST_PROMPT_REWRITE_GUIDANCE_SKILLS")
    return AgentSpec(
        async_subagent_tools=_TOOLS,
        web_main=(guidance_skills is not None
                  or os.environ.get("ASSIST_PROMPT_REWRITE_CANDIDATE") == "1"),
        main_guidance_skills=guidance_skills == "1",
        skill_sources=_web_skill_sources(),
        tools=tools,
        interrupt_on=interrupt_on,
    )


def complete_web_main_tasks(agent, *, limit=8):
    """Deliver deterministic completion wakes for task-fixture work.

    This makes a selected journey exercise the ordinary two-turn web lifecycle
    rather than treating a launch response as a completed user outcome.
    """
    from .test_async_subagents import _TASK_STATUSES, _completion_wake

    reply = ""
    for _ in range(limit):
        task_id = next((task_id for task_id, status in _TASK_STATUSES.items()
                        if status in {"pending", "running"}), None)
        if task_id is None:
            return reply
        reply = agent.message(_completion_wake(task_id, "success"))
    raise AssertionError(f"web-main task fixture exceeded {limit} completion wakes")


def _git(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd, check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def build_thread_repo(tmp: str, branch: str) -> str:
    """Set up a bare origin + a workspace clone checked out on ``branch`` (a base
    README committed to main), the common scaffolding for the sandbox+git evals.
    Returns the workspace path; the caller commits its own fixture files onto the
    branch, then gets a sandbox for it.  Shared by test_edit_files / test_git_* so
    the origin/seed/clone/branch boilerplate lives in one place."""
    origin = os.path.join(tmp, "origin.git")
    _git("init", "--bare", "-b", "main", origin)
    seed = os.path.join(tmp, "seed")
    _git("clone", origin, seed)
    _git("config", "user.email", "a@b", cwd=seed)
    _git("config", "user.name", "A", cwd=seed)
    with open(os.path.join(seed, "README.md"), "w") as f:
        f.write("base\n")
    _git("add", ".", cwd=seed)
    _git("commit", "-m", "base", cwd=seed)
    _git("push", "origin", "main", cwd=seed)
    workspace = os.path.join(tmp, "work")
    clone_repo(origin, workspace)
    _git("config", "user.email", "a@b", cwd=workspace)
    _git("config", "user.name", "A", cwd=workspace)
    _git("checkout", "-b", branch, cwd=workspace)
    return workspace


@contextmanager
def stub_research_subagent(findings="(stubbed research findings)", *,
                           report_dir: str | None = None,
                           task_result_suffix: str = ""):
    """Patch ``create_research_agent`` so the research subagent returns ``findings``
    immediately — no real search, so the eval is rate-limit-free (no SearXNG burst)
    and deterministic (canned findings vs stochastic search).

    The caller still ISSUES the ``task`` dispatch (the ``research-agent``
    ``CompiledSubAgent`` stays registered — only the runnable behind it is stubbed),
    so evals that count research *dispatches* still work; only the subagent's
    expensive internals are skipped.  Pass a large ``findings`` string to drive
    context deterministically. When ``report_dir`` is supplied, the stub also
    writes the bare Markdown filename requested in the specialist brief there
    and returns its `/references/` path, matching the synchronous research
    specialist's report contract. ``task_result_suffix`` appends synthetic text
    to the returned task message without changing the saved report, allowing
    separate coverage of those untrusted inputs. See ``AGENTS.md`` testing guideline #5 and
    ``docs/2026-07-06-research-eval-mocking.org``.  ALWAYS use this in an eval that
    triggers research but is not itself testing research/search behavior.

    USAGE CONSTRAINT — construct the agent/Thread INSIDE this context.  ``create_agent``
    (and ``Thread.__init__``, which calls it eagerly) build the research subagent at
    construction time, so the patch must be active THEN.  Building the agent/Thread in
    ``setUp`` or before the ``with`` block silently binds the REAL subagent and the mock
    has no effect (the eval then hits SearXNG anyway).  Do:
    ``with stub_research_subagent(...): agent = AgentHarness(create_agent(...)); agent.message(...)``
    (``create_agent`` returns a compiled graph; ``AgentHarness`` gives it ``.message()``).
    """
    def _stub(*args, **kwargs):
        def _result(state, *, prune_new_files=True):
            messages = list((state or {}).get("messages", []))
            if report_dir is None:
                content = findings
            else:
                brief = "\n".join(
                    str(getattr(message, "content", "")) for message in messages)
                match = re.search(
                    r"(?is)\bsave\b.*?\b([\w][\w.-]*\.md)"
                    r"(?![\w/]|\.(?=[\w/]))",
                    brief,
                )
                if match is None:
                    raise AssertionError(
                        "research brief must name a bare Markdown report filename")
                filename = match.group(1)
                report_path = os.path.join(report_dir, filename)
                os.makedirs(report_dir, exist_ok=True)
                with open(report_path, "w", encoding="utf-8") as report:
                    report.write(findings)
                content = f"Saved research report to /references/{filename}."
            return {"messages": messages + [AIMessage(content=content + task_result_suffix)]}
        return RunnableLambda(_result)
    with patch("assist.agent.create_research_agent", _stub):
        yield


@contextmanager
def real_search_env():
    """⚠ LIVE SEARCH — only for an eval whose whole POINT is real web search.

    Almost every eval must MOCK search via ``stub_research_subagent()``. conftest strips
    ``TAVILY_API_KEY`` from the default eval env precisely so an un-mocked search fails loud
    instead of silently hitting the network — so DO NOT set the key unless it is absolutely
    necessary. This restores it (from ``.dev.env``) for the rare eval — today ONLY
    ``test_research_agent`` — that verifies the agent actually searches the live web and
    cites real sources. If you're reaching for this, first ask whether you should be mocking
    with ``stub_research_subagent`` instead. (``ASSIST_SEARCH_URL`` is untouched — it stays
    set so SearXNG fails fast rather than grinding.)
    """
    from dotenv import dotenv_values, find_dotenv
    key = dotenv_values(find_dotenv(".dev.env")).get("TAVILY_API_KEY")
    saved = os.environ.get("TAVILY_API_KEY")
    if key:
        os.environ["TAVILY_API_KEY"] = key
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("TAVILY_API_KEY", None)
        else:
            os.environ["TAVILY_API_KEY"] = saved


class AgentTestMixin:
    """
    Mixin for TestCase classes that adds agent-specific assertions.

    Usage:
        class MyTest(AgentTestMixin, TestCase):
            def test_something(self):
                agent, root = self.create_agent({...})
                agent.message("Write a file")
                self.assertToolCall(agent, "write_file", "Should have written")
    """

    def assertToolCall(self, agent, tool_name: str, msg: str = None):
        """
        Assert that a specific tool was called by the agent.

        Args:
            agent: The AgentHarness instance
            tool_name: The name of the tool to check for
            msg: Optional custom assertion message
        """
        tool_calls = [m.name for m in agent.all_messages() if isinstance(m, ToolMessage)]

        if msg is None:
            msg = f"Tool '{tool_name}' should have been called. Called tools: {tool_calls}"

        self.assertIn(tool_name, tool_calls, msg)

    def subagent_calls(self, agent) -> list[str]:
        """Names of every subagent dispatched via the `task` tool, in order.

        Reads AIMessage tool_calls (outgoing) rather than ToolMessages
        (results), so a dispatch counts even if the subagent errored.
        Returns a list (not a set) so callers can assert on *how many*
        times a subagent was dispatched, not just whether it was.
        """
        calls = []
        for tool_call in agent_tool_calls(agent, "task"):
            # deepagents' task tool names the target via `subagent_type`, but the
            # small model sometimes emits it under `agent`/`name` instead. The
            # `or` chain also recovers an empty `subagent_type`.
            args = tool_call.get("args") or {}
            subagent = (args.get("subagent_type") or args.get("agent")
                        or args.get("name") or "")
            if subagent:
                calls.append(subagent)
        return calls

    def assertSubAgentCall(self, agent, subagent_name: str, msg: str = None):
        """
        Assert that a specific subagent was called by the agent via the task tool.

        Checks AIMessage tool_calls (outgoing calls) rather than ToolMessages (results),
        so this passes even if the subagent itself errors out.

        Args:
            agent: The AgentHarness instance
            subagent_name: The subagent_type value to look for (e.g. "dev-agent")
            msg: Optional custom assertion message
        """
        calls = self.subagent_calls(agent)

        if msg is None:
            msg = f"Subagent '{subagent_name}' should have been called via task tool. Called subagents: {calls}"

        self.assertIn(subagent_name, calls, msg)

    def message_with_mocked_research(self, build_agent, msg,
                                     findings="(stubbed research findings)"):
        """Build the agent and send ``msg`` with the research subagent mocked — BOTH
        inside the stub.  ``create_agent`` binds the subagent at CONSTRUCTION, so the
        stub must wrap construction too (see ``stub_research_subagent``'s USAGE
        CONSTRAINT); wrapping only ``.message()`` leaves the REAL subagent bound and the
        turn hits (throttled) SearXNG.  ``build_agent`` is a zero-arg callable returning a
        fresh ``AgentHarness``; the agent is returned so callers can assert on its
        messages.  Use for eval prompts that trigger research but don't test search."""
        with stub_research_subagent(findings):
            agent = build_agent()
            agent.message(msg)
        return agent


def final_answer(agent) -> str:
    """The last non-empty AI text message — the answer the user would read."""
    from langchain_core.messages import AIMessage
    for m in reversed(agent.all_messages()):
        if isinstance(m, AIMessage) and isinstance(m.content, str) \
                and m.content.strip():
            return m.content
    return ""


def assertToolCall(test_case, agent, tool_name: str, msg: str = None):
    """
    Assert that a specific tool was called by the agent.

    This function can be used directly or as a helper to add to TestCase classes.

    Args:
        test_case: The TestCase instance (pass self from the test)
        agent: The AgentHarness instance
        tool_name: The name of the tool to check for
        msg: Optional custom assertion message

    Usage (direct):
        from tests.integration.validation.utils import assertToolCall

        agent, root = self.create_agent({...})
        agent.message("Do something")
        assertToolCall(self, agent, "write_file", "Should have written a file")

    Usage (as method - add to TestCase setUp):
        from tests.integration.validation.utils import assertToolCall

        class MyTest(TestCase):
            def setUp(self):
                # Add as instance method
                self.assertToolCall = lambda agent, tool, msg=None: assertToolCall(self, agent, tool, msg)

            def test_something(self):
                agent, root = self.create_agent({...})
                agent.message("Write a file")
                self.assertToolCall(agent, "write_file", "Should have written")
    """
    tool_calls = [m.name for m in agent.all_messages() if isinstance(m, ToolMessage)]

    if msg is None:
        msg = f"Tool '{tool_name}' should have been called. Called tools: {tool_calls}"

    test_case.assertIn(tool_name, tool_calls, msg)


def read_file(path: str) -> str:
    """Returns the full contents of file at path"""
    with open(path, 'r') as f:
        return f.read()

def files_in_directory(path: str) -> list[str]:
    """Returns the files in path as a list"""
    return os.listdir(path)


def agent_tool_calls(agent, name: str | None = None) -> list[dict]:
    """Outgoing tool calls in order, optionally filtered by exact name."""
    calls = [call for message in agent.all_messages()
             if isinstance(message, AIMessage)
             for call in (message.tool_calls or [])]
    return calls if name is None else [
        call for call in calls if call.get("name") == name]


def skill_was_loaded(agent, skill_name: str) -> bool:
    """True iff a tool call loaded the named skill's body.

    Recognizes both routes the SkillsMiddleware exposes:

    - ``load_skill(name=skill_name)`` — the small-model tool registered by
      ``SmallModelSkillsMiddleware``.
    - ``read_file`` / ``read`` with a path containing ``/skills/<name>/`` —
      the upstream deepagents path.

    Shared by the skill-loading evals; grep tool-call args rather than results,
    since the model proves intent the moment it issues the call.
    """
    path_needle = f"/skills/{skill_name}/"
    for tc in agent_tool_calls(agent):
        args = tc.get("args") or {}
        if tc.get("name") == "load_skill" and args.get("name") == skill_name:
            return True
        for value in args.values():
            if isinstance(value, str) and path_needle in value:
                return True
    return False


def executed_commands(agent) -> list[str]:
    """Command strings from every ``execute`` tool call, in order."""
    return [command for call in agent_tool_calls(agent, "execute")
            if (command := (call.get("args") or {}).get("command", ""))]


def cleanup_workspace(path: str) -> None:
    """Remove a sandbox workspace, using Docker to delete root-owned files.

    Sandbox commands (pip, pytest, emacs, ...) write files as root inside the
    bind mount; a plain ``shutil.rmtree`` fails on those without an
    intermediate chmod, so run one in a throwaway alpine container first.
    """
    try:
        subprocess.run(
            ['docker', 'run', '--rm', '-v', f'{path}:/cleanup', 'alpine',
             'sh', '-c', 'chmod -R 777 /cleanup 2>/dev/null; rm -rf /cleanup/*'],
            check=False, timeout=60,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass
    shutil.rmtree(path, ignore_errors=True)


def create_filesystem(root_dir: str,
                      structure: dict):
    """Creates a directory structure and files according to `structure`. For example:
    {"README.org": "This is the readme file",
    "gtd": {"inbox.org": "This is the inbox file"},
           {"projects": {"project1.org": "This is a project file"}}}

    Creates:
    a README.org file with content "This is the readme file"
    a gtd directory
    a gtd/inbox.org file with content "This is the inbox file"
    ..."""
    for name, content in structure.items():
        path = os.path.join(root_dir, name)

        if isinstance(content, str):
            # Create a file with the given content
            with open(path, 'w') as f:
                f.write(content)
        elif isinstance(content, dict):
            # Create a directory and recursively process its contents
            os.makedirs(path, exist_ok=True)
            create_filesystem(path, content)


# -------------------- research URL-provenance spy --------------------

def _urls_in_search_result(result_str: str) -> list[str]:
    """Extract URLs from a search_internet result string
    (``[{'title','url','content'}, ...]``). Returns [] for non-list results
    (e.g. the unavailable message or the empty-guidance steer — both prose)."""
    try:
        items = ast.literal_eval(result_str)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(items, list):
        return []
    return [it["url"] for it in items
            if isinstance(it, dict) and it.get("url")]


class ResearchToolSpy:
    """Context manager that records every ``search_internet`` / ``read_url``
    call made anywhere in the research agent (it patches the names where
    ``assist.agent`` binds them, so nested sub-agent calls are captured too —
    ``all_messages()`` only exposes the top-level thread). Calls pass through to
    the real tools, so research runs for real.

    Optionally injects a fetch failure to test dead-fetch recovery:
      - ``fail_first=N`` — the first N *distinct* URLs fetched return a 404.
      - ``fail_urls={...}`` — these exact URLs return a 404.

    After the ``with`` block:
      ``fetched``        — list[str], every read_url url arg in call order
      ``searched``       — list[str], every search query
      ``search_results`` — set[str], normalized URLs returned by all searches
      ``failed_first``   — list[str] normalized URLs failed via ``fail_first``
    """

    def __init__(self, fail_first: int = 0, fail_urls=None,
                 search_fixture=None, read_fixture=None):
        """``search_fixture`` (list of ``{title,url,content}`` dicts) makes
        ``search_internet`` return that canned set for every query instead of
        hitting SearXNG — deterministic and immune to the upstream-engine
        rate-limits/CAPTCHAs that make live research evals flaky. In canned mode
        ``read_url`` also returns canned text (``read_fixture`` maps normalized
        url->text; otherwise a generic body), so the eval exercises the model's
        URL-choice behavior without any network."""
        self.fetched: list[str] = []
        self.searched: list[str] = []
        self.search_results: set[str] = set()
        self.failed_first: list[str] = []
        self._fail_first = fail_first
        self._fail = {normalize_url(u) for u in (fail_urls or [])}
        self._search_fixture = search_fixture
        self._read_fixture = {normalize_url(k): v
                              for k, v in (read_fixture or {}).items()}
        self._patches: list = []

    @staticmethod
    def _err(url: str) -> str:
        return f"Error fetching URL: 404 Client Error: Not Found for url: {url}"

    def __enter__(self):
        import assist.agent as ag
        real_read, real_search = ag.read_url, ag.search_internet

        # @wraps so deepagents/langchain wrap these as tools named "read_url" /
        # "search_internet" (it derives the tool name + description from
        # __name__/__doc__), not "spy_read"/"spy_search".
        @functools.wraps(real_read)
        def spy_read(url):
            self.fetched.append(url)
            n = normalize_url(url)
            if n in self._fail:
                return self._err(url)
            if (self._fail_first and n not in self.failed_first
                    and len(self.failed_first) < self._fail_first):
                self.failed_first.append(n)
                return self._err(url)
            if self._search_fixture is not None:  # canned mode: no network
                return self._read_fixture.get(n, f"Reference page at {url}.")
            return real_read(url)

        @functools.wraps(real_search)
        def spy_search(query, max_results=5):
            self.searched.append(query)
            if self._search_fixture is not None:
                res = str(self._search_fixture[:max_results])
            else:
                res = real_search(query, max_results)
            for u in _urls_in_search_result(res):
                self.search_results.add(normalize_url(u))
            return res

        self._patches = [patch.object(ag, "read_url", spy_read),
                         patch.object(ag, "search_internet", spy_search)]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self._patches:
            p.stop()
        return False

    def guessed_fetches(self) -> list[str]:
        """Fetched URLs that came from NO search result — i.e. the agent
        constructed/guessed them rather than picking a search hit."""
        return [u for u in self.fetched
                if normalize_url(u) not in self.search_results]

    def fetch_count(self, url: str) -> int:
        n = normalize_url(url)
        return sum(1 for u in self.fetched if normalize_url(u) == n)
