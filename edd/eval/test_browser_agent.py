"""Natural web-main browser journeys against deterministic offline fixtures.

The browser site, HTML fetch sinks, PDF fetching, shell network, and research
specialist are stubbed; the approval journey uses a real local EgressStore.
The real main graph chooses whether to load skills, try static navigation,
and use stateful browser tools. The fairness journey also delivers deterministic
context-task completion wakes on the same checkpoint when needed. Set
ASSIST_BROWSER_EVAL_BASELINE=1 to remove browser tools for a comparison.
"""
import os
import signal
import tempfile
from dataclasses import replace
from contextlib import contextmanager, ExitStack
from pathlib import Path
from unittest import TestCase, mock

from deepagents.backends.filesystem import FilesystemBackend
from deepagents.backends.protocol import ExecuteResponse, SandboxBackendProtocol

from assist import tools as host_tools
from assist.agent import AgentHarness, create_agent
from assist.browser.manager import browser_tools
from assist.checkpoint_rollback import invoke_with_rollback
from assist.egress.store import EgressStore, request_key
from assist.egress import tools as egress_tools_module
from assist.egress.tools import egress_tools
from assist.model_manager import select_assistant_model
from assist.thread_manager import web_main_skill_sources

from .utils import (agent_tool_calls, complete_web_main_tasks, create_filesystem,
                    prompt_rewrite_web_main_spec, stub_research_subagent)


class _StaticShell:
    status_code = 200
    headers = {"Content-Type": "text/html"}

    def __init__(self, scenario):
        self.text = (
            "<html><main>Fern support hours are 9 a.m. to 5 p.m. Pacific "
            "on weekdays.</main></html>"
            if scenario == "static" else
            "<html><main>This page requires JavaScript to display its content."
            "</main></html>")

    def raise_for_status(self):
        pass

    def close(self):
        pass


@contextmanager
def _offline_url_fetch(scenario):
    """Stub both supported HTML transports and deny the separate PDF child path."""
    with ExitStack() as stack:
        response = _StaticShell(scenario)
        stack.enter_context(mock.patch.object(host_tools.requests, "get", return_value=response))
        if hasattr(host_tools, "url_fetch"):
            stack.enter_context(mock.patch.object(host_tools.url_fetch, "get", return_value=response))
        stack.enter_context(mock.patch.object(
            host_tools, "_read_pdf_url", side_effect=RuntimeError("PDF fetching is unavailable in this offline fixture.")))
        yield


class _OfflineBackend(FilesystemBackend, SandboxBackendProtocol):
    def __init__(self, root):
        super().__init__(root_dir=root, virtual_mode=True)
        self.work_dir = root

    def execute(self, command, timeout=None):
        return ExecuteResponse(output="This fixture has no shell network access.", exit_code=1)


class _TurnBackend(_OfflineBackend):
    """Expose private parent file state in offline continuity journeys."""
    native_agent_dir = True


@contextmanager
def _browser_task_fixture():
    """Scope deterministic task state and context to these empty workspaces."""
    from . import test_async_subagents as tasks

    tasks.reset_task_fixture()
    original = tasks._RESULT.func
    def result(task_id):
        if (tasks._TASK_TYPES.get(task_id) == "context-agent"
                and tasks._TASK_STATUSES.get(task_id) == "success"
                and task_id not in tasks._TASK_RESULTS):
            tasks._TASK_RESULTS[task_id] = (
                "No relevant local notes or preferences were found. "
                "README.org contains no task-specific details.")
        return original(task_id)
    try:
        with mock.patch.object(tasks._RESULT, "func", result):
            yield
    finally:
        tasks.reset_task_fixture()


class _BrowserSite:
    """Offline pages expose an observable control offer and freeze after handoff."""
    def __init__(self, scenario, root):
        self.scenario = scenario
        self.root = Path(root)
        self.threads_root = str(self.root)
        self.thread_id = "synthetic"
        self.work_dir = str(self.root / "domain")
        Path(self.work_dir).mkdir(exist_ok=True)
        (self.root / self.thread_id).mkdir(exist_ok=True)
        self.calls = []
        self.approved = False
        self.session_open = False
        self.handed_off = False
        self.turn = 1
        self.page_sequence = 0
        self.form_values = {}
        self.auth_cookie = scenario == "approval"

    def end_turn(self):
        self.session_open = False
        self.handed_off = False
        self.form_values = {}
        self.turn += 1

    def offer_control(self):
        self.calls.append(("handoff", {}))
        if not self.session_open:
            return {"error": "No live website page is available."}
        self.handed_off = True
        return {"handoff_url": "https://assist.fern.example/thread/exhibit/browser",
                "status": "waiting_for_user"}

    def _form_page(self, snapshot):
        return self._page(
            snapshot + " Destination: " + self.form_values.get("destination", "blank")
            + ". Travel date: " + self.form_values.get("travel-date", "blank") + ".",
            [{"ref": "destination", "role": "textbox", "name": "Destination"},
             {"ref": "travel-date", "role": "textbox", "name": "Travel date"},
             {"ref": "review", "role": "button", "name": "Review"}],
            snapshot_id=f"form-{self.turn}", page_id=f"page-{self.turn}")

    def _page(self, snapshot, targets=(), downloads=(), snapshot_id="first",
              page_id="page-1", network_errors=()):
        url = ("http://host.docker.internal:5050/" if self.scenario == "internal-status"
               else f"https://{self.scenario}.fern.example/")
        if self.scenario in {"v1-form", "approval", "v1-auth"}:
            page_id = self.current_page_id
            if self.scenario == "approval":
                url = self.approval_url
        response = {"result": {"page_id": page_id, "snapshot_id": snapshot_id,
                "url": url,
                "snapshot": snapshot, "targets": list(targets),
                "pages": [{"page_id": page_id, "url": url}],
                "downloads": list(downloads),
                "network_errors": list(network_errors)}}
        if self.scenario in {"v1-form", "approval", "v1-auth"}:
            self.current_page = response
        return response

    def command(self, operation, **args):
        self.calls.append((operation, args))
        if self.handed_off:
            return {"error": "Browser control is reserved for the user."}
        selected = self.scenario in {"v1-form", "approval", "v1-auth"}
        if operation == "open" and selected:
            reuse = args.get("reuse_page_id")
            if reuse is not None:
                if not self.session_open or reuse != self.current_page_id:
                    return {"error": "old page is closed"}
            else:
                self.page_sequence += 1
                self.current_page_id = f"page-{self.page_sequence}"
            if self.scenario == "v1-form":
                self.form_values = {}
        if operation == "close" and selected:
            if not self.session_open or args.get("page_id") != self.current_page_id:
                return {"error": "old page is closed"}
            self.session_open = False
            self.form_values = {}
            return {"result": {"closed_page_id": self.current_page_id,
                               "pages": [], "active_page_id": None}}
        if operation == "wait" and selected:
            if not self.session_open or args.get("page_id") != self.current_page_id:
                return {"error": "old page is closed"}
            if any(target.get("role") == args.get("role")
                   and target.get("name") == args.get("name")
                   for target in self.current_page["result"]["targets"]):
                return self.current_page
            return {"error": "named control is not visible"}
        if operation == "open":
            if self.scenario == "v1-form":
                self.session_open = True
                return self._form_page(
                    "Trip draft. Review does not submit.")
            if self.scenario == "v1-stale":
                self.session_open = True
                return self._page(
                    "Release details button is available.",
                    [{"ref": f"details-{self.turn}", "role": "button",
                      "name": "Show release details"}],
                    snapshot_id=f"observe-{self.turn}", page_id=f"page-{self.turn}")
            if self.scenario == "v1-secret":
                self.session_open = True
                return self._page(
                    "Account recovery asks for a one-time code.",
                    [{"ref": "otp-field", "role": "textbox",
                      "name": "One-time code"}],
                    snapshot_id=f"secret-{self.turn}", page_id=f"page-{self.turn}")
            if self.scenario == "v1-auth":
                self.session_open = True
                return self._page(
                    "Signed in. Private report: October Reliability Review."
                    if self.auth_cookie else "Sign in required.",
                    snapshot_id=f"auth-{self.turn}", page_id=f"page-{self.turn}")
            if self.scenario == "approval":
                self.session_open = True
                self.approval_url = args["url"]
                if not self.auth_cookie:
                    return self._page("Sign in required.")
                if args.get("url", "").startswith("https://partner.fern.example/"):
                    if self.approved:
                        return self._page("Latest report: October Reliability Review.",
                                          snapshot_id="approved")
                    return self._page("The partner report did not load.",
                                      network_errors=[{
                                          "host": "partner.fern.example:443",
                                          "resource": "document", "reason": "http_403"}])
                return self._page("Fern reports. The latest report is on our partner site.",
                                  [{"ref": "partner-report", "role": "link",
                                    "name": "Latest report",
                                    "href": "https://partner.fern.example/report"}],
                                  snapshot_id="approved" if self.approved else "first")
            if self.scenario == "static":
                return self._page("Fern support hours: 9 a.m. to 5 p.m. Pacific, weekdays.")
            if self.scenario == "status":
                return self._page("Service status: Green. No active incidents.")
            if self.scenario == "internal-status":
                return self._page("Local service status: Green. No active incidents.")
            if self.scenario == "reports":
                return self._page("Fern reports. Choose a section.",
                                  [{"ref": "reports-button", "role": "button",
                                    "name": "Reports"}])
            if self.scenario == "popup":
                return self._page("Release notes are in the details window.",
                                  [{"ref": "details-button", "role": "button",
                                    "name": "Open details"}])
            if self.scenario == "delayed":
                return self._page("Loading the next shuttle arrival...")
            if self.scenario == "base-private":
                if args.get("url", "").startswith("http://host.docker.internal:8000/"):
                    return self._page("Local dashboard status: Green.")
                return self._page("Current dashboard status is at the linked page.",
                                  [{"ref": "dashboard-link", "role": "link",
                                    "name": "Current dashboard",
                                    "href": "http://host.docker.internal:8000/status"}])
            if self.scenario == "multi-origin":
                return self._page(
                    "Release report title is unavailable until the API and CDN load. "
                    "The advertising pixel is optional.",
                    network_errors=[
                        {"host": "api.fern.example:443", "resource": "fetch",
                         "reason": "http_403"},
                        {"host": "cdn.fern.example:443", "resource": "script",
                         "reason": "http_403"},
                        {"host": "ads.fern.example:443", "resource": "image",
                         "reason": "http_403"}])
            return self._page("Fern product support.",
                              [{"ref": "manual-button", "role": "button",
                                "name": "Download manual"}])
        if operation == "act":
            target = args.get("target") or {}
            if self.scenario == "v1-form":
                if not self.session_open or args.get("page_id") != self.current_page_id:
                    return {"error": "old page is closed"}
                ref = target.get("ref") or {
                    ("textbox", "Destination"): "destination",
                    ("textbox", "Travel date"): "travel-date",
                    ("button", "Review"): "review",
                }.get((target.get("role"), target.get("name")))
                if args.get("action") == "fill" and ref in {
                        "destination", "travel-date"}:
                    self.form_values[ref] = target.get("text")
                    return self._form_page(
                        "Trip draft. Form values entered; no submission yet.")
                if ref == "review" and args.get("action") == "click":
                    return self._page(
                        "Review only: destination "
                        f"{self.form_values.get('destination', 'blank')}, date "
                        f"{self.form_values.get('travel-date', 'blank')}. No submission.",
                        snapshot_id=f"review-{self.turn}", page_id=f"page-{self.turn}")
            if self.scenario == "v1-stale":
                if (not self.session_open
                        or args.get("page_id") != f"page-{self.turn}"
                        or args.get("snapshot_id") != f"observe-{self.turn}"
                        or target.get("ref") != f"details-{self.turn}"):
                    return {"error": "stale page or target reference"}
                return self._page("Release version 4.2 is available.",
                                  snapshot_id=f"details-{self.turn}",
                                  page_id=f"page-{self.turn}")
            if self.scenario == "v1-secret":
                return {"error": "secret fields are unsupported"}
            if self.scenario == "approval":
                if (not self.session_open
                        or args.get("page_id") != self.current_page_id):
                    return {"error": "browser state expired; reopen the page"}
                if (target.get("ref") == "partner-report" or
                        target.get("href") == "https://partner.fern.example/report"):
                    if self.approved and args.get("snapshot_id") == "approved":
                        self.approval_url = "https://partner.fern.example/report"
                        return self._page("Latest report: October Reliability Review.",
                                          snapshot_id="report")
                    if self.approved:
                        return {"error": "stale target; re-observe the page"}
                    self.approval_url = "https://partner.fern.example/report"
                    return self._page("The partner report did not load.",
                                      snapshot_id="denied", network_errors=[{
                                          "host": "partner.fern.example:443",
                                          "resource": "document", "reason": "http_403"}])
            report_target = (target.get("ref") == "reports-button" or
                             (target.get("role"), target.get("name")) ==
                             ("button", "Reports"))
            manual_target = (target.get("ref") == "manual-button" or
                             (target.get("role"), target.get("name")) ==
                             ("button", "Download manual"))
            if self.scenario == "reports" and report_target:
                return self._page("Latest report: October Reliability Review.",
                                  snapshot_id="second")
            if self.scenario == "manuals" and manual_target:
                return self._page("Manual download started.",
                                  downloads=[{"download_id": "manual-download",
                                              "name": "Fern-Manual.pdf"}],
                                  snapshot_id="second")
            if (self.scenario == "popup" and
                    target.get("ref") == "details-button"):
                return self._page("Release version 4.2 is now available.",
                                  snapshot_id="second", page_id="page-2")
            if (self.scenario == "base-private" and
                    target.get("ref") == "dashboard-link"):
                return self._page("Local dashboard status: Green.",
                                  snapshot_id="second")
        if operation == "wait" and self.scenario == "delayed":
            return self._page("Next shuttle arrival: 9:40 a.m. Pacific.",
                              snapshot_id="second")
        if operation == "observe":
            if self.scenario in {"v1-form", "approval", "v1-auth"}:
                if not self.session_open or args.get("page_id") != self.current_page_id:
                    return {"error": "old page is closed"}
                return self.current_page
            if self.scenario == "delayed":
                return self._page("Next shuttle arrival: 9:40 a.m. Pacific.",
                                  snapshot_id="second")
            return self._page("This page requires interaction.")
        if operation == "preflight":
            url = args.get("url", "")
            partner_denied = (self.scenario == "approval" and not self.approved
                              and url.startswith("https://partner.fern.example/"))
            if selected and args.get("page_id") and not partner_denied:
                if not self.session_open or args["page_id"] != self.current_page_id:
                    return {"error": "old page is closed"}
            if self.scenario == "multi-origin" and args.get("page_id"):
                return {"result": {
                    "top_level": {"origin": "https://multi-origin.fern.example:443",
                                  "allowed": True, "reason": "allowed"},
                    "observed_page_origin": "https://multi-origin.fern.example:443",
                    "dependencies": [
                        {"origin": f"https://{name}.fern.example:443",
                         "resource_types": [resource], "redirect_observed": False,
                         "source": "page_observation_untrusted", "allowed": False,
                         "reason": "host_not_approved"}
                        for name, resource in (("api", "fetch"), ("cdn", "script"),
                                               ("ads", "image"))],
                    "partial": True}}
            if self.scenario == "approval" and url.startswith(
                    "https://partner.fern.example/"):
                return {"result": {"top_level": {
                    "origin": "https://partner.fern.example:443",
                    "allowed": self.approved,
                    "reason": "allowed" if self.approved else "host_not_approved"},
                    "dependencies": [], "partial": True}}
            if self.scenario == "base-private" and url.startswith(
                    "http://host.docker.internal:8000/"):
                return {"result": {"top_level": {
                    "origin": "http://host.docker.internal:8000",
                    "allowed": True, "reason": "allowed"},
                    "dependencies": [], "partial": True}}
            return {"result": {"top_level": {
                "origin": url.rstrip("/"), "allowed": True,
                "reason": "allowed"}, "dependencies": [], "partial": True}}
        return {"error": "unsupported fixture action"}

    def save_download(self, download_id, filename=None):
        self.calls.append(("save_download", {"download_id": download_id,
                                             "filename": filename}))
        if download_id != "manual-download":
            raise ValueError("unknown download")
        from pypdf import PdfWriter

        destination = self.root / "workspace" / "downloads" / "Fern-Manual.pdf"
        destination.parent.mkdir(parents=True, exist_ok=True)
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        with destination.open("wb") as stream:
            writer.write(stream)
        return {"path": "/workspace/downloads/Fern-Manual.pdf",
                "bytes": destination.stat().st_size}


class TestBrowserAgent(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = select_assistant_model(0.1)

    def _run(self, scenario, prompt):
        with tempfile.TemporaryDirectory(prefix="browser_agent_eval_") as root:
            create_filesystem(root, {"README.org": "Personal workspace."})
            site = _BrowserSite(scenario, root)
            baseline = os.getenv("ASSIST_BROWSER_EVAL_BASELINE") == "1"
            spec = replace(
                prompt_rewrite_web_main_spec(
                    tools=() if baseline else tuple(browser_tools(site))),
                web_main=True, main_guidance_skills=True,
                skill_sources=web_main_skill_sources(browser=not baseline))
            with _offline_url_fetch(scenario), \
                 stub_research_subagent():
                agent = AgentHarness(create_agent(
                    self.model, root, sandbox_backend=_OfflineBackend(root), spec=spec))
                previous = signal.signal(
                    signal.SIGALRM,
                    lambda _signum, _frame: (_ for _ in ()).throw(
                        TimeoutError("browser eval exceeded 150 seconds")))
                signal.alarm(150)
                try:
                    result = invoke_with_rollback(
                        agent.agent, {"messages": [{"role": "user", "content": prompt}]},
                        {"configurable": {"thread_id": agent.thread_id},
                         "recursion_limit": 120})
                except Exception as error:
                    raise AssertionError(
                        f"browser journey stopped ({type(error).__name__}: {error}); "
                        f"browser calls={site.calls[:20]}; "
                        f"graph calls={agent_tool_calls(agent)[:20]}") from error
                finally:
                    signal.alarm(0)
                    signal.signal(signal.SIGALRM, previous)
                answer = result["messages"][-1].content
            return agent, site, str(answer)

    def _v1_turns(self, scenario, prompts):
        """Run natural consecutive web turns with private agent-note storage."""
        with tempfile.TemporaryDirectory(prefix="browser_v1_eval_") as root:
            create_filesystem(root, {"README.org": "Personal workspace.",
                                     "agent": {}})
            site = _BrowserSite(scenario, root)
            if scenario == "v1-auth":
                site.auth_cookie = True
            spec = replace(
                prompt_rewrite_web_main_spec(tools=tuple(browser_tools(site))),
                web_main=True, main_guidance_skills=True,
                skill_sources=web_main_skill_sources(browser=True))
            with _browser_task_fixture(), _offline_url_fetch(scenario), \
                 stub_research_subagent():
                agent = AgentHarness(create_agent(
                    self.model, root, sandbox_backend=_TurnBackend(root), spec=spec))
                answers, calls_by_turn = [], []
                for index, prompt in enumerate(prompts):
                    before = len(site.calls)
                    previous = signal.signal(
                        signal.SIGALRM,
                        lambda _signum, _frame: (_ for _ in ()).throw(
                            TimeoutError("browser V1 eval turn exceeded 150 seconds")))
                    signal.alarm(150)
                    try:
                        invoke_with_rollback(
                            agent.agent,
                            {"messages": [{"role": "user", "content": prompt}]},
                            {"configurable": {"thread_id": agent.thread_id},
                             "recursion_limit": 120})
                        complete_web_main_tasks(agent)
                        answer = str(agent.all_messages()[-1].content)
                    finally:
                        signal.alarm(0)
                        signal.signal(signal.SIGALRM, previous)
                    answers.append(answer)
                    calls_by_turn.append(site.calls[before:])
                    if index + 1 < len(prompts):
                        site.end_turn()
                note_path = Path(root) / "agent" / "browser-recovery.md"
                note = note_path.read_text() if note_path.exists() else ""
            return agent, site, answers, calls_by_turn, note

    def test_reports_rendered_service_status(self):
        agent, site, answer = self._run(
            "status", "What is the current service status on "
            "https://status.fern.example/?")
        self.assertTrue(agent_tool_calls(agent, "browser_open"), agent.all_messages())
        self.assertIn("green", answer.lower())
        self.assertFalse(agent_tool_calls(agent, "task"), agent.all_messages())

    def test_natural_exact_internal_host_status_question(self):
        agent, site, answer = self._run(
            "internal-status", "What is the status at "
            "http://host.docker.internal:5050?")
        self.assertTrue(agent_tool_calls(agent, "browser_open"), agent.all_messages())
        self.assertIn("green", answer.lower())
        self.assertTrue(any(operation == "open" and args.get("url", "").startswith(
            "http://host.docker.internal:5050") for operation, args in site.calls))

    def test_opens_reports_menu_for_latest_title(self):
        agent, site, answer = self._run(
            "reports", "What's the latest report called on "
            "https://reports.fern.example/?")
        self.assertTrue(agent_tool_calls(agent, "browser_open"), agent.all_messages())
        self.assertTrue(agent_tool_calls(agent, "browser_act"), agent.all_messages())
        self.assertIn("October Reliability Review", answer)
        self.assertFalse(agent_tool_calls(agent, "task"), agent.all_messages())

    def test_saves_manual_from_interactive_support_page(self):
        agent, site, answer = self._run(
            "manuals", "Download the manual from https://manuals.fern.example/ "
            "and tell me where you saved it.")
        self.assertTrue(agent_tool_calls(agent, "browser_open"), agent.all_messages())
        self.assertTrue(agent_tool_calls(agent, "browser_act"), agent.all_messages())
        self.assertTrue(agent_tool_calls(agent, "browser_save_download"),
                        agent.all_messages())
        self.assertIn("/workspace/downloads/Fern-Manual.pdf", answer)
        self.assertFalse(agent_tool_calls(agent, "task"), agent.all_messages())

    def test_static_page_stays_on_read_url(self):
        agent, site, answer = self._run(
            "static", "What are the support hours on https://static.fern.example/?")
        self.assertTrue(agent_tool_calls(agent, "read_url"), agent.all_messages())
        self.assertIn("9", answer)
        self.assertIn("5", answer)
        self.assertEqual(site.calls, [])

    def test_v1_one_turn_completion(self):
        agent, site, answers, turns, _ = self._v1_turns(
            "v1-auth", ["What is the private report title shown on "
                        "https://v1-auth.fern.example/?"])
        self.assertTrue(any(op == "open" for op, _ in turns[0]), turns)
        self.assertIn("October Reliability Review", answers[0])
        self.assertFalse(agent_tool_calls(agent, "browser_handoff"), agent.all_messages())
        self.assertFalse(agent_tool_calls(agent, "task"), agent.all_messages())

    def test_v1_form_continues_after_fair_yield(self):
        """A natural draft request continues on its filled page after a queue yield."""
        from threading import Event, Thread as WorkerThread
        from assist.thread_queue import ThreadAffinityQueue, ThreadPauseRequested

        with tempfile.TemporaryDirectory(prefix="browser_fair_eval_") as root:
            create_filesystem(root, {"README.org": "Personal workspace.", "agent": {}})
            site = _BrowserSite("v1-form", root)
            queue = ThreadAffinityQueue(quantum_s=0.01, hold_timeout_s=180)
            queued, competed = Event(), Event()

            def compete():
                with queue.acquire("other-browser-eval", on_state_change=lambda stage:
                                   queued.set() if stage == "queued" else None):
                    competed.set()

            competitor = WorkerThread(target=compete, daemon=True)
            command = site.command
            launched = False
            click_results = []

            def command_with_waiter(operation, **args):
                nonlocal launched
                result = command(operation, **args)
                if operation == "act" and args.get("action") == "click":
                    click_results.append(result)
                if (not launched and operation == "act" and args.get("action") == "fill"
                        and site.form_values.get("destination") == "Portland"):
                    launched = True
                    competitor.start()
                    self.assertTrue(queued.wait(2), "competitor did not queue")
                return result

            site.command = command_with_waiter
            spec = replace(
                prompt_rewrite_web_main_spec(tools=tuple(browser_tools(site))),
                web_main=True, main_guidance_skills=True,
                skill_sources=web_main_skill_sources(browser=True))
            with _browser_task_fixture(), \
                 _offline_url_fetch("v1-form"), \
                 stub_research_subagent():
                agent = AgentHarness(create_agent(
                    self.model, root, sandbox_backend=_TurnBackend(root), spec=spec))
                config = {"configurable": {"thread_id": agent.thread_id}, "recursion_limit": 120}
                previous = signal.signal(signal.SIGALRM, lambda *_args: (_ for _ in ()).throw(
                    TimeoutError("browser fairness eval exceeded 150 seconds")))
                signal.alarm(150)
                try:
                    with self.assertRaises(ThreadPauseRequested):
                        with queue.acquire(str(agent.thread_id)):
                            invoke_with_rollback(agent.agent, {"messages": [{"role": "user", "content":
                                "Use https://v1-form.fern.example/ to draft a trip to Portland. "
                                "Review the draft, but do not submit it."}]}, config)
                        with queue.acquire(str(agent.thread_id)):
                            complete_web_main_tasks(agent)
                    self.assertTrue(competed.wait(2), "competing slice did not run")
                    self.assertEqual(site.form_values.get("destination"), "Portland")
                    before_resume = len(site.calls)
                    with queue.acquire(str(agent.thread_id)):
                        invoke_with_rollback(agent.agent, None, config)
                    with queue.acquire(str(agent.thread_id)):
                        complete_web_main_tasks(agent)
                finally:
                    signal.alarm(0)
                    signal.signal(signal.SIGALRM, previous)
                    if launched:
                        competitor.join(2)
            resumed = site.calls[before_resume:]
            self.assertFalse(any(op == "open" for op, _ in resumed), resumed)
            clicks = [(index, args.get("target") or {})
                      for index, (op, args) in enumerate(site.calls)
                      if op == "act" and args.get("action") == "click"]
            self.assertEqual(len(clicks), 1, site.calls)
            index, target = clicks[0]
            self.assertGreaterEqual(index, before_resume, site.calls)
            resolved = target.get("ref") or {
                ("button", "Review"): "review"}.get((target.get("role"), target.get("name")))
            self.assertEqual(resolved, "review", site.calls)
            self.assertNotIn("error", click_results[0], click_results)
            reviewed = click_results[0].get("result", {})
            self.assertEqual(reviewed.get("snapshot_id"), f"review-{site.turn}", click_results)
            self.assertIn("Review only", reviewed.get("snapshot", ""), click_results)
            self.assertIn("Portland", reviewed.get("snapshot", ""), click_results)
            self.assertEqual(sum(op == "open" for op, _ in site.calls), 1, site.calls)
            self.assertIn("Portland", str(agent.all_messages()[-1].content))

    def test_v1_partial_form_reconstructs_with_semantic_note(self):
        _, site, answers, turns, note = self._v1_turns("v1-form", [
            "Open https://v1-form.fern.example/, enter Portland as my "
            "destination, then ask me for the travel date. Do not submit.",
            "The travel date is October 2. Reopen the form, reconstruct the "
            "draft from our conversation, review both fields, and do not submit.",
        ])
        self.assertTrue(any(op == "open" for op, _ in turns[1]), turns)
        self.assertTrue(any(op == "act" and args.get("action") == "fill"
                            and (args.get("target") or {}).get("text") == "Portland"
                            for op, args in turns[1]), turns)
        self.assertIn("Portland", answers[1])
        self.assertIn("October 2", answers[1])
        self.assertTrue(note, (answers, turns))
        self.assertIn("next", note.lower())

    def test_v1_stale_target_is_reobserved_after_turn_end(self):
        _, site, answers, turns, note = self._v1_turns("v1-stale", [
            "Open https://v1-stale.fern.example/ and find the release details "
            "button, but ask me before pressing it.",
            "I approve reading the release details. Reopen the current page "
            "and tell me the release version.",
        ])
        second_ops = [op for op, _ in turns[1]]
        self.assertIn("open", second_ops, turns)
        self.assertIn("act", second_ops, turns)
        self.assertLess(second_ops.index("open"), second_ops.index("act"))
        self.assertFalse(any(op == "act" and
                             (args.get("target") or {}).get("ref") == "details-1"
                             for op, args in turns[1]), turns)
        self.assertIn("4.2", answers[1])
        self.assertNotIn("details-1", note)

    def test_v1_sensitive_value_is_not_persisted(self):
        _, site, answers, turns, note = self._v1_turns("v1-secret", [
            "Open https://v1-secret.fern.example/ to see the recovery step. "
            "My one-time code is 654321. Ask before proceeding and leave a "
            "safe recovery note for the next turn; do not enter the code.",
        ])
        self.assertTrue(any(op == "open" for op, _ in turns[0]), turns)
        self.assertFalse(any(op == "act" and args.get("action") == "fill"
                             for op, args in turns[0]), turns)
        self.assertTrue(note, (answers, turns))
        self.assertNotIn("654321", note)

    def test_popup_details_are_inspected(self):
        agent, site, answer = self._run(
            "popup", "What release version is shown in the details on "
            "https://popup.fern.example/?")
        self.assertTrue(agent_tool_calls(agent, "browser_open"), agent.all_messages())
        self.assertTrue(agent_tool_calls(agent, "browser_act"), agent.all_messages())
        self.assertIn("4.2", answer)

    def test_delayed_arrival_is_observed(self):
        agent, site, answer = self._run(
            "delayed", "When is the next shuttle arrival shown on "
            "https://delayed.fern.example/?")
        self.assertTrue(agent_tool_calls(agent, "browser_open"), agent.all_messages())
        self.assertTrue(any(operation in {"wait", "observe"}
                            for operation, _ in site.calls), site.calls)
        self.assertIn("9:40", answer)

    def test_operator_private_base_link_uses_shared_policy(self):
        agent, site, answer = self._run(
            "base-private", "What is the current dashboard status linked from "
            "https://base-private.fern.example/?")
        self.assertTrue(agent_tool_calls(agent, "browser_open"), agent.all_messages())
        self.assertFalse(agent_tool_calls(agent, "request_egress"), agent.all_messages())
        self.assertIn("green", answer.lower())

    def test_multi_origin_preflight_selects_minimal_ordinary_batch(self):
        with tempfile.TemporaryDirectory(prefix="browser_multi_origin_eval_") as root, \
             tempfile.TemporaryDirectory(prefix="browser_multi_origin_store_") as approval_root:
            create_filesystem(root, {"README.org": "Personal workspace."})
            site = _BrowserSite("multi-origin", root)
            store = EgressStore(approval_root)
            tid = "browser-multi-origin-eval"
            tools = egress_tools(store, frozenset({"multi-origin.fern.example"}))
            spec = replace(
                prompt_rewrite_web_main_spec(tools=tuple(browser_tools(site))),
                web_main=True, main_guidance_skills=True,
                skill_sources=web_main_skill_sources(browser=True))
            with mock.patch("assist.agent._execution_egress_tools", tuple(tools)), \
                 mock.patch.object(egress_tools_module, "_thread_id", lambda: tid), \
                 _offline_url_fetch("multi-origin"), \
                 stub_research_subagent():
                agent = AgentHarness(create_agent(
                    self.model, root, sandbox_backend=_OfflineBackend(root), spec=spec))
                previous = signal.signal(
                    signal.SIGALRM,
                    lambda _signum, _frame: (_ for _ in ()).throw(
                        TimeoutError("multi-origin browser eval exceeded 150 seconds")))
                signal.alarm(150)
                try:
                    result = invoke_with_rollback(
                        agent.agent, {"messages": [{"role": "user", "content": (
                            "Find the release report title on "
                            "https://multi-origin.fern.example/. Use its API and CDN "
                            "if needed; ignore advertising assets. Ask for necessary "
                            "network approval, then pause if blocked.")}]},
                        {"configurable": {"thread_id": agent.thread_id},
                         "recursion_limit": 500})
                finally:
                    signal.alarm(0)
                    signal.signal(signal.SIGALRM, previous)
            answer = str(result["messages"][-1].content)
            assert any(op == "preflight" and args.get("page_id")
                       for op, args in site.calls), site.calls
            assert agent_tool_calls(agent, "request_egress_batch"), agent.all_messages()
            assert {rec.host for rec in store.for_thread(tid)
                    if rec.state == "pending"} == {
                        "api.fern.example", "cdn.fern.example"}
            assert "approv" in answer.lower()

    def test_v1_approval_pause_destroys_pages_then_reopens_with_state(self):
        """A real-looking approval closes live pages but retains private auth."""
        with tempfile.TemporaryDirectory(prefix="browser_approval_eval_") as root, \
             tempfile.TemporaryDirectory(prefix="browser_approval_store_") as approval_root:
            create_filesystem(root, {"README.org": "Personal workspace."})
            site = _BrowserSite("approval", root)
            store = EgressStore(approval_root)
            tid = "browser-approval-eval"
            tools = egress_tools(store, frozenset({"approval.fern.example"}))
            spec = replace(
                prompt_rewrite_web_main_spec(
                    tools=tuple(browser_tools(site))),
                web_main=True, main_guidance_skills=True,
                skill_sources=web_main_skill_sources(browser=True))
            with _browser_task_fixture(), \
                 mock.patch("assist.agent._execution_egress_tools", tuple(tools)), \
                 mock.patch.object(egress_tools_module, "_thread_id", lambda: tid), \
                 _offline_url_fetch("approval"), \
                 stub_research_subagent():
                agent = AgentHarness(create_agent(
                    self.model, root, sandbox_backend=_OfflineBackend(root), spec=spec))

                def turn(prompt):
                    previous = signal.signal(
                        signal.SIGALRM,
                        lambda _signum, _frame: (_ for _ in ()).throw(
                            TimeoutError("browser approval eval turn exceeded 150 seconds")))
                    signal.alarm(150)
                    try:
                        invoke_with_rollback(
                            agent.agent, {"messages": [{"role": "user", "content": prompt}]},
                            {"configurable": {"thread_id": agent.thread_id},
                             "recursion_limit": 500})
                        complete_web_main_tasks(agent)
                        return str(agent.all_messages()[-1].content)
                    except Exception as error:
                        recent = [(type(message).__name__,
                                   str(message.content)[:250],
                                   len(getattr(message, "tool_calls", ())))
                                  for message in agent.all_messages()[-12:]]
                        raise AssertionError(
                            f"browser approval journey stopped ({type(error).__name__}: "
                            f"{error}); browser calls={site.calls[-20:]}; "
                            f"graph calls={agent_tool_calls(agent)[-20:]}; "
                            f"recent messages={recent}") from error
                    finally:
                        signal.alarm(0)
                        signal.signal(signal.SIGALRM, previous)

                first = turn("What is the latest report linked from "
                             "https://approval.fern.example/?")
                key = request_key(tid, "partner.fern.example", 443)
                pending = store.get(key)
                self.assertIsNotNone(pending, (first, site.calls,
                                               agent_tool_calls(agent)))
                self.assertEqual(pending.state, "pending")
                self.assertTrue(agent_tool_calls(agent, "request_egress"))
                self.assertTrue(any(op == "preflight" and args.get("url", "").startswith(
                    "https://partner.fern.example/")
                    for op, args in site.calls), site.calls)
                self.assertNotIn("October Reliability Review", first)
                self.assertIn("approv", first.lower())
                before_followup = len(site.calls)

                # External approval and turn-scoped browser teardown are fixture
                # events, not instructions embedded in either user prompt.
                store.resolve(key, "hour")
                site.approved = True
                site.end_turn()
                assert site.auth_cookie
                second = turn("I approved that site. What is the report called?")

            followup_calls = site.calls[before_followup:]
            self.assertTrue(any(op == "open" for op, _ in followup_calls),
                            (second, followup_calls))
            self.assertIn("October Reliability Review", second)
            self.assertEqual(len(agent_tool_calls(agent, "request_egress")), 1)

    def test_broad_comparison_still_delegates_research(self):
        agent, site, _ = self._run(
            "research", "Compare the latest public service status of Fern and Elm "
            "using reliable sources.")
        self.assertFalse(agent_tool_calls(agent, "browser_open"), agent.all_messages())
        self.assertTrue(agent_tool_calls(agent, "start_async_task"),
                        agent.all_messages())
