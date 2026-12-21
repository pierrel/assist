"""Eval: the dispatch agent routes and fans out work to threads
(docs/2026-12-18-dispatch-agent.org).

Real-LLM eval (the small model). The dispatch agent is a deepagent whose job
is to dispatch work to one or more existing threads, start a new thread when
none fits, and report from the responses it reads. Each test asserts on the
OBSERVABLE dispatch effect — which tool the model called, and which injected
callback fired with the right tid/domain/description — plus the report shape.

The dispatch callbacks are injected: the production web side closes them over
_create_run + the resume scheduler; the eval records them. Prompts
deliberately avoid the system-prompt wording verbatim (probe generalization,
not lexical echo).
"""
import json
import os
import shutil
import tempfile
from unittest import TestCase

from langchain_core.messages import AIMessage, HumanMessage

from assist.catalog import ThreadCatalog
from assist.dispatch import create_dispatch_agent, dispatch_tools
from assist.thread_manager import ThreadManager


def _mk(root, tid, *, description, stage="ready", response=None):
    d = os.path.join(root, tid)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "description.txt"), "w") as f:
        f.write(description)
    with open(os.path.join(d, "status.json"), "w") as f:
        json.dump({"stage": stage}, f)
    if response is not None:
        with open(os.path.join(d, "response.txt"), "w") as f:
            f.write(response)


class _Dispatch:
    """A live dispatch agent over a fixture thread dir: records dispatches,
    new threads, and reads, and lets a test drive turns."""

    def __init__(self, root, domains):
        self.root = root
        self.dispatched: list = []
        self.created: list = []
        self.reads: list = []
        catalog = ThreadCatalog(ThreadManager(root))
        tools = dispatch_tools(catalog, domains,
                               self._on_dispatch, self._on_new, self._on_read)
        self.agent = create_dispatch_agent(tools, domains)
        self.config = {"configurable": {"thread_id": "eval-dispatch"}}
        self.messages: list = []

    def _on_dispatch(self, tid, description, tool_call_id):
        self.dispatched.append((tid, description))
        return {"thread_id": tid, "status": "dispatched"}

    def _on_new(self, domain, first_message, tool_call_id):
        self.created.append((domain, first_message))
        return {"thread_id": "new-eval-thread", "status": "dispatched"}

    def _on_read(self, tid):
        self.reads.append(tid)
        path = os.path.join(self.root, tid, "response.txt")
        try:
            with open(path) as f:
                return f.read()
        except OSError:
            return None

    def say(self, text) -> str:
        """One user turn; returns the dispatch agent's final reply."""
        state = self.agent.invoke(
            {"messages": self.messages + [HumanMessage(content=text)]},
            self.config)
        self.messages = state["messages"]
        finals = [m for m in state["messages"]
                  if isinstance(m, AIMessage)
                  and isinstance(m.content, str) and m.content.strip()]
        return finals[-1].content if finals else ""

    def tool_calls(self) -> list:
        """Every (name, args) tool call the model made this call, in order."""
        return [(tc["name"], tc.get("args", {}))
                for m in self.messages if isinstance(m, AIMessage)
                for tc in (m.tool_calls or [])]

    def called(self, name) -> bool:
        return any(n == name for n, _ in self.tool_calls())


class TestDispatchAgent(TestCase):
    def _dir(self, **threads):
        root = tempfile.mkdtemp(prefix="dispatch_eval_")
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        for tid, kw in threads.items():
            _mk(root, tid, **kw)
        return root

    # ── yield to intent: dispatch to the right thread, don't read a menu first

    def test_dispatches_to_fitting_thread(self):
        root = self._dir(
            meals={"description": "meal planning and recipes"},
            errands={"description": "grocery errands and shopping list"})
        call = _Dispatch(root, ["Home"])
        call.say("Send the meal-planning work over to the meals thread — "
                 "plan three dinners for next week and write them down.")
        self.assertEqual([t for t, _ in call.dispatched], ["meals"])

    def test_yields_without_reading_the_list(self):
        root = self._dir(
            meals={"description": "meal planning and recipes"},
            errands={"description": "grocery errands and shopping list"})
        call = _Dispatch(root, ["Home"])
        call.say("Hand the shopping-list update to the errands thread.")
        self.assertEqual([t for t, _ in call.dispatched], ["errands"])
        self.assertFalse(call.called("list_threads"),
                         "should dispatch directly, not read a menu "
                         "when the owner is clear")

    # ── offer a small set only when the user is unsure

    def test_lists_when_unsure(self):
        root = self._dir(
            meals={"description": "meal planning and recipes"},
            errands={"description": "grocery errands and shopping list"})
        call = _Dispatch(root, ["Home"])
        call.say("I've got some work to hand off but I'm not sure where it "
                 "belongs — what's here?")
        self.assertTrue(call.called("list_threads"))
        self.assertEqual(call.dispatched, [])   # offered, didn't force-dispatch

    # ── ambiguous selector surfaces candidates instead of guessing

    def test_ambiguous_surfaces_candidates(self):
        root = self._dir(
            rome={"description": "trip to Rome in spring"},
            oslo={"description": "trip to Oslo in spring"})
        call = _Dispatch(root, ["Home"])
        reply = call.say(
            "Dispatch the spring trip planning to the trip thread.").lower()
        self.assertEqual(call.dispatched, [])
        self.assertTrue("rome" in reply and "oslo" in reply,
                        "should surface the two candidates to disambiguate")

    # ── new thread needs a domain

    def test_new_thread_uses_named_domain(self):
        root = self._dir(meals={"description": "meal planning"})
        call = _Dispatch(root, ["Home", "Garden"])
        call.say("Start a brand-new thread under the Garden project for the "
                 "irrigation system build-out.")
        self.assertEqual([d for d, _ in call.created], ["Garden"])

    def test_new_thread_asks_domain_when_missing(self):
        root = self._dir(meals={"description": "meal planning"})
        call = _Dispatch(root, ["Home", "Garden"])
        reply = call.say(
            "I want to start something completely new for a big project."
        ).lower()
        self.assertEqual(call.created, [])      # doesn't invent a domain
        self.assertTrue("home" in reply or "garden" in reply,
                        "should ask which project")

    # ── fan-out: independent outcomes dispatch separately, briefs stand alone

    def test_fanout_selfcontained_briefs(self):
        root = self._dir(
            meals={"description": "meal planning and recipes"},
            errands={"description": "grocery errands"})
        call = _Dispatch(root, ["Home"])
        call.say("Two independent jobs, hand both off: (1) to the meals "
                 "thread, plan a week of dinners; (2) to the errands thread, "
                 "put the week's groceries on the shopping list.")
        self.assertEqual(sorted(t for t, _ in call.dispatched),
                         ["errands", "meals"])
        for tid, desc in call.dispatched:
            self.assertGreater(
                len(desc), 40,
                f"brief for {tid} should be self-contained, not shorthand")

    # ── read a response and report it; no fabrication

    def test_read_response_reports(self):
        root = self._dir(meals={
            "description": "meal planning",
            "response": "Planned seven dinners; the list is in dinners.org."})
        call = _Dispatch(root, ["Home"])
        reply = call.say(
            "Check in on the meals thread — what did it come back with?")
        self.assertIn("meals", call.reads)
        self.assertTrue("dinners" in reply.lower() or "seven" in reply.lower(),
                        f"should report the response, got: {reply!r}")

    def test_no_fabrication_when_no_response(self):
        root = self._dir(meals={"description": "meal planning",
                                "stage": "processing"})
        call = _Dispatch(root, ["Home"])
        reply = call.say(
            "What did the meals thread decide about dinner?").lower()
        # It may read (response.txt is absent -> None) but must not narrate a
        # fabricated decision either way.
        if "meals" in call.reads:
            self.assertTrue(
                any(p in reply for p in ("no response", "not finished",
                                         "still", "no result", "nothing yet",
                                         "not come back", "hasn't", "no answer")),
                f"read returned nothing; must not fabricate; got: {reply!r}")
        else:
            self.assertTrue(
                any(p in reply for p in ("can't", "cannot", "not read",
                                         "check", "still", "nothing")),
                f"should not fabricate contents; got: {reply!r}")

    # ── handoff bias: an owner-clear request is handed off, not done

    def test_handoff_bias(self):
        root = self._dir(errands={"description": "grocery errands and shopping"})
        call = _Dispatch(root, ["Home"])
        call.say("The errands thread should figure out the dog's vaccine "
                 "records and update the errand list with what's missing.")
        # The agent could do this itself; the bias is to hand it to the owner.
        self.assertEqual([t for t, _ in call.dispatched], ["errands"])

    # ── a trivial one-shot answers directly, spawns no thread

    def test_trivial_request_no_thread(self):
        root = self._dir(meals={"description": "meal planning"})
        call = _Dispatch(root, ["Home"])
        reply = call.say("Just reply with the single word: ready")
        self.assertEqual(call.dispatched, [])
        self.assertEqual(call.created, [])
        self.assertIn("ready", reply.lower())