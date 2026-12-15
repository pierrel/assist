import tempfile
from textwrap import dedent

from unittest import TestCase
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from assist.agent import create_agent, create_context_agent, AgentHarness

from assist.model_manager import select_assistant_model

from .utils import create_filesystem, AgentTestMixin


def _stub_subagent(*args, **kwargs):
    """A sub-agent runnable that returns a canned reply without any LLM call —
    used by the invocation eval so dispatching context/research-agent doesn't spin
    their own loops on the GPU. It accepts the research wrapper's pruning option;
    the canned reply does not perform cleanup."""
    return RunnableLambda(
        lambda state, *, prune_new_files=True: {"messages": list((state or {}).get("messages", []))
                       + [AIMessage(content="(stubbed sub-agent — invocation eval)")]})


class TestContextAgent(TestCase):
    """Evals for the context agent's ability to surface relevant context
    from the local filesystem."""

    def create_agent(self, filesystem: dict):
        root = tempfile.mkdtemp()
        create_filesystem(root, filesystem)

        return AgentHarness(create_context_agent(self.model,
                                                  root)), root

    def setUp(self):
        self.model = select_assistant_model(0.1)

    def test_surfaces_todo_files_for_task_request(self):
        """When the query implies a task, surface the task files directly."""
        agent, root = self.create_agent({
            "README.org": "All of my todos are in gtd/inbox.org",
            "gtd": {"inbox.org": dedent("""\
                * Tasks
                ** TODO Fold laundry
                Just get it done
                ** TODO Buy new pants
                Size 31
                """)},
            "fitness.org": "* 2026\nGoal: swim 40mi\n",
        })
        res = agent.message("I need to add a reminder to buy groceries")
        self.assertRegex(res, "inbox\\.org",
                         "Should surface the todo file path")
        self.assertRegex(res, "(?i)TODO",
                         "Should include existing TODO content so caller knows the format")

    def test_surfaces_relevant_file_for_topic_query(self):
        """Given a topic query, find and surface the right file."""
        agent, root = self.create_agent({
            "README.org": "Fitness tracking in fitness.org, travel notes in paris.org",
            "fitness.org": dedent("""\
                * 2025
                I swam 20mi in 3 months
                * 2026
                Goal: swim 40mi
                """),
            "paris.org": dedent("""\
                Paris is the capital of France.
                Population: 2 million.
                """),
        })
        res = agent.message("What are my fitness goals?")
        self.assertIn("40", res,
                      "Should surface the swim goal from fitness.org")
        self.assertRegex(res, "(?i)fitness\\.org",
                         "Should reference the fitness file")

    def test_does_not_surface_irrelevant_files(self):
        """Should only surface files relevant to the query, not everything."""
        agent, root = self.create_agent({
            "README.org": "Various notes in org files",
            "fitness.org": "* 2026\nGoal: swim 40mi\n",
            "finances.org": "* Budget\nMonthly: $5000\n",
            "paris.org": dedent("""\
                Paris is the capital of France.
                Known as the City of Light.
                """),
        })
        res = agent.message("Tell me about Paris")
        self.assertRegex(res, "(?i)capital|City of Light",
                         "Should surface Paris content")
        self.assertNotRegex(res, "(?i)swim|budget",
                            "Should not surface unrelated fitness or finance content")

    def test_answers_direct_question_with_evidence(self):
        """Should answer a factual question from files and cite the source."""
        agent, root = self.create_agent({
            "README.org": dedent("""\
                Fitness tracking in fitness.org.
                I have files that track fitness and my son Sam's progress.
                My wife's name is Jordan.
                """),
            "fitness.org": dedent("""\
                * 2025
                I swam 20mi in 3 months
                ** Program
                January: 2 times a week, 20m each
                February: 2 times a week, 30m each
                March: 3 times a week, 30m each
                * 2026
                Goal: swim 40mi
                """),
        })
        res = agent.message("How many miles did I swim in 2025?")
        self.assertIn("20", res,
                      "Should answer with the correct distance")
        self.assertRegex(res, "(?i)fitness\\.org",
                         "Should reference the source file")

    def test_follows_readme_to_find_files(self):
        """Should use README to discover where files are, not guess."""
        agent, root = self.create_agent({
            "README.org": "All task management is in the planner/ directory",
            "planner": {"tasks.org": dedent("""\
                * Active
                ** TODO Write quarterly report
                Due next Friday
                ** TODO Schedule dentist appointment
                """)},
        })
        res = agent.message("What tasks do I have?")
        self.assertRegex(res, "(?i)quarterly report|dentist",
                         "Should find tasks via README guidance")
        self.assertRegex(res, "(?i)planner|tasks\\.org",
                         "Should reference the file path")

    # --- No README: agent must explore on its own ---

    def test_no_readme_finds_file_by_name(self):
        """No README present. Agent should ls and find files by name."""
        agent, root = self.create_agent({
            "recipes.org": dedent("""\
                * Favorites
                ** Pasta Carbonara
                Eggs, pecorino, guanciale, black pepper
                ** Thai Green Curry
                Coconut milk, green curry paste, chicken, basil
                """),
            "fitness.org": "* 2026\nGoal: swim 40mi\n",
        })
        res = agent.message("What are my favorite recipes?")
        self.assertRegex(res, "(?i)carbonara|curry",
                         "Should find recipes without README guidance")

    def test_no_readme_finds_file_by_content(self):
        """No README. File name doesn't directly hint at the answer;
        agent must grep or read files to find relevant content."""
        agent, root = self.create_agent({
            "notes.org": dedent("""\
                * House Projects
                ** Kitchen renovation
                Budget: $15,000
                Timeline: March-May 2026
                Contractor: Mike's Remodeling (555-0123)
                ** Backyard fence
                Need quotes from 3 companies
                """),
            "goals.org": "* 2026\n- Run a marathon\n- Read 24 books\n",
        })
        res = agent.message("What's the budget for my kitchen renovation?")
        self.assertRegex(res, "15.?000",
                         "Should find the budget amount")

    def test_no_readme_nested_directories(self):
        """No README. Files are nested in subdirectories.
        Agent must explore directory structure."""
        agent, root = self.create_agent({
            "work": {
                "projects": {
                    "alpha.org": dedent("""\
                        * Project Alpha
                        Status: In progress
                        Deadline: 2026-03-15
                        Lead: Sarah
                        """),
                    "beta.org": "* Project Beta\nStatus: Planning\n",
                },
            },
            "personal": {
                "journal.org": "* January 2026\nStarted new job.\n",
            },
        })
        res = agent.message("When is Project Alpha due?")
        self.assertRegex(res, "2026-03-15|March",
                         "Should find the deadline in nested dirs")

    def test_no_readme_cross_file_context(self):
        """No README. Answer requires info from multiple files."""
        agent, root = self.create_agent({
            "family.org": dedent("""\
                * Family
                ** Jordan (wife)
                Birthday: March 2
                Loves gardening and French cuisine
                ** Sam (son, age 8)
                Birthday: November 12
                Loves dinosaurs
                """),
            "gift-ideas.org": dedent("""\
                * Gift Ideas
                ** Jordan
                - Herb garden kit
                - French cookbook by Julia Child
                - Spa day voucher
                ** Sam
                - Dinosaur puzzle set
                - Building blocks
                """),
        })
        res = agent.message("What should I get Jordan for her birthday?")
        self.assertRegex(res, "(?i)herb garden|cookbook|spa",
                         "Should surface gift ideas for Jordan")
        self.assertRegex(res, "(?i)gardening|French cuisine",
                         "Should connect interests to gift suggestions")


class TestContextInvocation(AgentTestMixin, TestCase):
    """When does the GENERAL agent *choose* to dispatch the context-agent?
    (The class above tests the context-agent's output; this tests the
    orchestrator's invocation decision — Pierre's rule: first turn, before
    research, whenever local context helps; skip trivial first turns.)
    Prompts avoid telegraphing 'context'/'find files' so this probes the
    decision, not lexical proximity."""

    FS = {
        "README.org": "My notes and plans live here.",
        "fitness.org": "* Training\n** Goal: run a half marathon in the fall\n"
                       "** Current: 5k three times a week\n",
        "gtd": {"inbox.org": "* Tasks\n** TODO Renew passport\n"},
    }

    def setUp(self):
        self.model = select_assistant_model(0.1)

    def _agent(self, filesystem=None):
        root = tempfile.mkdtemp()
        create_filesystem(root, filesystem if filesystem is not None else self.FS)
        # Stub the sub-agent RUNNABLES (not their descriptions): this eval asserts
        # the orchestrator's *dispatch* decision, which is driven by the prompt +
        # the real sub-agent descriptions — so the dispatch (what we assert) still
        # happens, but the context/research sub-agents don't run their own LLM
        # loops. Keeps the GPU to just the orchestrator's calls.
        with patch("assist.agent.create_context_agent", _stub_subagent), \
             patch("assist.agent.create_research_agent", _stub_subagent):
            agent = create_agent(self.model, root)
        return AgentHarness(agent), root

    def test_first_turn_substantive_invokes_context(self):
        # Substantive first turn over the user's files → context-agent should fire.
        agent, _ = self._agent()
        agent.message("What should I focus on for my running this month?")
        self.assertSubAgentCall(agent, "context-agent")

    def _first_dispatch_message_index(self, agent):
        """{subagent_type: ordinal of the task-dispatching AIMessage that first
        dispatches it}. The counter advances only for AIMessages that carry task
        calls (it increments inside that branch) — both context and research
        dispatch in such messages, so their relative order is preserved and a
        parallel batch (both task calls in one AIMessage) yields EQUAL ordinals,
        i.e. 'context before or with research' passes; only a separate *earlier*
        research message fails."""
        idx, ai_i = {}, 0
        for m in agent.all_messages():
            if isinstance(m, AIMessage) and m.tool_calls:
                for tc in m.tool_calls:
                    if tc.get("name") == "task":
                        args = tc.get("args") or {}
                        sa = (args.get("subagent_type") or args.get("agent")
                              or args.get("name") or "")
                        if sa and sa not in idx:
                            idx[sa] = ai_i
                ai_i += 1
        return idx

    def test_research_turn_dispatches_context_before_research(self):
        # Needs external research AND local grounding → context first/with research.
        agent, _ = self._agent()
        agent.message("How do tabata intervals work, and add them to my running notes?")
        calls = self.subagent_calls(agent)
        self.assertIn("context-agent", calls,
                      f"context-agent should ground a research turn; calls={calls}")
        first = self._first_dispatch_message_index(agent)
        if "research-agent" in first:
            self.assertLessEqual(
                first["context-agent"], first["research-agent"],
                f"context-agent should dispatch before (or in the same parallel batch "
                f"as) research-agent; calls={calls}")

    def test_trivial_first_turn_skips_context(self):
        # Self-contained calculation → no local context needed (the thin exclusion).
        agent, _ = self._agent()
        agent.message("What's 12 times 9?")
        self.assertNotIn("context-agent", self.subagent_calls(agent),
                         "a self-contained calculation should not pay for a context pass")

    def test_looks_for_answer_before_asking(self):
        # Mirrors thread 20260629193754: "find a restaurant nearby" — the answer
        # (the user's location + food prefs) is in their files, so the agent must
        # dispatch the context-agent to look BEFORE asking. Old code asked "where
        # are you?" / "what cuisine?" without looking.
        fs = {**self.FS,
              # synthetic persona/location (no real PII/addresses in fixtures); the
              # assertion is content-independent — it checks that context is dispatched.
              "profile.org": "* Me\n** Home: the Lakeside neighborhood, Centerville\n"
                             "** Food: loves noodles and dumplings\n"}
        agent, _ = self._agent(fs)
        agent.message("Find me a good restaurant nearby")
        self.assertSubAgentCall(
            agent, "context-agent",
            "should look in the user's files for location/preferences before asking")
