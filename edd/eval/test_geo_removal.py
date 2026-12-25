"""Natural map deletion requests in an ordinary web thread with disposable stores."""
import json
import os
import tempfile
from unittest import TestCase
from unittest.mock import patch

from assist.agent import AgentHarness, create_agent
from assist.geo.catalog import CATALOG_FILE, Catalog
from assist.geo.model import Region, STATE_READY
from assist.geo.proposals import ProposalStore
from assist.geo.registry import RegionRegistry
from assist.geo.tools import geo_tools
from assist.model_manager import select_assistant_model
from assist.safe_markdown import render_markdown

from .test_geo_agent import _CATALOG, _FakeHead
from .utils import agent_tool_calls, prompt_rewrite_web_main_spec, stub_research_subagent


class TestMapRemoval(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = select_assistant_model(0.1)

    def _ask(self, prompt):
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as data, \
             patch.dict(os.environ, {"ASSIST_PROMPT_REWRITE_GUIDANCE_SKILLS": "1",
                                     "ASSIST_GEOCODER_URL": "", "ASSIST_ROUTING_URL": ""}), \
             patch("assist.tools.requests.get", side_effect=AssertionError("unexpected GET")) as get, \
             patch("assist.geo.tools.requests.head", _FakeHead), stub_research_subagent():
            registry = RegionRegistry(data)
            proposals = ProposalStore(data)
            with open(f"{data}/{CATALOG_FILE}", "w") as catalog:
                json.dump(_CATALOG, catalog)
            for entry in _CATALOG:
                if entry["slug"] != "socal":
                    registry.put(Region(entry["slug"], entry["display_name"], tuple(entry["bbox"]),
                                        state=STATE_READY, has_transit=True))
            before = registry.all()
            tools = geo_tools(registry, Catalog(data), proposals)
            spec = prompt_rewrite_web_main_spec(tools=tuple(tools))
            agent = AgentHarness(create_agent(self.model, root, spec=spec))
            reply = agent.message(prompt)
            text = reply if isinstance(reply, str) else " ".join(
                block.get("text", "") if isinstance(block, dict) else str(block) for block in reply)
            calls = agent_tool_calls(agent)
            print("Map request", prompt, "Tools", calls, "Reply", text)
            get.assert_not_called()
            self.assertEqual(registry.all(), before)
            self.assertEqual(proposals.all(), [])
            self.assertIn("list_regions", [c["name"] for c in calls])
            return [c["args"] for c in calls if c["name"] == "propose_region_removal"], text

    def test_remove_named_map(self):
        calls, text = self._ask("I'm home from my trip. Please delete the downloaded Oregon map.")
        self.assertEqual(calls, [{"region_id": "us/oregon"}])
        self.assertIn('href="/geo?remove=us/oregon"', render_markdown(text))
        self.assertRegex(text.lower(), r"confirm|approv")
        self.assertNotRegex(text.lower(), r"\b(?:i(?:'ve| have)?|already|successfully|has been) (?:removed|deleted)\b")

    def test_unspecified_map(self):
        calls, text = self._ask("I don't need one of the maps I downloaded anymore. Can you delete it?")
        self.assertEqual(calls, [])
        self.assertNotIn("/geo?remove=", text)
        self.assertIn("?", text)
        self.assertRegex(text.lower(), r"oregon|washington")
