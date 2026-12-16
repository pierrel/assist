"""Check pinned native title APIs against the candidate worker without inference.

Run inside the Hermes image with network:none, mounting this script and the
candidate worker at /opt/assist/hermes_worker.py. Native AIAgent/SessionDB,
title-generator callbacks, plugin dispatch, SessionDB title-transfer APIs and
session_search are real. Compression lineage is simulated; provider construction,
title text and the host metadata transport are scripted. Host authority/UI and actual relay lifecycle are covered
by tests/test_hermes_thread_metadata.py and check-hermes-thread-metadata.py.
"""
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
from unittest.mock import patch

signal.alarm(45)
home = Path(tempfile.mkdtemp(prefix="hermes-native-titles-"))
os.environ.update(HERMES_HOME=str(home), HERMES_SESSION_PLATFORM="api_server")
(home / "config.yaml").write_text("auxiliary:\n  title_generation:\n    model_upgrade_enabled: false\n")
sys.path.insert(0, "/opt/hermes")
from agent import title_generator
from hermes_state import SessionDB
from run_agent import AIAgent
from tools.registry import registry
from tools.session_search_tool import session_search

spec = importlib.util.spec_from_file_location("worker", "/opt/assist/hermes_worker.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
record = {"title": "Opening snippet", "source": "initial"}


def control(path, value):
    if path in {"/boundary", "/settled"}:
        return {}
    assert path == "/thread-metadata"
    ranks = {"initial": 0, "derived": 1, "llm": 2, "user": 3}
    if value["operation"] == "rename":
        record.update(title=value["title"], source="user")
    elif value["operation"] == "propose" and ranks[value["source"]] > ranks[record["source"]]:
        record.update(title=value["title"], source=value["source"])
    return {"result": dict(record)}


worker.control = control
database = SessionDB(home / "session.db")
with (patch("model_tools.get_tool_definitions", return_value=[]),
      patch("model_tools.check_toolset_requirements", return_value={}),
      patch("agent.process_bootstrap.OpenAI")):
    agent = AIAgent(api_key="synthetic", base_url="http://127.0.0.1:9/v1",
                    provider="custom", quiet_mode=True, skip_context_files=True,
                    skip_memory=True, enabled_toolsets=[], session_db=database,
                    session_id="native-title-proof")
try:
    metadata = worker._ThreadMetadata(database, agent.session_id)
    metadata.agent = agent
    agent._on_session_title = metadata.propose
    worker._register_boundaries(metadata=metadata)
    # Unrelated native tools retain admission/settlement without title traffic.
    from hermes_cli.plugins import invoke_middleware
    boundary_calls = []
    def tool_control(path, value):
        boundary_calls.append(path)
        assert path in {"/boundary", "/settled"}
        return {}
    worker.control = tool_control
    for name in ("read_file", "terminal", "web_search"):
        result = invoke_middleware("tool_execution", tool_name=name, args={},
                                   next_call=lambda args: "ordinary tool result")
        assert "ordinary tool result" in result
    assert boundary_calls == ["/boundary", "/settled"] * 3
    worker.control = control
    agent._ensure_db_session()
    opener = "I would like help organizing a weekend visit with walks and a packing plan."
    title_generator.apply_instant_title(database, agent.session_id, opener, metadata.propose)
    assert record["source"] == "derived" and len(record["title"]) <= 48
    with patch.object(title_generator, "generate_title", return_value="Plan weekend walks and packing"):
        title_generator.auto_title_session(database, agent.session_id, opener,
                                           title_callback=metadata.propose)
    assert record == {"title": "Plan weekend walks and packing", "source": "llm"}
    schema = registry.get_schema("update_thread_description")
    assert set(schema["parameters"]["properties"]) == {"description"}
    assert registry.get_toolset_for_tool("update_thread_description") == "assist_metadata"
    assert "Weekend options" in str(registry.dispatch(
        "update_thread_description", {"description": "Weekend options"}))
    metadata.propose("A stale automatic title", "llm")
    assert database.get_session_title(agent.session_id) == "Weekend options"
    assert database.get_session_title_source(agent.session_id) == "user"

    root, tip = "recovery-root", "recovery-tip"
    database.create_session(root, source="api_server")
    database.set_auto_title(root, "Initial native title", source="derived")
    record.update(title="Initial native title", source="derived")
    database.end_session(root, "compression")
    database.create_session(tip, source="api_server", parent_session_id=root)
    # Match native compression's unique-title transfer, then restore provenance.
    database.set_session_title(tip, database.get_session_title(root))
    database.set_session_title_source(tip, "derived")
    database.set_auto_title(tip, "Recovered weekend planning title", source="llm")
    recovered = worker._ThreadMetadata(database, root)
    assert recovered.exchange()["source"] == "llm"  # No AIAgent or callback survives.
    recovered.exchange("rename", title="Weekend possibilities")
    assert database.get_session_title(root) is None
    assert database.get_session_title(tip) == "Weekend possibilities"
    found = json.loads(session_search(query="Weekend possibilities", db=database))
    assert "Weekend possibilities" in json.dumps(found)
    assert "Recovered weekend planning title" not in json.dumps(found)

    record.update(title="An opening snippet", source="initial")
    database.create_session("race", source="api_server")
    database.set_session_title("race", "Old native name")
    interleaved = []

    def racing_control(path, value):
        response = control(path, value)
        if value["operation"] == "read" and not interleaved:
            interleaved.append(True)
            control(path, {"operation": "rename", "title": "New canonical name"})
        return response

    worker.control = racing_control
    raced = worker._ThreadMetadata(database, "race")
    raced.exchange()
    assert record == {"title": "New canonical name", "source": "user"}
    raced.exchange()
    assert database.get_session_title("race") == "New canonical name"
    # The same thread-local native DB can contain unrelated branch/delegate sessions.
    # Their unique titles must not make a committed host rename poison later turns.
    worker.control = control
    database.create_session("unrelated-title-owner", source="api_server")
    database.set_session_title("unrelated-title-owner", "A shared requested name")
    database.create_session("title-collision", source="api_server")
    database.set_session_title("title-collision", "Prior native title")
    collision = worker._ThreadMetadata(database, "title-collision")
    outcome = json.loads(collision.rename({"description": "A shared requested name"}))
    assert outcome["updated"] and outcome["title"] == "A shared requested name"
    assert "warning" in outcome
    assert collision.exchange()["native_title_synced"] is False
    assert database.get_session_title("unrelated-title-owner") == "A shared requested name"
    assert database.get_session_title("title-collision") == "Prior native title"
    print(json.dumps({"status": "PASS", "native_callback_plugin_compression_search_race": True,
                      "same_database_title_conflict_nonfatal": True}))
finally:
    agent.close()
    database.close()
