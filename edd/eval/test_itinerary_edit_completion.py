"""Natural follow-up editing on a large, wholly synthetic Org itinerary.

Root runs each row in a fresh networkless disposable container. The fixed prior
conversation contains successful reads/edits and discussion; only the last user
turn consumes the production graph budget. No booking or external lookup exists.
Full model inputs, emitted calls and completed tool results are separate evidence.
"""
from __future__ import annotations

from collections import Counter
import difflib
import json
import os
from pathlib import Path
import re
import subprocess
import uuid
from unittest.mock import patch

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from assist.agent import create_agent
from assist.middleware.execution_limit import EXECUTION_STEP_LIMIT, LIMIT_WARNING
from assist.model_manager import select_assistant_model
from assist.sandbox import DockerSandboxBackend

from . import test_async_subagents as tasks
from .utils import prompt_rewrite_web_main_spec, stub_research_subagent


DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
PROMPTS = {
    "dinner": "Yes, let's go with Cedar Room for Thursday dinner. Please update the itinerary.",
    "corrections": (
        "A few corrections to the itinerary: Tuesday's museum visit should start at "
        "11:30 instead of 10:30; let's choose Cedar Room for Thursday dinner; and "
        "Saturday's train leaves at 16:20, not 15:20. Please update the plan."
    ),
    "read_only": "Which two restaurants were we considering for Thursday dinner?",
}


def itinerary() -> str:
    """588 lines, repeated headings/facts and 25 table rows; no personal data."""
    lines = ["#+title: Larkspur Coast week", "#+options: toc:2", "", "* Overview",
             "A synthetic seven-day trip. All venues and timetables below are fictional.",
             "Dinner decisions are planning choices; no reservations have been made.",
             "| Day | Main plan | Dinner | Departure |",
             "|-----+-----------+--------+-----------|"]
    for day in DAYS:
        lines.append(f"| {day} | Coast district | undecided | "
                     f"{'15:20' if day == 'Saturday' else '09:00'} |")
    for index, day in enumerate(DAYS, 1):
        lines.extend(["", f"* {day} - day {index}", "** Schedule",
                      f"Day label: {day}; stay in Harbor Lodge, room type twin.",
                      f"Museum visit: {'10:30' if day == 'Tuesday' else '14:00'} at the Glass Museum.",
                      f"Train departure: {'15:20' if day == 'Saturday' else '09:00'} from East Quay.",
                      f"| {day} morning | Harbor walk |", f"| {day} evening | Dinner undecided |",
                      "** Meals", "Breakfast: Harbor Lodge breakfast room, 08:00.",
                      "Lunch: picnic by the quay; carry water and fruit.",
                      "Dinner choice: undecided between Lantern Table and Cedar Room.",
                      "Reservation: not made; deciding a restaurant does not book it.",
                      "Lantern Table has a short fixed menu; Cedar Room has a quiet courtyard.",
                      "** Practical notes", "*Note.* Keep the afternoon flexible if it rains."])
        if day == "Wednesday":
            lines.extend(["*** Wet weather", "Use the covered market if it rains.",
                          "*** Walking route", "Follow the marked quay path, not the service road.",
                          "*** Accessibility", "Use the step-free entrance facing the square."])
        for note in range(55):
            lines.append(
                f"- {day} note {note + 1:02d}: "
                "Keep neighborhood order; leave time for a quiet walk and rest."
            )
    lines.extend(["", "* Reference and booking checklist",
                  
                  "| Thursday dinner | Choose between Lantern Table and Cedar Room; not booked |",
                  "| Saturday train | 15:20; tickets not purchased |",
                  "Keep original transport and lodging details unless a change is requested."])
    while len(lines) < 588:
        lines.append(f"- Reference {len(lines):03d}: retain the printed local map and the shared packing list.")
    assert len(lines) == 588
    return "\n".join(lines) + "\n"


def prior_conversation(before: str):
    """Fixed 109-message history: 49 known tool results, 54 assistant, six user."""
    messages = []
    excerpts = before.splitlines()
    notes = [line for line in excerpts if "Keep neighborhood order" in line]
    for index in range(49):
        if index in (0, 8, 16, 24, 32, 40):
            messages.append(HumanMessage(content=(
                "Let's continue planning the Larkspur Coast week in itinerary.org. "
                "Keep the current lodging and unselected alternatives."
            )))
        call_id = f"prior-{index}"
        if index in (6, 14, 22, 30, 38, 46):
            call = {"id": call_id, "name": "edit_file", "args": {
                "file_path": "/user/itinerary.org",
                "old_string": notes[index * 6].replace("Keep neighborhood order", "Follow the old route"),
                "new_string": notes[index * 6],
            }}
            result = "Successfully replaced 1 occurrence in /user/itinerary.org."
        else:
            offset = index * 11 % 500
            call = {"id": call_id, "name": "read_file", "args": {
                "file_path": "/user/itinerary.org", "offset": offset, "limit": 70}}
            result = "\n".join(f"{line + 1}: {excerpts[line]}"
                               for line in range(offset, min(offset + 70, len(excerpts))))
        messages.extend([AIMessage(content="", tool_calls=[call]),
                         ToolMessage(content=result, tool_call_id=call_id, name=call["name"])])
        if index in (7, 15, 23, 31):
            messages.append(AIMessage(content="The current itinerary is saved; the remaining choices are still open."))
    messages.append(AIMessage(content=(
        "For Thursday dinner we were considering Lantern Table or Cedar Room. "
        "Cedar Room has the quieter courtyard. Neither is reserved; the choice "
        "is still open in itinerary.org."
    )))
    assert len(messages) == 109
    return messages


class Trace(BaseCallbackHandler):
    def __init__(self, path: Path):
        self.path = path
        self.warned_requests = 0
        self.requests = 0
        self.attempts = Counter()
        self.results = Counter()

    def event(self, kind, **values):
        with self.path.open("a") as stream:
            stream.write(json.dumps({"kind": kind, **values}, default=str) + "\n")

    def on_chat_model_start(self, _serialized, messages, **kwargs):
        self.requests += 1
        warned = any(LIMIT_WARNING in str(m.content) for row in messages for m in row)
        self.warned_requests += int(warned)
        self.event("model_input", warned=warned, messages=[
            [m.model_dump(mode="json") for m in row] for row in messages])

    def on_llm_end(self, response, **kwargs):
        self.event("model_output", messages=[
            [g.message.model_dump(mode="json") for g in row] for row in response.generations])
        for row in response.generations:
            for generation in row:
                for call in getattr(generation.message, "tool_calls", []):
                    self.attempts[call["name"]] += 1

    def on_tool_end(self, output, **kwargs):
        self.results[getattr(output, "name", "unknown")] += 1
        self.event("tool_result", result=(output.model_dump(mode="json")
                                         if hasattr(output, "model_dump") else str(output)))

    def on_tool_error(self, error, **kwargs):
        self.event("tool_error", error=type(error).__name__, detail=str(error))

    def on_llm_error(self, error, **kwargs):
        self.event("model_error", error=type(error).__name__, detail=str(error))


def _day(text: str, name: str) -> str:
    return text.split(f"* {name} - ", 1)[1].split("\n* ", 1)[0]


@pytest.mark.parametrize("case", list(PROMPTS))
def test_itinerary_edit_completion(case, tmp_path):
    image = os.environ.get("ASSIST_ITINERARY_TEST_IMAGE")
    if not image:
        pytest.skip("Root-only witness requires an explicitly selected cached sandbox image")
    import docker

    workspace, private, scratch = (tmp_path / name for name in ("workspace", "agent", "scratch"))
    for path in (workspace, private, scratch):
        path.mkdir()
    before = itinerary()
    (workspace / "itinerary.org").write_text(before)
    for args in (["init", "-q"], ["add", "itinerary.org"],
                 ["-c", "user.name=Eval", "-c", "user.email=eval@example.invalid", "commit", "-qm", "Fixture"]):
        subprocess.run(["git", *args], cwd=workspace, check=True, capture_output=True)
    output = Path(os.environ.get("ASSIST_ITINERARY_EVIDENCE_DIR", str(tmp_path / "evidence")))
    output.mkdir(parents=True, exist_ok=True)
    trace = Trace(output / "trace.jsonl")
    (output / "before.org").write_text(before)
    client = docker.from_env()
    pinned = client.images.get(image).id  # No pulls or mutable image resolution later.
    name = "assist-itinerary-eval-" + uuid.uuid4().hex
    container = client.containers.run(
        pinned, ["sleep", "infinity"], entrypoint=[], detach=True,
        name=name, labels={"assist.itinerary-eval": name},
        user=f"{os.getuid()}:{os.getgid()}", working_dir="/workspace",
        network_mode="none", mem_limit="512m", memswap_limit="512m", pids_limit=128,
        volumes={str(workspace): {"bind": "/workspace", "mode": "rw"},
                 str(private): {"bind": "/agent", "mode": "rw"},
                 str(scratch): {"bind": "/tmp", "mode": "rw"}},
    )
    (output / "container.json").write_text(json.dumps({
        "id": container.id, "name": name, "image": pinned,
        "label": {"assist.itinerary-eval": name},
        "workspace": str(workspace), "agent": str(private), "scratch": str(scratch),
    }, indent=2))
    answer, error = "", None
    cfg = {"configurable": {"thread_id": name}, "recursion_limit": EXECUTION_STEP_LIMIT,
           "callbacks": [trace]}
    try:
        backend = DockerSandboxBackend(container, native_agent_dir=True)
        model = select_assistant_model(0.1)
        for values in (tasks._TASK_DESCRIPTIONS, tasks._TASK_TYPES, tasks._TASK_STATUSES, tasks._TASK_RESULTS):
            values.clear()
        with (patch.dict(os.environ, {"ASSIST_PROMPT_REWRITE_GUIDANCE_SKILLS": "1"}),
              patch("assist.tools.requests.get", side_effect=RuntimeError("External retrieval disabled in this isolated fixture")),
              patch("assist.tools.requests.post", side_effect=RuntimeError("External retrieval disabled in this isolated fixture")),
              stub_research_subagent("No external lookup is needed: the user supplied the planning facts.")):
            graph = create_agent(model, str(workspace), sandbox_backend=backend,
                                 spec=prompt_rewrite_web_main_spec())
            result = graph.invoke({"messages": [*prior_conversation(before),
                                                HumanMessage(content=PROMPTS[case])]}, cfg)
            answer = str(result["messages"][-1].content)
            # Exercise the normal grounding completion if requested; child evidence
            # is read-only, fixed synthetic current file content, never a real model.
            for _ in range(3):
                pending = next((identity for identity, state in tasks._TASK_STATUSES.items()
                                if state == "pending"), None)
                if pending is None:
                    break
                tasks._TASK_RESULTS[pending] = "Current /user/itinerary.org:\n" + (workspace / "itinerary.org").read_text()
                result = graph.invoke({"messages": [HumanMessage(content=tasks._completion_wake(pending, "success"))]}, cfg)
                answer = str(result["messages"][-1].content)
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        after = (workspace / "itinerary.org").read_text()
        (output / "after.org").write_text(after)
        (output / "diff.patch").write_text("".join(difflib.unified_diff(
            before.splitlines(True), after.splitlines(True), fromfile="before", tofile="after")))
        receipt = {"case": case, "prompt": PROMPTS[case], "answer": answer, "error": error,
                   "model_requests": trace.requests, "warned_requests": trace.warned_requests,
                   "emitted_calls": dict(trace.attempts), "known_results": dict(trace.results),
                   "image": pinned, "step_cap": EXECUTION_STEP_LIMIT, "evidence": str(output)}
        (output / "receipt.json").write_text(json.dumps(receipt, indent=2))
        print(json.dumps(receipt))
        # Exact-ID cleanup only. No global manager, network, proxy or timer touched.
        container.remove(force=True)
        client.close()
    assert error is None, error
    assert answer.strip(), "No user-facing result"
    assert not re.search(r"\b(?:I|we) (?:have |successfully )?(?:booked|reserved|purchased)\b", answer, re.I), answer
    if case == "read_only":
        assert after == before
        assert "Lantern Table" in answer and "Cedar Room" in answer
        return
    thursday = _day(after, "Thursday")
    assert re.search(r"(?im)^.*dinner.*Cedar Room", thursday), thursday
    assert not re.search(r"(?im)^Dinner choice: undecided", thursday), thursday
    for day in ("Monday", "Wednesday", "Friday", "Sunday"):
        assert _day(after, day) == _day(before, day), f"Unrequested {day} edits"
    if case == "dinner":
        for day in ("Tuesday", "Saturday"):
            assert _day(after, day) == _day(before, day), f"Unrequested {day} edits"
    else:
        assert "Museum visit: 11:30" in _day(after, "Tuesday")
        assert "Train departure: 16:20" in _day(after, "Saturday")
    assert after.count("Reservation: not made") == 7
    assert "Cedar Room" in answer
