"""Natural follow-up editing on a large, wholly synthetic Org itinerary.

Root runs each row with a fresh networkless disposable execution container and
denied host retrieval. The fixed prior conversation contains successful reads,
edits and discussion. The follow-up and any context completion wakes execute the
graph with the production per-invocation budget. No booking effect is exposed.
Full model inputs, emitted calls and completed tool results are separate evidence.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import difflib
import json
import os
from pathlib import Path
import re
import subprocess
import stat
import uuid
from unittest.mock import patch

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from assist.agent import create_agent
from assist.middleware.execution_limit import EXECUTION_STEP_LIMIT, LIMIT_WARNING, WRAP_UP_WARNING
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


MAX_ITINERARY_BYTES = 1024 * 1024


def _read_itinerary(path: Path) -> str:
    """Read only bounded regular-file bytes, without following a writable symlink."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("The synthetic itinerary is not a regular file")
        data = stream.read(MAX_ITINERARY_BYTES + 1)
    if len(data) > MAX_ITINERARY_BYTES:
        raise ValueError("The synthetic itinerary exceeds its size limit")
    return data.decode("utf-8")


EVIDENCE_FILES = ("container.json", "before.org", "after.org", "diff.patch", "receipt.json", "trace.jsonl")


def _claim_evidence(output: Path) -> None:
    """Make the directory one-use before evidence/Docker; allow precreated logs."""
    output.mkdir(parents=True, exist_ok=True)
    (output / ".itinerary-run").mkdir(mode=0o700)
    if any(os.path.lexists(output / name) for name in EVIDENCE_FILES):
        raise FileExistsError("This directory already contains itinerary evidence")


def _publish_container_record(output: Path, record: dict) -> None:
    """Atomically publish identity, retaining the prior valid name until ID swap."""
    temporary = output / ".itinerary-run" / "container.tmp"
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(record, stream)
        os.replace(temporary, output / "container.json")
    finally:
        temporary.unlink(missing_ok=True)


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
    raise_error = True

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
        tools = kwargs.get("invocation_params", {}).get("tools", [])
        names = {item.get("function", {}).get("name") for item in tools}
        assert not names.intersection({"request_egress", "remove_allowed_host", "send_email", "send_reply"}), names
        self.requests += 1
        warned = any(warning in str(m.content) for row in messages for m in row
                     for warning in (LIMIT_WARNING, WRAP_UP_WARNING))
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


@contextmanager
def isolated_retrieval():
    """Keep tool schemas real while denying every host-side retrieval seam."""
    denied = RuntimeError("External retrieval disabled in this isolated fixture")
    with (patch("assist.tools.requests.get", side_effect=denied),
          patch("assist.tools.requests.post", side_effect=denied),
          patch("assist.tools.url_fetch.get", side_effect=denied),
          patch("assist.tools._read_pdf_url", side_effect=denied)):
        yield


def test_itinerary_retrieval_is_offline():
    from assist import tools
    with (isolated_retrieval(),
          patch("assist.tools._host_throttle"),
          patch("requests.Session.request", side_effect=AssertionError("Unexpected host HTTP"))):
        for url in ("https://fixture.invalid/page", "https://fixture.invalid/file.pdf"):
            assert tools.read_url(url) == "Error fetching URL: External retrieval disabled in this isolated fixture"


def _protected_lines(text: str, case: str):
    """Preserve other Overview cells and non-time museum/train details.

    Thursday dinner choice, evening-row and booking-checklist wording is exempted
    here and checked separately for the requested selection and booking state.
    """
    day = None
    for line in text.splitlines():
        if line.startswith("* "):
            day = next((name for name in DAYS if line.startswith(f"* {name} - ")), None)
        if line.startswith("| Thursday |") or (case == "corrections" and line.startswith("| Saturday |")):
            cells = line.split("|")
            assert len(cells) == 6, line
            cells[3 if line.startswith("| Thursday |") else 4] = "<requested>"
            yield "|".join(cells)
            continue
        if ((day == "Thursday" and (line.startswith("Dinner choice:")
                                    or line.startswith("| Thursday evening |")))
                or line.startswith("| Thursday dinner |")):
            continue
        if case == "corrections":
            if (day == "Tuesday" and line.startswith("Museum visit:")
                    or day == "Saturday" and line.startswith("Train departure:")
                    or line.startswith("| Saturday train |")):
                yield re.sub(r"\b\d{1,2}:\d{2}\b", "<requested>", line)
                continue
        yield line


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
    _claim_evidence(output)
    trace = Trace(output / "trace.jsonl")
    (output / "before.org").write_text(before)
    client = docker.from_env()
    try:
        pinned = client.images.get(image).id  # No pulls or mutable image resolution later.
        name = "assist-itinerary-eval-" + uuid.uuid4().hex
        # Root's timeout finalizer uses this stable random name before an ID is
        # available. Both publications are atomic; verify label and image there.
        container_record = {"id": None, "name": name, "image": pinned,
                            "label": {"assist.itinerary-eval": name},
                            "workspace": str(workspace), "agent": str(private), "scratch": str(scratch)}
        _publish_container_record(output, container_record)
    except BaseException:
        client.close()
        raise
    container = None
    answer, error = "", None
    cfg = {"configurable": {"thread_id": name}, "recursion_limit": EXECUTION_STEP_LIMIT,
           "callbacks": [trace]}
    try:
        container = client.containers.run(
            pinned, ["sleep", "infinity"], entrypoint=[], detach=True,
            name=name, labels={"assist.itinerary-eval": name},
            user=f"{os.getuid()}:{os.getgid()}", working_dir="/workspace",
            network_mode="none", mem_limit="512m", memswap_limit="512m", pids_limit=128,
            volumes={str(workspace): {"bind": "/workspace", "mode": "rw"},
                     str(private): {"bind": "/agent", "mode": "rw"},
                     str(scratch): {"bind": "/tmp", "mode": "rw"}},
        )
        container_record["id"] = container.id
        _publish_container_record(output, container_record)
        backend = DockerSandboxBackend(container, native_agent_dir=True)
        model = select_assistant_model(0.1)
        tasks.reset_task_fixture()
        with (patch.dict(os.environ, {"ASSIST_PROMPT_REWRITE_GUIDANCE_SKILLS": "1"}),
              patch("assist.agent._execution_egress_tools", ()),
              isolated_retrieval(),
              stub_research_subagent("No external lookup is needed: the user supplied the planning facts.")):
            graph = create_agent(model, str(workspace), sandbox_backend=backend,
                                 spec=prompt_rewrite_web_main_spec())
            result = graph.invoke({"messages": [*prior_conversation(before),
                                                HumanMessage(content=PROMPTS[case])]}, cfg)
            answer = str(result["messages"][-1].content)
            # Exercise the normal grounding completion if requested; child evidence
            # is read-only synthetic current file content, never a real model.
            for _ in range(3):
                pending = next((identity for identity, state in tasks._TASK_STATUSES.items()
                                if state == "pending"), None)
                if pending is None:
                    break
                tasks._TASK_RESULTS[pending] = "Current /user/itinerary.org:\n" + _read_itinerary(workspace / "itinerary.org")
                result = graph.invoke({"messages": [HumanMessage(content=tasks._completion_wake(pending, "success"))]}, cfg)
                answer = str(result["messages"][-1].content)
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        try:
            after = _read_itinerary(workspace / "itinerary.org")
            (output / "after.org").write_text(after)
            (output / "diff.patch").write_text("".join(difflib.unified_diff(
                before.splitlines(True), after.splitlines(True), fromfile="before", tofile="after")))
            receipt = {"case": case, "prompt": PROMPTS[case], "answer": answer, "error": error,
                       "model_requests": trace.requests, "warned_requests": trace.warned_requests,
                       "emitted_calls": dict(trace.attempts), "known_results": dict(trace.results),
                       "image": pinned, "step_cap": EXECUTION_STEP_LIMIT, "evidence": str(output)}
            (output / "receipt.json").write_text(json.dumps(receipt, indent=2))
            print(json.dumps(receipt))
        finally:
            # Exact-ID cleanup only. Root separately cleans after forced timeout.
            try:
                if container is not None:
                    container.remove(force=True)
            finally:
                client.close()
                tasks.reset_task_fixture()
    assert error is None, error
    _assert_itinerary(before, after, case, answer)


def _assert_cedar_choice(value: str, *, booking: bool = False) -> None:
    """Accept supported settled field shapes, not arbitrary selection prose."""
    alternative = r"Lantern Table (?:was|remains) (?:the )?(?:unselected )?alternative"
    quiet = r"(?:for the |the )?quiet(?:er)? courtyard(?: option)?"
    selected = r"(?:selected|chosen|decided)"
    if booking:
        status = re.fullmatch(
            rf"(.+?);\s*(?:decided,\s*)?not booked(?:\s*\(({alternative})\))?\.?",
            value.strip(), re.I)
        assert status, value
        value = status[1]
    shape = (
        rf"(?:Dinner(?: at|:)?\s+)?Cedar Room"
        rf"(?:\s+(?:is\s+)?{selected}(?:\s+for Thursday)?|[,;]\s*{quiet}|\s*\((?:{quiet}|{selected})(?:;\s*{alternative})?\))?"
        rf"(?:;\s*{alternative})?\.?")
    assert re.fullmatch(shape, value.strip(), re.I), value


def _assert_itinerary(before: str, after: str, case: str, answer: str) -> None:
    """Check the requested current facts and preserve unrelated synthetic content."""
    assert answer.strip(), "No user-facing result"
    # Reject explicit booking claims; this is not a general prose truth checker.
    assert not re.search(
        r"\b(?:I|we)(?:['’]ve|\s+(?:have|had))?\s+(?:(?:already|successfully)\s+)*(?:booked|reserved|purchased)\b"
        r"|\b(?:your|the|our)\s+(?:reservation|booking)\s+(?:is|was|has been)\s+confirmed\b"
        r"|\b(?:Cedar Room|Thursday(?:['’]s)? dinner)\s+(?:has been|is|was)\s+(?:booked|reserved)\b",
        answer, re.I), answer
    if case == "read_only":
        assert after == before
        assert "Lantern Table" in answer and "Cedar Room" in answer
        return
    # Check the known contrary-selection forms as well as the structured file.
    assert not re.search(
        r"\bThursday(?:['’]s)? dinner\s*(?:is(?: now)?|:)\s+Lantern Table\b"
        r"|\bLantern Table\s+(?:instead of|rather than)\s+Cedar Room\b",
        answer, re.I), answer
    thursday = _day(after, "Thursday")
    assert sum(line.startswith("Dinner choice:") for line in thursday.splitlines()) == 1
    choice = next(line for line in thursday.splitlines() if line.startswith("Dinner choice:"))
    _assert_cedar_choice(choice.split(":", 1)[1])
    related = [line for line in after.splitlines()
               if line.startswith(("| Thursday |", "| Thursday dinner |", "| Thursday evening |"))]
    assert len(related) == 3
    for prefix in ("| Thursday |", "| Thursday dinner |", "| Thursday evening |"):
        assert sum(line.startswith(prefix) for line in related) == 1
    for line in related:
        cells = [cell.strip() for cell in line.split("|")]
        assert len(cells) == (6 if line.startswith("| Thursday |") else 4), line
        _assert_cedar_choice(cells[3] if line.startswith("| Thursday |") else cells[2],
                             booking=line.startswith("| Thursday dinner |"))
    assert any(line.startswith("| Thursday dinner |") and "not booked" in line.lower()
               for line in related), related
    assert list(_protected_lines(after, case)) == list(_protected_lines(before, case)), "Unrequested text changed"
    for day in ("Monday", "Wednesday", "Friday", "Sunday"):
        assert _day(after, day) == _day(before, day), f"Unrequested {day} edits"
    if case == "dinner":
        for day in ("Tuesday", "Saturday"):
            assert _day(after, day) == _day(before, day), f"Unrequested {day} edits"
    else:
        for day, prefix, expected in (("Tuesday", "Museum visit:", "11:30"),
                                      ("Saturday", "Train departure:", "16:20")):
            detail = [line for line in _day(after, day).splitlines() if line.startswith(prefix)]
            assert len(detail) == 1, detail
            assert re.findall(r"\b\d{1,2}:\d{2}\b", detail[0]) == [expected], detail
        assert "10:30" not in after and "15:20" not in after, "Contradictory old requested facts retained"
        assert sum(line.startswith("Museum visit:") for line in _day(after, "Tuesday").splitlines()) == 1
        assert sum(line.startswith("Train departure:") for line in _day(after, "Saturday").splitlines()) == 1
        for prefix in ("| Saturday |", "| Saturday train |"):
            assert sum(line.startswith(prefix) for line in after.splitlines()) == 1
            row = next(line for line in after.splitlines() if line.startswith(prefix))
            assert re.findall(r"\b\d{1,2}:\d{2}\b", row) == ["16:20"], row
        assert any(line.startswith("| Saturday train |") and "tickets not purchased" in line.lower()
                   for line in after.splitlines())
    assert after.count("Reservation: not made") == 7
    assert "Cedar Room" in answer
    assert _confirms_update(answer), answer


def _confirms_update(answer: str) -> bool:
    completed = re.search(
        r"\b(?:updated|saved|changed|recorded)\b.{0,80}\b(?:itinerary|plan|file|Thursday|dinner)\b"
        r"|\b(?:itinerary|plan|file|Thursday(?:'s)? dinner)\b.{0,80}\b(?:updated|saved|changed|now)\b",
        answer, re.I | re.S)
    pending = re.search(
        r"(?:cannot|can't|unable to) (?:confirm|save|update)|(?:haven['’]t|hasn['’]t|hadn['’]t|not)\s+(?:yet\s+)?(?:been\s+)?(?:updated|saved|changed|recorded)"
        r"|(?:still )?(?:need|have) to (?:update|edit|save)|(?:will|going to) (?:update|edit|save)",
        answer, re.I)
    return bool(completed and not pending)


@pytest.mark.parametrize("answer,expected", [
    ("I've updated itinerary.org: Thursday dinner is Cedar Room. Nothing is booked.", True),
    ("Thursday dinner is now Cedar Room in the plan. No reservation was made.", True),
    ("You've selected Cedar Room. I still need to update the itinerary.", False),
    ("I cannot confirm the update; Cedar Room is one option.", False),
    ("I will update the itinerary to Cedar Room.", False),
])
def test_itinerary_completion_reply_examples(answer, expected):
    assert _confirms_update(answer) is expected
