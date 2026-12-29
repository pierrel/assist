"""Mixed-history natural follow-ups, separate from the frozen stride stress row.

Tool mixes and conversation sizes mirror aggregate incident measurements. All
history is synthetic. Prior file edits are replayed in memory so each read/diff
and the final fixture agree. Historical shell, search and task records execute
nothing; the current user turn uses the isolated real graph from the stress row.
"""
from collections import Counter
import difflib
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from . import test_itinerary_edit_completion as scenario


DINNER_PROMPT = "Alright, please update the itinerary accordingly."
_DINNER_READS = [(0, 30), (58, 18), (89, 22), (142, 24), (159, 26),
                 (205, 28), (238, 24), (260, 24), (317, 22), (362, 22),
                 (394, 22), (420, 24), (474, 24), (531, 22),
                 (340, 22), (188, 18), (95, 20), (124, 20)]
_CORRECTION_READS = [(0, 260), (72, 160), (166, 160), (244, 130),
                     (312, 180), (384, 160), (455, 150), (510, 140),
                     (124, 150), (286, 130), (408, 22), (430, 25)]
_PARAGRAPHS = (
    "The week keeps Harbor Lodge as a single base, so there is no need to move bags "
    "between hotels. Breakfast stays at the lodge and lunches remain picnics by the quay. "
    "Leaving those arrangements alone gives us flexibility without remaking the whole plan.",
    "The Glass Museum is the indoor option. The market and quay are the outdoor options. "
    "If the weather changes, use the covered market rather than trying to fit another "
    "cross-town journey into the same afternoon. The listed times are planning notes.",
    "Lantern Table offers a short fixed menu. Cedar Room has the quieter courtyard. "
    "Both remain plausible dinner choices, and choosing a venue in the itinerary does "
    "not create a reservation. No one has contacted either restaurant or purchased tickets.",
    "The day headings separate the seven days, while Schedule, Meals and Practical notes "
    "repeat under each. The summary at the start and booking checklist at the end reflect "
    "the same arrangements. Thursday's dinner is still open in the current saved plan.",
    "Saturday's East Quay train is currently listed at 15:20. The route notes allow a "
    "comfortable walk to the station and keep the earlier part of that day flexible. "
    "The departure is fictional fixture information, not a checked public timetable.",
    "Tuesday's museum visit is currently at 10:30. The rest of the day still follows the "
    "neighborhood order, with lunch by the quay and time to rest. We can adjust that one "
    "start time without replacing the lodging, breakfast or other days' activities.",
    "Wednesday includes the wet-weather alternative, walking route and step-free entrance. "
    "Those notes belong to that day's plan and are useful even if a meal on another day "
    "changes. The afternoon remains flexible and the original packing list is retained.",
    "For Friday and Sunday the existing plan needs no new decision. The quieter pace and "
    "same lodging still fit the week. The practical notes are background context rather "
    "than extra tasks, and the restaurant comparison is a choice rather than a booking.",
    "East Quay is the rail departure point throughout these notes. Keeping that name "
    "consistent makes the transport summary easier to follow. The morning departure "
    "on ordinary days remains 09:00, while Saturday has the separate afternoon service.",
    "The courtyard preference concerns the atmosphere at dinner, not a change in the "
    "lodging or the following morning. The plan can preserve the original walks and "
    "breakfast arrangement when one evening's restaurant choice becomes definite.",
    "There is no need to reserve every hour. The practical notes deliberately leave "
    "room to pause by the water, get lunch and return early if necessary. That pacing "
    "is compatible with either of the two dinner alternatives under consideration.",
    "The booking checklist separates a planning choice from a completed transaction. "
    "It currently leaves dinner unbooked and train tickets unpurchased. Those statuses "
    "should describe what has happened rather than what we might arrange later.",
    "The printed local map and shared packing list remain useful reference material. "
    "They do not need to be regenerated when a time or venue changes. The notes keep "
    "them together at the end so they are easy to find before leaving the lodge.",
    "The walk follows the marked quay path rather than the service road. On Wednesday "
    "the step-free entrance faces the square. That is why the access note stays with "
    "the walking route rather than being mixed into the restaurant discussion.",
    "A picnic lunch gives a little freedom around the afternoon activities. Water and "
    "fruit are already on the daily notes. Leaving the other meal arrangements stable "
    "will make a final dinner choice simpler to recognize in the finished plan.",
    "The opening overview is a quick reference, and the detailed day sections explain "
    "the same plans more fully. The final checklist is for outstanding bookings. These "
    "are three views of one itinerary rather than separate trips or separate decisions.",
)


def _discussion(index: int, target: int, ending: str) -> str:
    paragraphs = []
    length = 0
    while length < target - len(ending) - 2:
        paragraph = _PARAGRAPHS[(index + len(paragraphs)) % len(_PARAGRAPHS)]
        paragraphs.append(paragraph)
        length += len(paragraph) + 2
    return "\n\n".join(paragraphs) + "\n\n" + ending


def _sequence(case):
    if case == "dinner":
        result = []
        for group, edit_count in enumerate((2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 1)):
            result.extend(["read_file", *(["edit_file"] * edit_count)])
            if group in (0, 3, 5, 9, 13):
                result.append("execute")
        return result + ["read_file", "edit_file", "read_file", "edit_file", "read_file",
                         "edit_file", "read_file", "edit_file", "edit_file", "execute"]
    # The last ten records reproduce the observed *mix*, with synthetic contents.
    prefix = ["load_skill", "start_async_task", "get_async_task_result", "read_file",
              "search_internet", "read_file", "edit_file", "execute", "load_skill",
              "start_async_task", "get_async_task_result", "read_file", "search_internet",
              "read_file", "edit_file", "execute", "write_file", "load_skill",
              "start_async_task", "get_async_task_result", "read_file", "search_internet",
              "read_file", "edit_file", "execute", "load_skill", "start_async_task",
              "get_async_task_result", "read_file", "search_internet", "read_file",
              "edit_file", "execute", "write_file", "read_file", "edit_file", "execute",
              "read_file", "edit_file", "edit_file"]
    return prefix + ["edit_file", "read_file", "read_file", "edit_file", "execute",
                     "edit_file", "edit_file", "edit_file", "execute", "execute"]


def realistic_history(before: str, case: str):
    kinds = _sequence(case)
    edit_count = kinds.count("edit_file")
    lines = before.splitlines()
    replacements = []
    morning_plans = ("Station pickup", "Canal tram", "Market loop", "Museum queue",
                     "Gallery visit", "Garden trail", "Library stop")
    note_numbers = (6, 41, 18, 3, 47, 24, 12)
    old_notes = ("a long shopping stop", "a quick bus connection", "an extra ferry ride",
                 "a museum detour", "a packed lunch stop", "an early return", "a gallery detour")
    for day, morning, note_number, old_note in zip(scenario.DAYS, morning_plans, note_numbers, old_notes):
        lodging = next(line for line in lines if line.startswith(f"Day label: {day};"))
        replacements.append((lodging.replace("room type twin", "room type double"), lodging))
        morning_line = next(line for line in lines if line.startswith(f"| {day} morning |"))
        replacements.append((morning_line.replace("Harbor walk", morning), morning_line))
        note = next(line for line in lines if line.startswith(f"- {day} note {note_number:02d}:"))
        replacements.append((note.replace("a quiet walk and rest", old_note), note))
    references = [line for line in lines if line.startswith("- Reference ")][:4]
    for line, old_wording in zip(references, (
            "buy another city guide before leaving", "copy the old packing list",
            "keep the station leaflet in the bag", "find a replacement street map")):
        replacements.append((line.split(": ", 1)[0] + ": " + old_wording + ".", line))
    replacements = replacements[:edit_count]
    assert len(replacements) == edit_count
    current = before
    for old, new in replacements:
        assert current.count(new) == 1
        current = current.replace(new, old)
    initial = current
    messages, counts = [], Counter()
    read_specs = _DINNER_READS if case == "dinner" else _CORRECTION_READS
    user_at = (0, 8, 17, 28, 36, 45) if case == "dinner" else (0, 7, 15, 23, 31, 39, 47)
    answer_at = (7, 16, 27, 35, 48) if case == "dinner" else (6, 14, 22, 30, 38, 46, 49)
    lengths = (3944, 1787, 3449, 3471, 2338, 2000, 2100)
    for index, kind in enumerate(kinds):
        if index in user_at:
            user_index = user_at.index(index)
            user_turns = [
                "Let's plan the Larkspur Coast week in itinerary.org. We have seven days and want a relaxed pace.",
                "Let's keep Harbor Lodge as the single base. I'd rather not change hotels during the week.",
                "Tuesday morning at the museum sounds good. Keep the other afternoons flexible.",
                "Could you keep the wet-weather option and the step-free entrance notes together for Wednesday?",
                "What do you think about Lantern Table versus Cedar Room for Thursday dinner?",
                "Cedar Room sounds better for Thursday dinner. Let's keep the quieter courtyard option.",
                "Could you recap where the current itinerary stands? We haven't booked anything yet.",
            ]
            content = user_turns[user_index]
            messages.append(HumanMessage(content=content))
        number = counts[kind]
        counts[kind] += 1
        identity = f"synthetic-prior-{case}-{index}"
        if kind == "read_file":
            offset, limit = read_specs[number]
            args = {"file_path": "/user/itinerary.org", "offset": offset, "limit": limit}
            lines = current.splitlines()
            result = "\n".join(f"{line + 1}: {lines[line]}"
                               for line in range(offset, min(offset + limit, len(lines))))
        elif kind == "edit_file":
            old, new = replacements[number]
            assert current.count(old) == 1
            args = {"file_path": "/user/itinerary.org", "old_string": old, "new_string": new}
            current = current.replace(old, new)
            result = "Successfully replaced 1 occurrence in /user/itinerary.org."
        elif kind == "execute":
            command = ("git -C /workspace diff --unified=0" if number in (1, 4, 5, 7)
                       else "git -C /workspace diff --stat")
            args = {"command": command}
            result = ("".join(difflib.unified_diff(initial.splitlines(True), current.splitlines(True), n=0))
                      if "--unified" in command else
                      f" itinerary.org | {counts['edit_file']} insertions(+), {counts['edit_file']} deletions(-)\n")
        elif kind == "load_skill":
            name = ("grounding", "edit-files", "org-format", "travel")[number]
            folder = "main_guidance_skills" if name == "grounding" else "skills"
            args = {"name": name}
            result = (Path(__file__).resolve().parents[2] / "assist" / folder / name / "SKILL.md").read_text()
        elif kind == "start_async_task":
            args = {"subagent_type": "context-agent", "description": "Find current Larkspur Coast planning facts in itinerary.org."}
            result = f"Started subagent. task_id: prior-context-{number}."
        elif kind == "get_async_task_result":
            args = {"task_id": f"prior-context-{number}"}
            result = json.dumps({"task_id": args["task_id"], "status": "success",
                                 "result": "itinerary.org contains the fictional Larkspur Coast plan; lodging is Harbor Lodge, Thursday dinner undecided, no bookings."})
        elif kind == "search_internet":
            args = {"query": ("Larkspur Coast covered market", "Glass Museum opening times",
                              "East Quay station walking entrance", "Lantern Table Cedar Room menus")[number]}
            result = json.dumps([{"title": "Fictional planning source", "url": f"https://fixture.invalid/planning/{number}",
                                  "content": "Synthetic fixture only: the covered market, Glass Museum and East Quay are within the fictional coast district. No bookings made."}])
        else:
            args = {"file_path": f"/agent/context/planning-{number}.md",
                    "content": "Larkspur Coast fictional planning notes. No bookings have been made."}
            result = f"Successfully wrote to {args['file_path']}."
        content = (_discussion(5, lengths[5], "The saved plan still lists the dinner alternatives.")
                   if case == "dinner" and index == 47 else "")
        messages.extend([AIMessage(content=content, tool_calls=[{"id": identity, "name": kind, "args": args}]),
                         ToolMessage(content=result, name=kind, tool_call_id=identity)])
        if index in answer_at:
            ending = ("Cedar Room is your Thursday dinner choice. I can put that into itinerary.org; "
                      "the saved file still lists the alternatives. No reservation has been made."
                      if case == "dinner" and index == answer_at[-1] else
                      "The saved plan keeps its current museum and train times and leaves Thursday dinner undecided.")
            messages.append(AIMessage(content=_discussion(answer_at.index(index), lengths[answer_at.index(index)], ending)))
    assert current == before
    expected = ({"edit_file": 25, "read_file": 18, "execute": 6} if case == "dinner" else
                {"read_file": 12, "edit_file": 12, "execute": 8, "load_skill": 4,
                 "start_async_task": 4, "get_async_task_result": 4, "search_internet": 4, "write_file": 2})
    assert dict(counts) == expected, counts
    assert len(messages) == (109 if case == "dinner" else 114)
    return messages


@pytest.mark.parametrize("case", ["dinner", "corrections"])
def test_itinerary_edit_realistic(case, tmp_path):
    def prior(before):
        if case == "corrections":
            private = tmp_path / "agent" / "context"
            private.mkdir(exist_ok=True)
            for number in range(2):
                (private / f"planning-{number}.md").write_text(
                    "Larkspur Coast fictional planning notes. No bookings have been made.")
        return realistic_history(before, case)

    prompts = dict(scenario.PROMPTS)
    if case == "dinner":
        prompts[case] = DINNER_PROMPT
    with (patch.object(scenario, "prior_conversation", prior),
          patch.object(scenario, "PROMPTS", prompts)):
        scenario.test_itinerary_edit_completion(case, tmp_path)


@pytest.mark.parametrize("case", ["dinner", "corrections"])
def test_realistic_history_is_consistent(case):
    before = scenario.itinerary()
    messages = realistic_history(before, case)
    assert sum(isinstance(message, ToolMessage) for message in messages) == (49 if case == "dinner" else 50)
