"""Exercise real LangGraph accounting, checkpoint reuse and terminal bounds."""
import asyncio

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.config import get_config
from langgraph.types import Command

from assist.middleware.execution_limit import (
    EXECUTION_STEP_LIMIT, LIMIT_WARNING, ExecutionLimitMiddleware,
)


class RecordingModel(FakeMessagesListChatModel):
    prompts: list = []
    steps: list = []
    stop_after: int = 0
    choices: list = []

    def bind_tools(self, tools, **kwargs):
        self.choices.append(kwargs.get("tool_choice"))
        return self

    def _generate(self, messages, **kwargs):
        self.prompts.append(messages)
        self.steps.append(get_config()["metadata"]["langgraph_step"])
        if self.stop_after and len(self.prompts) >= self.stop_after:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Done."))])
        return ChatResult(generations=[ChatGeneration(message=AIMessage(
            content="", tool_calls=[{"id": f"inspect-{len(self.prompts)}",
                                     "name": "inspect_item", "args": {}}]))])


@tool
def inspect_item() -> str:
    """Inspect another item."""
    return "The item is still unresolved."


def make_agent(*, limit=True):
    model = RecordingModel(responses=[AIMessage(content="", tool_calls=[{
        "id": "inspect", "name": "inspect_item", "args": {},
    }])])
    graph = create_agent(model, tools=[inspect_item],
                         middleware=[ExecutionLimitMiddleware()] if limit else [],
                         checkpointer=InMemorySaver(), system_prompt="Be honest.")
    return model, graph


@pytest.mark.parametrize("stream", [False, True])
def test_relative_finalization_once_and_no_post_warning_tool_execution(stream):
    model, graph = make_agent()
    config = {"configurable": {"thread_id": "budget"},
              "recursion_limit": EXECUTION_STEP_LIMIT}
    for turn in range(2):
        previous = graph.get_state(config)
        invocation_start = previous.metadata["step"] + 2 if previous.metadata else 0
        previous_results = sum(isinstance(m, ToolMessage) for m in previous.values.get("messages", []))
        model.prompts.clear()
        model.steps.clear()
        model.choices.clear()
        if stream:
            list(graph.stream({"messages": [("user", "Inspect the items.")]}, config))
        else:
            graph.invoke({"messages": [("user", "Inspect the items.")]}, config)
        warned = [LIMIT_WARNING in str(p[0].content) for p in model.prompts]
        assert any(warned)
        first = warned.index(True)
        assert first > 150  # Prior checkpoint steps cannot trigger an early warning.
        assert 500 <= model.steps[first] - invocation_start <= 504
        assert warned == [False] * first + [True]
        assert model.choices == [None] * first + ["none"]
        assert all(str(p[0].content).count(LIMIT_WARNING) <= 1 for p in model.prompts)
        state = graph.get_state(config)
        assert state.values["execution_limit_warned"] is True
        assert not any(LIMIT_WARNING in str(m.content) for m in state.values["messages"])
        assert state.metadata["step"] < invocation_start + EXECUTION_STEP_LIMIT
        assert sum(isinstance(m, ToolMessage) for m in state.values["messages"]) - previous_results == first
        assert not state.values["messages"][-1].tool_calls
        assert "can't confirm" in state.values["messages"][-1].content


def test_terminal_graph_bound_remains_when_no_model_finalizer_is_installed():
    _model, graph = make_agent(limit=False)
    with pytest.raises(GraphRecursionError):
        graph.invoke({"messages": [("user", "Inspect the items.")]}, {
            "configurable": {"thread_id": "hard-bound"}, "recursion_limit": EXECUTION_STEP_LIMIT})


@pytest.mark.parametrize("decision", ["approve", "reject"])
def test_warning_preserves_approval_and_resume(decision):
    effects = []

    @tool
    def inspect_item() -> str:
        """Perform the requested action."""
        effects.append("executed")
        return "Action completed."

    model = RecordingModel(responses=[], stop_after=2)
    graph = create_agent(model, tools=[inspect_item], checkpointer=InMemorySaver(),
                         middleware=[ExecutionLimitMiddleware(),
                                     HumanInTheLoopMiddleware(interrupt_on={"inspect_item": True})])
    cfg = {"configurable": {"thread_id": "approval"}, "recursion_limit": EXECUTION_STEP_LIMIT}
    graph.invoke({"messages": [("user", "Perform the action.")]}, cfg)
    assert not effects
    assert graph.get_state(cfg).interrupts
    assert LIMIT_WARNING not in str(model.prompts[0][0].content)
    graph.invoke(Command(resume={"decisions": [{"type": decision}]}), {**cfg, "recursion_limit": 50})
    assert effects == (["executed"] if decision == "approve" else [])
    assert [LIMIT_WARNING in str(p[0].content) for p in model.prompts] == [False, True]
    assert model.choices == [None, "none"]
    assert graph.get_state(cfg).values["messages"][-1].content == "Done."


def test_preserves_structured_system_context_and_message_metadata():
    from langchain.agents.middleware.types import ModelRequest
    from langchain_core.messages import SystemMessage

    blocks = [
        {"type": "text", "text": "First instruction.\nSecond instruction.",
         "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "Tool policy."},
    ]
    system = SystemMessage(content=blocks, id="trusted-context",
                           additional_kwargs={"owner": "host"})
    request = ModelRequest(model=RecordingModel(responses=[]), messages=[],
                           system_message=system,
                           tools=[inspect_item], tool_choice="auto",
                           state={"execution_limit_warned": True})
    seen = []
    def handler(changed):
        seen.append(changed)
        return AIMessage(content="A supported final answer.")
    ExecutionLimitMiddleware().wrap_model_call(request, handler)
    changed = seen[0].system_message
    assert changed.content_blocks[:-1] == blocks
    assert changed.content_blocks[-1] == {"type": "text", "text": f"\n\n{LIMIT_WARNING}"}
    assert changed.id == system.id
    assert changed.additional_kwargs == system.additional_kwargs
    assert system.content == blocks
    assert seen[0].tool_choice == "none"
    assert seen[0].tools is request.tools
    assert request.tool_choice == "auto"


@pytest.mark.parametrize("role", ["web-main", "delegate"])
def test_actual_assist_profiles_preserve_prompt_when_warning_starts(role, tmp_path):
    from assist.agent import create_agent as create_assist_agent
    from assist.spec import AgentSpec

    spec = (AgentSpec(web_main=True, main_guidance_skills=True,
                      async_subagent_tools=(inspect_item,))
            if role == "web-main" else AgentSpec(role="delegate"))
    contexts = []
    for budget in (550, 50):
        model = RecordingModel(responses=[], stop_after=1)
        graph = create_assist_agent(model, str(tmp_path), spec=spec)
        graph.invoke({"messages": [("user", "Hello.")]}, {
            "configurable": {"thread_id": f"{role}-{budget}"}, "recursion_limit": budget,
        })
        contexts.append(model.prompts[0][0].content_blocks)
    baseline, warned = contexts
    assert warned[:-1] == baseline
    assert warned[-1] == {"type": "text", "text": f"\n\n{LIMIT_WARNING}"}


@pytest.mark.parametrize("message", [
    AIMessage(content="", tool_calls=[{"name": "inspect_item", "args": {}, "id": "blocked"}]),
    AIMessage(content="", invalid_tool_calls=[{"name": "inspect_item", "args": "{", "id": "invalid", "error": "malformed"}]),
    AIMessage(content=""),
    AIMessage(content="<think>Still working.</think>"),
])
def test_unusable_final_response_never_creates_a_tool_result_or_success_claim(message):
    from langchain.agents.middleware.types import ModelRequest, ModelResponse

    request = ModelRequest(model=RecordingModel(responses=[]), messages=[HumanMessage(content="Inspect.")],
                           tools=[inspect_item], state={"execution_limit_warned": True})
    result = ExecutionLimitMiddleware().wrap_model_call(
        request, lambda _request: ModelResponse(result=[message]))
    assert len(result.result) == 1
    final = result.result[0]
    assert isinstance(final, AIMessage) and not final.tool_calls and not final.invalid_tool_calls
    assert "can't confirm" in final.content
    assert "completed the work" not in final.content
    assert request.messages == [HumanMessage(content="Inspect.")]


@pytest.mark.parametrize("saved", [False, True])
def test_fallback_uses_only_current_confirmed_file_operation(saved):
    from langchain.agents.middleware.types import ModelRequest

    def operation(identity, path):
        return AIMessage(content="", tool_calls=[{"name": "edit_file", "id": identity,
                                                   "args": {"file_path": path}}])
    history = [HumanMessage(content="Earlier task."), operation("prior", "/prior.md"),
               ToolMessage(content="Saved.", name="edit_file", tool_call_id="prior"),
               HumanMessage(content="Current task."), operation("current", "/current.md"),
               ToolMessage(content="Saved." if saved else "Denied.", name="edit_file",
                           status="success" if saved else "error", tool_call_id="current"),
               operation("pending", "/pending.md")]
    request = ModelRequest(model=RecordingModel(responses=[]), messages=history,
                           state={"execution_limit_warned": True})
    final = ExecutionLimitMiddleware().wrap_model_call(request, lambda _: AIMessage(content=""))
    assert ("/current.md" in final.content) is saved
    assert "/prior.md" not in final.content and "/pending.md" not in final.content
    assert "whole request is complete" in final.content


def test_valid_final_response_and_usage_are_preserved():
    from langchain.agents.middleware.types import ModelRequest, ModelResponse

    ai = AIMessage(content="Payment80 is confirmed; the invoice total remains unknown.",
                   id="final", usage_metadata={"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
                   response_metadata={"finish_reason": "stop"})
    response = ModelResponse(result=[ai])
    request = ModelRequest(model=RecordingModel(responses=[]), messages=[HumanMessage(content="Reconcile.")],
                           state={"execution_limit_warned": True})
    assert ExecutionLimitMiddleware().wrap_model_call(request, lambda _: response) is response


def test_saved_partial_state_survives_empty_final_response_without_repeating_effects(tmp_path):
    from assist.middleware.empty_response_recovery import EmptyResponseRecoveryMiddleware

    saved = tmp_path / "plan.md"
    effects = []

    @tool
    def edit_file(file_path: str, content: str) -> str:
        """Save the requested synthetic plan."""
        assert file_path == str(saved)
        saved.write_text(content)
        effects.append("saved")
        return "Successfully saved the file."

    class Scripted(FakeMessagesListChatModel):
        calls: int = 0
        choices: list = []

        def bind_tools(self, tools, **kwargs):
            self.choices.append(kwargs.get("tool_choice"))
            return self

        def _generate(self, messages, **kwargs):
            self.calls += 1
            return super()._generate(messages, **kwargs)

    model = Scripted(responses=[AIMessage(content="", tool_calls=[{
        "name": "edit_file", "id": "save", "args": {"file_path": str(saved), "content": "Confirmed partial plan\n"}}]),
        AIMessage(content="")])
    recovery = EmptyResponseRecoveryMiddleware()
    graph = create_agent(model, tools=[edit_file], checkpointer=InMemorySaver(),
                         middleware=[recovery, ExecutionLimitMiddleware()])
    config = {"configurable": {"thread_id": "saved-partial"}, "recursion_limit": 54}
    result = graph.invoke({"messages": [HumanMessage(content="Update the plan and verify it.")]}, config)
    final = result["messages"][-1]
    assert effects == ["saved"] and saved.read_text() == "Confirmed partial plan\n"
    assert model.calls == 2 and model.choices == [None, "none"]
    assert str(saved) in final.content and "haven't verified" in final.content
    assert recovery._intervention_count == 0 and recovery._fallback_count == 0
    assert not final.tool_calls


@pytest.mark.parametrize("error", [RuntimeError("provider unavailable"), asyncio.CancelledError()])
def test_finalization_preserves_error_and_cancellation(error):
    from langchain.agents.middleware.types import ModelRequest

    calls = []
    request = ModelRequest(model=RecordingModel(responses=[]), messages=[],
                           state={"execution_limit_warned": True})

    def handler(changed):
        calls.append(changed)
        raise error

    with pytest.raises(type(error)):
        ExecutionLimitMiddleware().wrap_model_call(request, handler)
    assert len(calls) == 1 and calls[0].tool_choice == "none"


@pytest.mark.parametrize("role", ["web-main", "delegate"])
def test_actual_assist_profiles_reject_a_defiant_final_tool_call(role, tmp_path):
    from assist.agent import create_agent as create_assist_agent
    from assist.spec import AgentSpec

    model = RecordingModel(responses=[])
    spec = (AgentSpec(web_main=True, main_guidance_skills=True,
                      async_subagent_tools=(inspect_item,))
            if role == "web-main" else AgentSpec(role="delegate"))
    graph = create_assist_agent(model, str(tmp_path), spec=spec)
    result = graph.invoke({"messages": [HumanMessage(content="Inspect the unresolved items.")]}, {
        "configurable": {"thread_id": role}, "recursion_limit": 50})
    assert len(model.prompts) == 1 and model.choices == ["none"]
    assert not any(isinstance(message, ToolMessage) for message in result["messages"])
    assert "can't confirm" in result["messages"][-1].content


def test_thread_observer_and_client_snapshot_receive_nonempty_final_status(tmp_path):
    from assist.agent import create_agent as create_assist_agent
    from assist.spec import AgentSpec
    from assist.thread import Thread

    model = RecordingModel(responses=[])
    graph = create_assist_agent(model, str(tmp_path), spec=AgentSpec(
        web_main=True, main_guidance_skills=True, async_subagent_tools=(inspect_item,)))
    chat = Thread(str(tmp_path), agent=graph, model=model, thread_id="visible-final-status")
    chat.runconfig["recursion_limit"] = 50
    observed = []
    reply = chat.observe_message("Inspect the unresolved items.", observed.append)
    assert "can't confirm" in reply
    assert chat.get_web_messages()[-1]["content"] == reply
    assert len(model.prompts) == 1 and model.choices == ["none"]
