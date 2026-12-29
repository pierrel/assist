"""Exercise real LangGraph accounting, checkpoint reuse and two-stage warnings."""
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
    EXECUTION_STEP_LIMIT, LIMIT_WARNING, WRAP_UP_WARNING, WRAP_UP_STEPS, ExecutionLimitMiddleware,
)


class RecordingModel(FakeMessagesListChatModel):
    prompts: list = []
    steps: list = []
    stop_after: int = 0

    def bind_tools(self, tools, **kwargs):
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


def make_agent():
    model = RecordingModel(responses=[AIMessage(content="", tool_calls=[{
        "id": "inspect", "name": "inspect_item", "args": {},
    }])])
    graph = create_agent(model, tools=[inspect_item],
                         middleware=[ExecutionLimitMiddleware()],
                         checkpointer=InMemorySaver(), system_prompt="Be honest.")
    return model, graph


@pytest.mark.parametrize("stream", [False, True])
def test_relative_two_stage_warnings_continue_to_hard_cap(stream):
    model, graph = make_agent()
    config = {"configurable": {"thread_id": "budget"}, "recursion_limit": EXECUTION_STEP_LIMIT}
    assert EXECUTION_STEP_LIMIT == 550
    for turn in range(2):
        previous = graph.get_state(config)
        start = previous.metadata["step"] + 2 if previous.metadata else 0
        model.prompts.clear(); model.steps.clear()
        with pytest.raises(GraphRecursionError):
            if stream:
                list(graph.stream({"messages": [("user", "Inspect the items.")]}, config))
            else:
                graph.invoke({"messages": [("user", "Inspect the items.")]}, config)
        early = [LIMIT_WARNING in str(p[0].content) for p in model.prompts]
        late = [WRAP_UP_WARNING in str(p[0].content) for p in model.prompts]
        first = early.index(True)
        assert first > 150 and 500 <= model.steps[first] - start <= 504
        final = late.index(True)
        assert 525 <= model.steps[final] - start <= 529
        assert not any(early[final:]) and all(late[final:])
        assert len(model.prompts) > final + 1  # No execution bypass after the urgent warning.
        state = graph.get_state(config)
        assert state.values["messages"][-1].type == "tool"
        assert not any(LIMIT_WARNING in str(m.content) or WRAP_UP_WARNING in str(m.content)
                       for m in state.values["messages"])


def test_hard_cap_remains_without_limit_middleware():
    model, _graph = make_agent()
    graph = create_agent(model, tools=[inspect_item])
    with pytest.raises(GraphRecursionError):
        graph.invoke({"messages": [("user", "Inspect.")]}, {"recursion_limit": EXECUTION_STEP_LIMIT})


@pytest.mark.parametrize("decision", ["approve", "reject"])
@pytest.mark.parametrize("budget", [50, 25])
def test_warning_preserves_approval_and_resume(decision, budget):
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
    cfg = {"configurable": {"thread_id": "approval"}, "recursion_limit": budget}
    graph.invoke({"messages": [("user", "Perform the action.")]}, cfg)
    assert not effects
    assert graph.get_state(cfg).interrupts
    graph.invoke(Command(resume={"decisions": [{"type": decision}]}), cfg)
    assert effects == (["executed"] if decision == "approve" else [])
    warning = LIMIT_WARNING if budget == 50 else WRAP_UP_WARNING
    assert all(str(p[0].content).count(warning) == 1 for p in model.prompts)
    assert graph.get_state(cfg).values["messages"][-1].content == "Done."


@pytest.mark.parametrize("remaining,warning", [(50, LIMIT_WARNING), (25, WRAP_UP_WARNING)])
def test_preserves_structured_system_context_and_message_metadata(remaining,warning):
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
                           state={"execution_limit_warned": True, "remaining_steps": remaining})
    seen = []
    ExecutionLimitMiddleware().wrap_model_call(request, lambda changed: seen.append(changed))
    changed = seen[0].system_message
    assert changed.content_blocks[:-1] == blocks
    assert changed.content_blocks[-1] == {"type": "text", "text": f"\n\n{warning}"}
    assert changed.id == system.id
    assert changed.additional_kwargs == system.additional_kwargs
    assert system.content == blocks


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


@pytest.mark.parametrize("role", ["web-main", "delegate"])
def test_actual_profiles_model_answers_after_urgent_warning(role, tmp_path, monkeypatch):
    import assist.agent as module
    from assist.spec import AgentSpec
    remaining = []
    class Observe(ExecutionLimitMiddleware):
        def wrap_model_call(self, request, handler):
            remaining.append(request.state["remaining_steps"])
            return super().wrap_model_call(request, handler)
    class Finish(RecordingModel):
        def _generate(self, messages, **kwargs):
            if WRAP_UP_WARNING in str(messages[0].content):
                self.prompts.append(messages)
                return ChatResult(generations=[ChatGeneration(message=AIMessage(
                    content="I inspected several items; the rest are unfinished. No blocker was identified."))])
            self.prompts.append(messages)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="",tool_calls=[{
                "id":"read-"+str(len(self.prompts)),"name":"read_file",
                "args":{"file_path":"/user/item-"+str(len(self.prompts))+".md"}}]))])
    for n in range(1, 61):
        (tmp_path/f"item-{n}.md").write_text(f"Synthetic item {n}.\n")
    monkeypatch.setattr(module, "ExecutionLimitMiddleware", Observe)
    model = Finish(responses=[])
    spec = (AgentSpec(web_main=True, main_guidance_skills=True, async_subagent_tools=(inspect_item,))
            if role == "web-main" else AgentSpec(role="delegate"))
    graph = module.create_agent(model, str(tmp_path), spec=spec)
    result = graph.invoke({"messages": [HumanMessage(content="Inspect the items.")]}, {
        "configurable": {"thread_id": role}, "recursion_limit": 550})
    assert any(LIMIT_WARNING in str(p[0].content) for p in model.prompts)
    assert WRAP_UP_WARNING in str(model.prompts[-1][0].content)
    assert remaining[-1] <= WRAP_UP_STEPS
    assert result["messages"][-1].content.startswith("I inspected several items;")
    assert len(model.prompts) == len(remaining)
    assert sum(isinstance(m, ToolMessage) for m in result["messages"]) == len(model.prompts)-1


@pytest.mark.parametrize("error", [False, True])
def test_late_file_results_preserved_with_model_written_streamed_answer(tmp_path, error):
    from assist.thread import Thread
    from langchain_core.tools import ToolException
    path=tmp_path/"saved.md"; path.write_text("original\n"); effects=[]
    @tool
    def edit_file(file_path: str) -> str:
        """Save this synthetic file."""
        assert file_path == str(path)
        if error: raise ToolException("Write denied; original unchanged.")
        effects.append("saved"); path.write_text("confirmed partial\n"); return "Saved."
    edit_file.handle_tool_error=True
    answer = "The write was denied; the requested update is unfinished." if error else "I saved a partial update; verification is unfinished."
    class Editing(RecordingModel):
        def _generate(self, messages, **kwargs):
            self.prompts.append(messages)
            if WRAP_UP_WARNING in str(messages[0].content):
                message=AIMessage(content=answer)
            else:
                message=AIMessage(content="", tool_calls=[{"id":"save-"+str(len(self.prompts)),"name":"edit_file","args":{"file_path":str(path)}}])
            return ChatResult(generations=[ChatGeneration(message=message)])
    model=Editing(responses=[])
    graph=create_agent(model, tools=[edit_file], middleware=[ExecutionLimitMiddleware()], checkpointer=InMemorySaver())
    chat=Thread(str(tmp_path/"thread"),agent=graph,model=model,thread_id="stream")
    chat.runconfig["recursion_limit"]=54; observed=[]
    reply=chat.observe_message("Update the plan and verify it.",observed.append)
    assert reply==answer and reply in "".join(observed)
    assert chat.get_web_messages()[-1]["content"]==answer
    assert path.read_text()==("original\n" if error else "confirmed partial\n")
    assert len(effects)==(0 if error else len(model.prompts)-1)
    assert sum(isinstance(m, HumanMessage) for m in chat.get_raw_messages())==1
    assert WRAP_UP_WARNING in str(model.prompts[-1][0].content)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_late_warning_does_not_bypass_normal_compaction(asynchronous):
    import asyncio
    from unittest.mock import Mock
    from langchain.agents.middleware.types import ModelRequest
    from assist.middleware.summarization import BoundedSummarizationMiddleware
    summary=BoundedSummarizationMiddleware(RecordingModel(responses=[]),Mock())
    def fail(_request): raise ValueError("ordinary compaction failure")
    summary._effective_request=fail
    request=ModelRequest(model=RecordingModel(responses=[]),messages=[HumanMessage(content="Current work.")],state={"execution_limit_warned":True,"remaining_steps":25})
    with pytest.raises(ValueError,match="ordinary compaction failure"):
        if asynchronous:
            async def handler(_request): pytest.fail("Compaction failure was bypassed")
            asyncio.run(summary.awrap_model_call(request,handler))
        else:
            summary.wrap_model_call(request,lambda _:pytest.fail("Compaction failure was bypassed"))
