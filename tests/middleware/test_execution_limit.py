"""Exercise real LangGraph accounting, checkpoint reuse and terminal bounds."""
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
    EXECUTION_STEP_LIMIT, LIMIT_WARNING, TERMINAL_STEPS, ExecutionLimitMiddleware,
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
def test_relative_warning_then_terminal_status_with_headroom(stream):
    model, graph = make_agent()
    config = {"configurable": {"thread_id": "budget"}, "recursion_limit": EXECUTION_STEP_LIMIT}
    for turn in range(2):
        previous = graph.get_state(config)
        start = previous.metadata["step"] + 2 if previous.metadata else 0
        model.prompts.clear(); model.steps.clear()
        if stream:
            list(graph.stream({"messages": [("user", "Inspect the items.")]}, config))
        else:
            graph.invoke({"messages": [("user", "Inspect the items.")]}, config)
        warned = [LIMIT_WARNING in str(p[0].content) for p in model.prompts]
        first = warned.index(True)
        assert first > 150 and 500 <= model.steps[first] - start <= 504
        assert warned == [False]*first + [True]*(len(warned)-first)
        state = graph.get_state(config)
        assert "can't confirm" in state.values["messages"][-1].content
        assert state.metadata["step"] < start + EXECUTION_STEP_LIMIT
        assert not any(LIMIT_WARNING in str(m.content) for m in state.values["messages"])
        print("minimal headroom", start + EXECUTION_STEP_LIMIT - state.metadata["step"])


def test_hard_cap_remains_without_limit_middleware():
    model, _graph = make_agent()
    graph = create_agent(model, tools=[inspect_item])
    with pytest.raises(GraphRecursionError):
        graph.invoke({"messages": [("user", "Inspect.")]}, {"recursion_limit": EXECUTION_STEP_LIMIT})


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
    cfg = {"configurable": {"thread_id": "approval"}, "recursion_limit": 50}
    graph.invoke({"messages": [("user", "Perform the action.")]}, cfg)
    assert not effects
    assert graph.get_state(cfg).interrupts
    graph.invoke(Command(resume={"decisions": [{"type": decision}]}), cfg)
    assert effects == (["executed"] if decision == "approve" else [])
    assert all(str(p[0].content).count(LIMIT_WARNING) == 1 for p in model.prompts)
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
                           state={"execution_limit_warned": True, "remaining_steps": 50})
    seen = []
    ExecutionLimitMiddleware().wrap_model_call(request, lambda changed: seen.append(changed))
    changed = seen[0].system_message
    assert changed.content_blocks[:-1] == blocks
    assert changed.content_blocks[-1] == {"type": "text", "text": f"\n\n{LIMIT_WARNING}"}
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


@pytest.mark.parametrize('saved', [False,True])
def test_terminal_uses_current_confirmed_evidence_only_without_model(saved):
    from langchain.agents.middleware.types import ModelRequest
    def call(identity,path):
        return AIMessage(content='',tool_calls=[{'name':'edit_file','id':identity,'args':{'file_path':path}}])
    history=[HumanMessage(content='Earlier.'),call('prior','/prior.md'),ToolMessage(content='Saved.',tool_call_id='prior'),HumanMessage(content='Current.'),call('current','/current.md'),ToolMessage(content='Saved.' if saved else 'Denied.',status='success' if saved else 'error',tool_call_id='current'),call('pending','/pending.md')]
    request=ModelRequest(model=RecordingModel(responses=[]),messages=history,state={'execution_limit_warned':True,'remaining_steps':TERMINAL_STEPS})
    def forbidden(_request):raise AssertionError('No terminal model call')
    final=ExecutionLimitMiddleware().wrap_model_call(request,forbidden).result[0]
    assert ('/current.md'in final.content)==saved
    assert '/prior.md'not in final.content and '/pending.md'not in final.content
    assert 'whole request is complete'in final.content and not final.tool_calls


@pytest.mark.parametrize('human', [False,True])
def test_pending_or_unbounded_history_is_not_confirmed(human):
    from langchain.agents.middleware.types import ModelRequest
    history=([HumanMessage(content='Current.')] if human else [])+[AIMessage(content='',tool_calls=[{'name':'edit_file','id':'pending','args':{'file_path':'/pending.md'}}])]
    request=ModelRequest(model=RecordingModel(responses=[]),messages=history,state={'execution_limit_warned':True,'remaining_steps':TERMINAL_STEPS})
    final=ExecutionLimitMiddleware().wrap_model_call(request,lambda _:pytest.fail('model called')).result[0]
    assert '/pending.md'not in final.content and "can't confirm"in final.content


@pytest.mark.parametrize('role', ['web-main','delegate'])
def test_actual_profile_terminal_headroom_after_live_warning(role,tmp_path,monkeypatch):
    import assist.agent as module
    from assist.spec import AgentSpec
    remaining=[]
    class Observe(ExecutionLimitMiddleware):
        def wrap_model_call(self,request,handler):
            remaining.append(request.state['remaining_steps'])
            return super().wrap_model_call(request,handler)
    monkeypatch.setattr(module,'ExecutionLimitMiddleware',Observe)
    model=RecordingModel(responses=[])
    spec=(AgentSpec(web_main=True,main_guidance_skills=True,async_subagent_tools=(inspect_item,)) if role=='web-main' else AgentSpec(role='delegate'))
    graph=module.create_agent(model,str(tmp_path),spec=spec)
    cfg={'configurable':{'thread_id':role},'recursion_limit':50}
    state=graph.invoke({'messages':[HumanMessage(content='Inspect the items.')]},cfg)
    assert model.prompts and all(LIMIT_WARNING in str(p[0].content) for p in model.prompts)
    assert remaining[0]>TERMINAL_STEPS and remaining[-1]<=TERMINAL_STEPS
    assert 'stopped near'in state['messages'][-1].content
    checkpoint=graph.get_state(cfg)
    assert checkpoint.metadata['step']<50
    print(role,'terminal remaining',remaining[-1],'end headroom',50-checkpoint.metadata['step'])


@pytest.mark.parametrize('error', [False,True])
def test_late_file_results_and_streamed_terminal_history(tmp_path,error):
    from assist.thread import Thread
    from langchain_core.tools import ToolException
    path=tmp_path/'saved.md';path.write_text('original\n');effects=[]
    @tool
    def edit_file(file_path:str)->str:
        """Save this synthetic file."""
        assert file_path==str(path)
        if error:raise ToolException('Write denied; original unchanged.')
        effects.append('saved');path.write_text('confirmed partial\n');return 'Saved.'
    edit_file.handle_tool_error=True
    class Editing(RecordingModel):
        def _generate(self,messages,**kwargs):
            self.prompts.append(messages)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content='',tool_calls=[{'id':'save-'+str(len(self.prompts)),'name':'edit_file','args':{'file_path':str(path)}}]))])
    model=Editing(responses=[])
    graph=create_agent(model,tools=[edit_file],middleware=[ExecutionLimitMiddleware()],checkpointer=InMemorySaver())
    chat=Thread(str(tmp_path/'thread'),agent=graph,model=model,thread_id='stream')
    chat.runconfig['recursion_limit']=54;observed=[]
    reply=chat.observe_message('Update the plan and verify it.',observed.append)
    assert any(LIMIT_WARNING in str(p[0].content) for p in model.prompts)
    assert ('A file operation completed'in reply)==(not error)
    assert path.read_text()==('original\n'if error else 'confirmed partial\n')
    assert len(effects)==(0 if error else len(model.prompts))
    assert chat.get_web_messages()[-1]['content']==reply and reply in ''.join(observed)
    assert sum(isinstance(m,HumanMessage) for m in chat.get_raw_messages())==1
    assert not any(LIMIT_WARNING in str(m.content) for m in chat.get_raw_messages())


@pytest.mark.parametrize('decision',['approve','reject'])
def test_pending_approval_then_terminal_cites_only_actual_effect(tmp_path,decision):
    effects=[]
    @tool
    def inspect_item()->str:
        """Perform an approved synthetic action."""
        effects.append('done');return 'Action completed.'
    model=RecordingModel(responses=[])
    graph=create_agent(model,tools=[inspect_item],middleware=[ExecutionLimitMiddleware(),HumanInTheLoopMiddleware(interrupt_on={'inspect_item':True})],checkpointer=InMemorySaver())
    cfg={'configurable':{'thread_id':'approval-terminal'},'recursion_limit':50}
    graph.invoke({'messages':[HumanMessage(content='Perform the action.')]},cfg)
    assert graph.get_state(cfg).interrupts and not effects
    result=graph.invoke(Command(resume={'decisions':[{'type':decision}]}),{**cfg,'recursion_limit':25})
    assert effects==(['done'] if decision=='approve'else [])
    assert len(model.prompts)==1 and "can't confirm"in result['messages'][-1].content


@pytest.mark.parametrize('role',['web-main','delegate'])
def test_actual_profile_late_file_success_is_retained_at_cutoff(role,tmp_path):
    from assist.agent import create_agent as create_assist_agent
    from assist.spec import AgentSpec
    path=tmp_path/'late.md';path.write_text('step:0\n')
    class Editing(RecordingModel):
        def _generate(self,messages,**kwargs):
            self.prompts.append(messages);n=len(self.prompts)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content='',tool_calls=[{'id':'late-'+str(n),'name':'edit_file','args':{'file_path':'/user/late.md','old_string':'step:'+str(n-1),'new_string':'step:'+str(n)}}]))])
    model=Editing(responses=[])
    spec=AgentSpec(web_main=True,main_guidance_skills=True,async_subagent_tools=(inspect_item,)) if role=='web-main' else AgentSpec(role='delegate')
    graph=create_assist_agent(model,str(tmp_path),spec=spec)
    cfg={'configurable':{'thread_id':role+'-late'},'recursion_limit':50}
    result=graph.invoke({'messages':[HumanMessage(content='Update this file and verify it.')]},cfg)
    assert model.prompts and path.read_text()=='step:'+str(len(model.prompts))+'\n'
    assert '/user/late.md'in result['messages'][-1].content
    tool_results=[m for m in result['messages'] if isinstance(m,ToolMessage)]
    assert len(tool_results)==len(model.prompts) and all(m.status=='success' for m in tool_results)
    assert any(LIMIT_WARNING in str(p[0].content) for p in model.prompts)
    print(role,'late saved edits',len(tool_results),'end headroom',50-graph.get_state(cfg).metadata['step'])


@pytest.mark.parametrize('role',['web-main','delegate'])
def test_terminal_bypasses_forced_compaction_and_summary_failure(role,tmp_path,monkeypatch):
    import assist.agent as module
    from assist.spec import AgentSpec
    summaries=[]
    class Forced(module.BoundedSummarizationMiddleware):
        def _effective_request(self,request):return list(request.messages),True
        def _cutoff(self,messages,force):return 1
        def _create_summary(self,messages):
            summaries.append(True);raise ValueError('forced summary failure')
    monkeypatch.setattr(module,'BoundedSummarizationMiddleware',Forced)
    model=RecordingModel(responses=[],stop_after=1)
    spec=AgentSpec(web_main=True,main_guidance_skills=True,async_subagent_tools=(inspect_item,)) if role=='web-main' else AgentSpec(role='delegate')
    graph=module.create_agent(model,str(tmp_path),spec=spec)
    messages=[HumanMessage(content='Update my file.'),AIMessage(content='',tool_calls=[{'name':'edit_file','id':'saved','args':{'file_path':'/user/saved.md'}}]),ToolMessage(content='Saved.',name='edit_file',tool_call_id='saved')]
    result=graph.invoke({'messages':messages},{'configurable':{'thread_id':role+'-compact'},'recursion_limit':25})
    assert not summaries and not model.prompts
    assert '/user/saved.md'in result['messages'][-1].content
    assert result['messages'][:3]==messages
    with pytest.raises(ValueError,match='forced summary failure'):
        graph.invoke({'messages':messages},{'configurable':{'thread_id':role+'-ordinary'},'recursion_limit':100})
    assert summaries==[True]


@pytest.mark.parametrize('asynchronous',[False,True])
def test_terminal_summary_bypass_preserves_original_request_sync_and_async(asynchronous):
    import asyncio
    from unittest.mock import Mock
    from langchain.agents.middleware.types import ModelRequest
    from assist.middleware.summarization import BoundedSummarizationMiddleware
    model=RecordingModel(responses=[])
    summary=BoundedSummarizationMiddleware(model,Mock())
    summary._effective_request=lambda _request:pytest.fail('Terminal compaction was attempted')
    request=ModelRequest(model=model,messages=[HumanMessage(content='Current work.')],state={'execution_limit_warned':True,'remaining_steps':TERMINAL_STEPS})
    received=[]
    def finish(changed):
        received.append(changed)
        return ExecutionLimitMiddleware().wrap_model_call(changed,lambda _:pytest.fail('Terminal provider call'))
    if asynchronous:
        async def afinish(changed):return finish(changed)
        result=asyncio.run(summary.awrap_model_call(request,afinish))
    else:result=summary.wrap_model_call(request,finish)
    assert len(received)==1 and received[0] is request
    assert "can't confirm"in result.result[0].content
