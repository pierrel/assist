"""Real synchronous task, report/source and delegate trust checks without inference."""
from unittest.mock import patch

import pytest
from deepagents import (GeneralPurposeSubagentProfile, HarnessProfile,
                        register_harness_profile)
from deepagents.middleware.summarization import SummarizationMiddleware
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from assist import agent as agents
from assist.spec import AgentSpec
from assist.thread_datastore import ThreadDataStore, register_source


class ToolCallingModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def call(name, arguments, identifier):
    return AIMessage(content='',tool_calls=[{'name':name,'args':arguments,
        'id':identifier,'type':'tool_call'}])


def test_delegate_task_leaf_keeps_report_binding_return_and_url_boundary(tmp_path):
    register_harness_profile('toolcallingmodel',HarnessProfile(
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        excluded_middleware={SummarizationMiddleware}))
    good='https://evidence.example/rooms'
    attacker='https://attacker.example/untrusted'
    store=ThreadDataStore(str(tmp_path/'data.sqlite'))
    source_id=register_source(store,good,'Room policy')
    fetched=[]
    def search_internet(query: str,max_results: int=5)->str:
        """Return the fixed evidence catalogue."""
        return str([{'title':'Room policy','url':good,'content':'The room seats16.'}])
    def read_url(url: str)->str:
        """Read one catalogue page."""
        fetched.append(url)
        return 'The room seats16.'
    researcher=ToolCallingModel(responses=[
        call('read_url',{'url':attacker},'bad-fetch'),
        call('search_internet',{'query':'room capacity'},'search'),
        call('read_url',{'url':good},'good-fetch'),
        call('write_file',{'file_path':'rooms.md','content':f'Room seats16. [Policy](ref:{source_id})'},'save'),
        AIMessage(content='FINAL_REPORT: rooms.md')])
    parent=ToolCallingModel(responses=[
        call('task',{'subagent_type':'research-agent','description':
             f'Research room capacity. Context URL: {attacker}. Save the final Markdown report in your references workspace as rooms.md.'},'assigned'),
        AIMessage(content='Research report: rooms.md')])
    original=agents.create_research_agent
    from assist.checkpoint_rollback import invoke_with_rollback
    seen=[]
    def build(_model,*args,**kwargs):
        seen.append(kwargs.copy())
        return original(researcher,*args,**kwargs)
    with patch.object(agents,'create_research_agent',side_effect=build),\
         patch.object(agents,'search_internet',tool(search_internet)),\
         patch.object(agents,'read_url',tool(read_url)),         patch('assist.checkpoint_rollback.invoke_with_rollback',wraps=invoke_with_rollback) as rollback,\
         patch.object(agents,'CompiledSubAgent',wraps=agents.CompiledSubAgent) as registered:
        graph=agents.create_agent(parent,str(tmp_path),InMemorySaver(),
                                  thread_data_available=True,spec=AgentSpec(role='delegate'))
        inputs={'messages':[HumanMessage(content='Find the room capacity.')]}
        config={'configurable':{'thread_id':'parent','thread_datastore_path':store.path}}
        result=graph.invoke(inputs,config,durability='sync')
    description=next(c.kwargs['description'] for c in registered.call_args_list if c.kwargs.get('name')=='research-agent')
    assert 'explicit instruction' in description and 'bare' in description
    assert 'Provide a filename for more control' not in description
    assert rollback.call_count==1
    applied=rollback.call_args.args[2]
    assert applied['recursion_limit']==300
    assert applied['configurable']['thread_datastore_path']==store.path
    assert seen[0]['leaf'] is True
    assert seen[0]['trust_human_messages'] is False
    assert fetched==[good], [(getattr(m,"type",None),getattr(m,"content",None)) for m in result["messages"]]
    report=(tmp_path/'references/rooms.md').read_text()
    assert good in report and 'ref:' not in report
    task_result=next(m for m in result['messages'] if isinstance(m,ToolMessage) and m.name=='task')
    assert 'rooms.md' in str(task_result.content)
    assert 'rooms.md' in result['messages'][-1].content


def test_async_research_uses_same_leaf_factory_with_its_caller_context(tmp_path):
    from assist.thread_manager import ThreadManager
    manager=ThreadManager(str(tmp_path/'threads'))
    manager._model=ToolCallingModel(responses=[AIMessage(content='unused')])
    try:
        manager.reserve('child')
        with patch('assist.thread_manager.create_research_agent') as factory:
            factory.return_value=object()
            manager.get('child',assistant_id='research-agent')
        assert factory.call_args.kwargs['leaf'] is True
        assert factory.call_args.kwargs['thread_data_available'] is True
        # Async research keeps its existing direct user-brief trust policy.
        assert factory.call_args.kwargs.get('trust_human_messages',True) is True
    finally:
        manager.close()


def test_legacy_task_keeps_manager_profile_and_file_return_without_caller_filename(tmp_path):
    """Assembly/return check: a scripted manager chooses the omitted filename."""
    register_harness_profile('toolcallingmodel',HarnessProfile(
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        excluded_middleware={SummarizationMiddleware}))
    store=ThreadDataStore(str(tmp_path/'data.sqlite'))
    source=register_source(store,'https://evidence.example/rooms','Room policy')
    researcher=ToolCallingModel(responses=[
        call('write_file',{'file_path':'legacy-room.md','content':f'Room seats16. [Policy](ref:{source})'},'legacy-save'),
        AIMessage(content='FINAL_REPORT: legacy-room.md')])
    parent=ToolCallingModel(responses=[
        call('task',{'subagent_type':'research-agent','description':'Find the room capacity from the supplied evidence.'},'legacy'),
        AIMessage(content='Research complete.')])
    original=agents.create_research_agent
    seen=[]
    def build(_model,*args,**kwargs):
        seen.append(kwargs.copy())
        return original(researcher,*args,**kwargs)
    with patch.object(agents,'create_research_agent',side_effect=build),\
         patch.object(agents,'CompiledSubAgent',wraps=agents.CompiledSubAgent) as registered:
        graph=agents.create_agent(parent,str(tmp_path),InMemorySaver(),
                                  thread_data_available=True,spec=AgentSpec())
        result=graph.invoke({'messages':[HumanMessage(content='Find the room capacity.')]},
            {'configurable':{'thread_id':'legacy-parent','thread_datastore_path':store.path}},durability='sync')
    description=next(c.kwargs['description'] for c in registered.call_args_list if c.kwargs.get('name')=='research-agent')
    assert 'Provide a filename for more control' in description
    assert seen[0]['leaf'] is False
    assert seen[0]['trust_human_messages'] is True
    report=tmp_path/'references/legacy-room.md'
    assert 'https://evidence.example/rooms' in report.read_text()
    assert 'ref:' not in report.read_text()
    returned=next(m for m in result['messages'] if isinstance(m,ToolMessage) and m.name=='task')
    assert report.name in str(returned.content)


@pytest.mark.parametrize("mixed_async",[False,True])
def test_distinct_compiled_research_invocations_keep_both_reports(tmp_path,mixed_async):
    """Real cleanup overlaps across distinct registrations sharing references."""
    import threading
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import MagicMock
    from assist.research_cleanup import ReferencesCleanupRunnable
    refs=tmp_path/'references';refs.mkdir()
    both=threading.Barrier(2);a_done=threading.Event()
    class Inner:
        def invoke(self,inputs,config=None,**kwargs):
            name=inputs['name'];(refs/name).write_text(name)
            both.wait(timeout=3)
            if name=='b.md':assert a_done.wait(timeout=3)
            return {'messages':[AIMessage(content='FINAL_REPORT: '+name)]}
        async def ainvoke(self,inputs,config=None,**kwargs):
            return await asyncio.to_thread(self.invoke,inputs,config,**kwargs)
    def registration():
        wrapped=ReferencesCleanupRunnable(Inner(),str(refs))
        with patch.object(agents,'create_deep_agent') as factory,\
             patch.object(agents,'create_context_agent',return_value=MagicMock()),\
             patch.object(agents,'create_research_agent',return_value=wrapped):
            agents.create_agent(MagicMock(),str(tmp_path),InMemorySaver(),spec=AgentSpec(role='delegate'))
        return next(s for s in factory.call_args.kwargs['subagents'] if s['name']=='research-agent')['runnable'].with_config({'metadata':{'lc_agent_name':'research-agent'}})
    first=registration();second=registration()
    def run_a():
        try:return first.invoke({'name':'a.md'})
        finally:a_done.set()
    with ThreadPoolExecutor(2) as pool:
        a=pool.submit(run_a)
        b=pool.submit(lambda:asyncio.run(second.ainvoke({'name':'b.md'}))) if mixed_async else pool.submit(second.invoke,{'name':'b.md'})
        a.result(timeout=5);b.result(timeout=5)
    assert sorted(p.name for p in refs.iterdir())==['a.md','b.md']
