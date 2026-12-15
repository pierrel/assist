"""Eval research doubles must support actual compiled task invocation options."""
from contextlib import ExitStack
from unittest.mock import patch

from deepagents import (GeneralPurposeSubagentProfile, HarnessProfile,
                        register_harness_profile)
from deepagents.middleware.summarization import SummarizationMiddleware
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
import pytest

from assist.agent import create_agent
from edd.eval.test_context_agent import _stub_subagent
from edd.eval.utils import stub_research_subagent


class ToolCallingModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


@pytest.mark.parametrize('shared_helper', [True, False])
def test_eval_stub_returns_through_actual_parent_task(tmp_path, shared_helper):
    register_harness_profile('toolcallingmodel', HarnessProfile(
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        excluded_middleware={SummarizationMiddleware}))
    model = ToolCallingModel(responses=[
        AIMessage(content='', tool_calls=[{
            'name': 'task', 'args': {'subagent_type': 'research-agent',
                'description': 'Find the opening hours. Save a short report as hours.md.'},
            'id': 'research', 'type': 'tool_call'}]),
        AIMessage(content='Research complete.')])
    with ExitStack() as stack:
        if shared_helper:
            stack.enter_context(stub_research_subagent(
                'Canned verified opening hours.', report_dir=str(tmp_path / 'references')))
        else:
            stack.enter_context(patch('assist.agent.create_research_agent', _stub_subagent))
        graph = create_agent(model, str(tmp_path), InMemorySaver())
        result = graph.invoke({'messages': [HumanMessage(content='Find the opening hours.')]},
                              {'configurable': {'thread_id': 'eval-stub'}})
    returned = next(m for m in result['messages'] if isinstance(m, ToolMessage)
                    and m.name == 'task')
    assert returned.status == 'success'
    if shared_helper:
        assert 'hours.md' in str(returned.content)
        assert (tmp_path / 'references/hours.md').read_text() == 'Canned verified opening hours.'
    else:
        assert 'stubbed sub-agent' in str(returned.content)
    assert result['messages'][-1].content == 'Research complete.'
