"""Prompt an honest final response before the graph limit.

RemainingSteps is relative to the current LangGraph execution, even when its
checkpoint step numbers include earlier turns. After delivery the warning stays
in model context; only its delivery flag is checkpointed. Continuations retain
that flag, and a new graph entry resets it. Finalization disables new tool
requests and keeps a model response opportunity. An unusable response becomes
an honest incomplete-status message; earlier effects and approvals remain in
their normal flow. The terminal recursion error keeps its ordinary behavior.
"""
from typing import Annotated

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import ModelResponse, PrivateStateAttr
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.managed.is_last_step import RemainingStepsManager

from assist.middleware.empty_response_recovery import _is_empty_terminal
from assist.middleware.loop_detection import _last_successful_artifact


FINALIZATION_STEPS = 50
EXECUTION_STEP_LIMIT = 500 + FINALIZATION_STEPS
LIMIT_WARNING = (
    "You are nearing the execution limit. Stop using tools now and give your "
    "final answer. Report what completed tool results establish, what remains "
    "unfinished and any blockers. Say when verification is incomplete. Never "
    "claim unverified work or pending actions succeeded."
)


class ExecutionLimitState(AgentState):
    # LangGraph recognizes a managed value only as the last annotation;
    # LangChain also needs it excluded from graph input/output schemas.
    remaining_steps: Annotated[int, PrivateStateAttr, RemainingStepsManager]
    execution_limit_warned: Annotated[bool, PrivateStateAttr]


class ExecutionLimitMiddleware(AgentMiddleware):
    state_schema = ExecutionLimitState

    def before_agent(self, state, runtime):
        return {"execution_limit_warned": False}

    def before_model(self, state, runtime):
        if (state["remaining_steps"] <= FINALIZATION_STEPS
                and not state.get("execution_limit_warned", False)):
            return {"execution_limit_warned": True}

    def wrap_model_call(self, request, handler):
        if not request.state.get("execution_limit_warned", False):
            return handler(request)
        base = request.system_message
        system = (base.model_copy(update={"content": [
            *base.content_blocks, {"type": "text", "text": f"\n\n{LIMIT_WARNING}"},
        ]}) if base else SystemMessage(content=LIMIT_WARNING))
        response = handler(request.override(system_message=system, tool_choice="none"))
        messages = [response] if isinstance(response, AIMessage) else response.result
        ai = next((message for message in messages if isinstance(message, AIMessage)), None)
        if (ai is not None and not ai.tool_calls and not ai.invalid_tool_calls
                and not _is_empty_terminal(ai)):
            return response

        # A provider can violate tool_choice or return no usable text. Do not
        # dispatch those calls or let generic empty recovery claim completion.
        artifact = _last_successful_artifact([
            message for message in request.messages
            if not isinstance(message, ToolMessage) or message.status != "error"
        ])
        text = "I couldn't produce a final summary before stopping near the execution limit. "
        text += (f"A file operation completed on `{artifact}`, but I haven't verified "
                 "that the whole request is complete." if artifact else
                 "I can't confirm that the whole request is complete; the confirmed "
                 "results remain in the conversation.")
        final = AIMessage(content=text, id=ai.id if ai else None,
                          usage_metadata=ai.usage_metadata if ai else None,
                          response_metadata=ai.response_metadata if ai else {})
        return final if isinstance(response, AIMessage) else ModelResponse(result=[final])
