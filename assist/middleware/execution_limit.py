"""Warn while useful work can finish, then return an honest status before the cap.

RemainingSteps is relative to the current LangGraph execution, even when its
checkpoint step numbers include earlier turns. The warning uses the ordinary
model/tool path. The last 25 steps are reserved for a deterministic terminal
message; completed effects and approvals keep their normal flow. Only the
warning flag is checkpointed. Continuations retain it; a new entry resets it.
The hard recursion limit and ordinary model/provider error behavior remain.
"""
from typing import Annotated

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import ModelResponse, PrivateStateAttr
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.managed.is_last_step import RemainingStepsManager

from assist.middleware.loop_detection import _last_successful_artifact


FINALIZATION_STEPS = 50
TERMINAL_STEPS = 25
EXECUTION_STEP_LIMIT = 500 + FINALIZATION_STEPS
LIMIT_WARNING = (
    "You are nearing the execution limit. If you have a clear path to finish "
    "within the remaining budget, finish. Otherwise stop investigating and "
    "honestly report completed work, unfinished work and blockers. Never claim "
    "pending actions succeeded."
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
        if request.state["remaining_steps"] > TERMINAL_STEPS:
            base = request.system_message
            system = (base.model_copy(update={"content": [
                *base.content_blocks, {"type": "text", "text": f"\n\n{LIMIT_WARNING}"},
            ]}) if base else SystemMessage(content=LIMIT_WARNING))
            return handler(request.override(system_message=system))

        # Do not spend the terminal reserve on another model call or tool plan.
        # Cite only a confirmed current-turn operation, never whole-task success.
        history = [message for message in request.messages
                   if not isinstance(message, ToolMessage) or message.status != "error"]
        artifact = (_last_successful_artifact(history)
                    if any(isinstance(message, HumanMessage) for message in history) else None)
        text = "I stopped near the execution limit. "
        text += (f"A file operation completed on `{artifact}`, but I haven't verified "
                 "that the whole request is complete." if artifact else
                 "I can't confirm that the whole request is complete; the confirmed "
                 "results remain in the conversation.")
        return ModelResponse(result=[AIMessage(content=text)])
