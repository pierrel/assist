"""Warn at 50 remaining graph steps and urge an immediate answer at 25.

RemainingSteps is relative to the current execution, including reused checkpoints.
Both warnings use the ordinary model/tool path and leave the hard cap unchanged.
Only the warning flag is checkpointed; continuations retain it, new turns reset it.
"""
from typing import Annotated

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import PrivateStateAttr
from langchain_core.messages import SystemMessage
from langgraph.managed.is_last_step import RemainingStepsManager


FINALIZATION_STEPS = 50
WRAP_UP_STEPS = 25
EXECUTION_STEP_LIMIT = 500 + FINALIZATION_STEPS
LIMIT_WARNING = (
    "You are nearing the execution limit. If you have a clear path to finish "
    "within the remaining budget, finish. Otherwise stop investigating and "
    "honestly report completed work, unfinished work and blockers. Never claim "
    "pending actions succeeded."
)

WRAP_UP_WARNING = (
    "You have very few execution steps left. Wrap up immediately in your own "
    "words: honestly report completed work, unfinished work and blockers. Stop "
    "investigating or making further changes. Never claim pending actions "
    "succeeded. If you exhaust the remaining budget, the user receives an "
    "execution-limit error instead of your answer. Return your answer now."
)
EXECUTION_LIMIT_ERROR = (
    "The execution step limit was reached and this request was stopped. "
    "Some changes may already be saved. Review the saved work before continuing."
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
        warning = (WRAP_UP_WARNING if request.state["remaining_steps"] <= WRAP_UP_STEPS
                   else LIMIT_WARNING)
        base = request.system_message
        system = (base.model_copy(update={"content": [
            *base.content_blocks, {"type": "text", "text": f"\n\n{warning}"},
        ]}) if base else SystemMessage(content=warning))
        return handler(request.override(system_message=system))
