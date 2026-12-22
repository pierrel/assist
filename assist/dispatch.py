"""The dispatch agent — a special thread whose top-level job is to hand work
to one or more threads, start a new one when none fits, and report from the
responses it reads back (docs/2026-12-18-dispatch-agent.org).

A dispatch thread is a *deepagent* (filesystem, skills) with a thin prompt
biased toward handover: it does minimal work itself and dispatches the rest.
Dispatch is an async task handover — a background-tier turn run on the target
thread — with a completion wake back to the dispatcher. The wake is
notification-only (which thread, which status); the content comes from
``read_thread_response``.

The per-run host wiring arrives two ways, and the tools accept both:

- production: a ``DispatchContext`` contextvar that ``manage/web/threads.py``
  sets for a dispatch-agent turn (the ``async_subagents`` contextvar mold —
  ``thread_manager`` cannot import ``manage.web``, and the agent is cached on
  the Thread, so per-run closures cannot ride the tool binding);
- eval: explicit callbacks (the ``receptionist_tools`` mold).

An injected callback wins; otherwise the tool reads the contextvar.
"""
from __future__ import annotations

import contextvars
from contextlib import contextmanager
import json
import logging
from dataclasses import dataclass
from typing import Callable

from assist.receptionist import _match_domain, _resolve
from langchain.tools import ToolRuntime


@dataclass(frozen=True)
class DispatchContext:
    """Per-run wiring the dispatch tools need from the web host.

    ``on_dispatch(tid, instructions, tool_call_id)`` commits a background-tier
    turn run on the target thread and returns a small record; ``on_new(domain,
    first_message, tool_call_id)`` creates a new deepagents thread and returns a
    record; ``on_read(tid)`` returns the target's response text or ``None`` —
    the latest response for an ordinary dispatch turn, or, on a
    dispatch-completion wake, the completion's own dispatched work's captured
    answer.  ``tool_call_id`` is the tool call's own id; the production
    callback folds it (with the dispatcher's work id) into the dispatch key.
    ``dispatcher_tid`` is the loop guard: a dispatch must not target the
    dispatcher's own thread.  ``on_accepted(dispatch_key)`` is the
    host-owned accepted-key lookup: it returns the registry record for an
    already-accepted dispatch key, or ``None``.  The tools consult it before
    any mutable selector validation, so a rebuilt tool with no listing cannot
    re-guess a dispatch the host already accepted.  Set by
    ``manage/web/threads.py`` for a dispatch-agent turn.
    """
    dispatcher_tid: str
    dispatcher_work_id: str
    on_dispatch: Callable[[str, str, str], dict]
    on_new: Callable[[str, str, str], dict]
    on_read: Callable[[str], str | None]
    on_accepted: Callable[[str], dict | None] = None


DISPATCH_CONTEXT: contextvars.ContextVar[DispatchContext | None] = \
    contextvars.ContextVar("dispatch_context", default=None)


@contextmanager
def dispatch_context(ctx: DispatchContext):
    """Bind one dispatch-agent turn's host wiring for the block's duration."""
    token = DISPATCH_CONTEXT.set(ctx)
    try:
        yield ctx
    finally:
        DISPATCH_CONTEXT.reset(token)


def _resolve_callbacks(on_dispatch, on_new, on_read, on_accepted):
    """Injected callback wins; otherwise read the per-run contextvar.

    A tool fired outside a dispatch turn with no injected callback is a
    wiring bug (the eval injects; production sets the contextvar) — it comes
    back as a directive, never a raise into the agent loop.
    """
    def resolve(injected, attr):
        if injected is not None:
            return injected

        def call(*args):
            ctx = DISPATCH_CONTEXT.get()
            if ctx is None:
                return (f"Dispatch wiring is missing for this turn (no "
                        f"{attr} available). Report it; do not retry.")
            cb = getattr(ctx, attr)
            if cb is None:
                return (f"Dispatch wiring is missing for this turn (no "
                        f"{attr} available). Report it; do not retry.")
            return cb(*args)
        return call

    return (resolve(on_dispatch, "on_dispatch"),
            resolve(on_new, "on_new"),
            resolve(on_read, "on_read"),
            resolve(on_accepted, "on_accepted"))


def dispatch_tools(catalog, domains, on_dispatch=None, on_new=None,
                   on_read=None, on_accepted=None) -> list:
    """The four dispatch tools, closing over the read-only ``catalog``, the
    ``domains`` labels, and the host callbacks (injected or contextvar).

    Session-scoped: build a fresh set per dispatch turn — ``_last`` (the
    listing that numbers resolve against) is per-turn state.  Before any
    mutable selector validation, ``dispatch_thread`` asks the host
    (``on_accepted``) whether the dispatch key is already accepted: a
    rebuilt set with no listing recovers the accepted target from the
    registry instead of guessing, and an unaccepted numbered selector with
    no listing asks for a fresh list rather than guessing against the live
    (mutable) catalog.
    """
    on_dispatch, on_new, on_read, on_accepted = _resolve_callbacks(
        on_dispatch, on_new, on_read, on_accepted)
    _last: list = []

    def list_threads() -> str:
        """List the existing threads so you can pick which one owns the work.
        Returns a short numbered list of topics and states. Use this when the
        user is unsure which thread a job belongs to, or when you need to
        check what a thread is about before dispatching — if the user already
        named the thread, dispatch directly without listing first."""
        entries = catalog.entries(limit=20)
        _last.clear()
        _last.extend(entries)
        if not entries:
            return "There are no threads yet — start a new one with new_thread."
        lines = []
        for i, e in enumerate(entries, 1):
            marks = (["urgent"] if e.urgent else []) + \
                    ([] if e.status == "ready" else [e.status])
            tag = f" ({', '.join(marks)})" if marks else ""
            lines.append(f"{i}. {e.description}{tag}")
        return "\n".join(lines)

    def dispatch_thread(selector: str, instructions: str,
                        runtime: ToolRuntime) -> str:
        """Hand a job to an existing thread. ``selector`` is a few words from
        the thread's topic, its number from list_threads, or its id.
        ``instructions`` is the full brief: the target thread has no memory of
        this conversation, so the brief must stand alone — what to do, the
        inputs it needs, and what to return. Dispatch here whenever a thread
        owns the work, even if you could do it yourself."""
        ctx = DISPATCH_CONTEXT.get()
        dispatch_key = None
        if ctx is not None:
            dispatch_key = f"dispatch:{ctx.dispatcher_work_id}:{runtime.tool_call_id}"
        accepted = (on_accepted(dispatch_key) if dispatch_key is not None
                    else None)
        if isinstance(accepted, str):
            # The host's accepted-key lookup is unavailable (no wiring):
            # relay the directive rather than treat the key as unaccepted
            # and re-guess against the mutable catalog.
            return accepted
        if accepted:
            # The key was already accepted: the registry is the trusted
            # association.  Recover the original target through the host's
            # own dispatch path — it schedules unfinished accepted work,
            # restores a settled logical work's missing completion wake,
            # and dedupes both the Run and the wake by the dispatch key —
            # so a rebuilt tool with no listing, or a reordered catalog,
            # cannot admit a duplicate worker or overwrite the
            # registration.
            target_tid = accepted["target_tid"]
            record = on_dispatch(target_tid, instructions,
                                 runtime.tool_call_id)
            if isinstance(record, str):
                return record
            target = catalog.get(target_tid)
            return json.dumps({"dispatched": target_tid,
                               "description": (target.description if target
                                               else target_tid),
                               "status": (record or {}).get("status",
                                                            "dispatched")})
        stripped = str(selector or "").strip()
        if stripped.isdigit() and not _last:
            # An unaccepted numbered selection with no retained listing: a
            # number would guess at a reordering.  Ask for a fresh list.
            return ("A number only means something against a listing — this "
                    "turn hasn't listed the threads yet. Call list_threads, "
                    "then dispatch by the number it shows, or by the thread's "
                    "topic or id.")
        entries = _last if stripped.isdigit() else catalog.entries()
        entry, ambiguous = _resolve(selector, entries)
        if entry is None:
            if ambiguous:
                names = "; ".join(f"{m.description} ({m.id})"
                                  for m in ambiguous[:3])
                return (f"Several threads match {selector!r}: {names}. "
                        "Ask which one, or dispatch by its id.")
            return (f"No thread matches {selector!r}. List the threads, or "
                    "start a new one with new_thread if none owns this.")
        if ctx is not None and ctx.dispatcher_tid == entry.id:
            return ("That is this dispatch thread itself — dispatch to one of "
                    "the other threads instead.")
        try:
            record = on_dispatch(entry.id, instructions, runtime.tool_call_id)
        except Exception:
            logging.exception("dispatch to thread %s failed", entry.id)
            return (f"Couldn't dispatch to the {entry.description} thread. "
                    "Report the failure; do not retry blindly.")
        if isinstance(record, str):
            # The callback rejected the dispatch (e.g. a native target) and
            # returned a directive for the agent to relay.
            return record
        return json.dumps({"dispatched": entry.id,
                           "description": entry.description,
                           "status": (record or {}).get("status",
                                                        "dispatched")})

    def new_thread(domain: str, first_message: str,
                   runtime: ToolRuntime) -> str:
        """Start a NEW thread for work no existing thread owns. ``domain`` is
        which project it belongs to (the user's configured repositories — ask
        if they didn't say, or if several fit; never invent one).
        ``first_message`` is the full self-contained brief the new thread
        works from. The new thread is an ordinary deepagents worker."""
        matched, ambiguous = _match_domain(domain, domains)
        if matched is None:
            if ambiguous:
                return ("Which project should this go under — "
                        + " or ".join(ambiguous[:3]) + "?")
            if len(domains) == 1:
                matched = domains[0]
            elif not domains:
                return ("There are no projects configured to start a thread "
                        "in.")
            else:
                return ("Which project should this go under? The options are "
                        + ", ".join(domains) + ".")
        if not str(first_message or "").strip():
            return f"Sure — what should the new {matched} thread work on?"
        try:
            record = on_new(matched, first_message, runtime.tool_call_id)
        except Exception:
            logging.exception("new %s thread failed", matched)
            return ("Couldn't start that thread. Report the failure; "
                    "do not retry blindly.")
        if isinstance(record, str):
            return record
        return json.dumps({"dispatched": (record or {}).get("thread_id"),
                           "domain": matched,
                           "status": (record or {}).get("status",
                                                        "dispatched")})

    def read_thread_response(selector: str) -> str:
        """Read what a thread came back with after doing dispatched work.
        ``selector`` is a few words from its topic, its number from
        list_threads, or its id. Returns the thread's latest response, or
        says it is not finished — report what you get; never fill the gaps
        from memory."""
        stripped = str(selector or "").strip()
        entries = ((_last or catalog.entries()) if stripped.isdigit()
                   else catalog.entries())
        entry, ambiguous = _resolve(selector, entries)
        if entry is None:
            if ambiguous:
                names = "; ".join(f"{m.description} ({m.id})"
                                  for m in ambiguous[:3])
                return f"Several threads match {selector!r}: {names}."
            return f"No thread matches {selector!r}."
        try:
            text = on_read(entry.id)
        except Exception:
            logging.exception("read of thread %s failed", entry.id)
            return "Couldn't read that thread's response."
        if not text or not str(text).strip():
            return (f"The {entry.description} thread has no response yet — it "
                    "may still be working. Report that; do not guess.")
        return str(text)

    return [list_threads, dispatch_thread, new_thread, read_thread_response]


def create_dispatch_agent(tools, domains, *, model=None, checkpointer=None,
                          working_dir=None, sandbox_backend=None,
                          secret_dir=None):
    """Build the dispatch agent: a deepagent with the four dispatch tools, a
    thin handoff-biased prompt, a filesystem, and the dispatch guidance skill.

    The eval passes only ``(tools, domains)`` — an in-memory checkpointer and
    a scratch working dir are fine there.  Production (the dispatch-agent
    branch at the ``ThreadManager.get`` seam) passes the thread's
    checkpointer, working dir, and sandbox backend.  A supplied ``secret_dir``
    retains the owning thread's read-only host secret route.

    Deliberately NOT ``create_agent``: the dispatch profile is main-role with
    no async lifecycle tools and no web-main prompt — a shape the AgentSpec
    validation rules do not admit — so it gets its own builder, the way
    ``create_context_agent`` does.
    """
    import tempfile

    from deepagents import create_deep_agent
    from langgraph.checkpoint.memory import InMemorySaver

    from assist.agent import (_create_standard_backend, _execution_egress,
                              _make_retry_middleware, _tool_name)
    from assist.backends import (DISPATCH_SKILLS_DIR, DISPATCH_SKILLS_ROUTE,
                                 SKILLS_DIR, SKILLS_ROUTE, STATEFUL_PATHS,
                                 ReadOnlyFilesystemBackend,
                                 create_bundled_skills_backend,
                                 create_sandbox_composite_backend)
    from assist.middleware.bad_request_retry import BadRequestRetryMiddleware
    from assist.middleware.empty_response_recovery import (
        EmptyResponseRecoveryMiddleware)
    from assist.middleware.execution_limit import ExecutionLimitMiddleware
    from assist.middleware.json_validation_middleware import (
        JsonValidationMiddleware)
    from assist.middleware.loop_detection import LoopDetectionMiddleware
    from assist.middleware.model_logging_middleware import ModelLoggingMiddleware
    from assist.middleware.output_sanitization import OutputSanitizationMiddleware
    from assist.middleware.skills_middleware import SmallModelSkillsMiddleware
    from assist.middleware.summarization import BoundedSummarizationMiddleware
    from assist.middleware.thread_queue_middleware import ThreadQueueMiddleware
    from assist.model_manager import select_assistant_model
    from assist.promptable import base_prompt_for

    model = model or select_assistant_model(0.1)
    checkpointer = checkpointer or InMemorySaver()
    working_dir = working_dir or tempfile.mkdtemp(prefix="dispatch-agent-")

    extra_routes = {
        DISPATCH_SKILLS_ROUTE: create_bundled_skills_backend(DISPATCH_SKILLS_DIR),
    }
    if sandbox_backend is not None:
        backend = create_sandbox_composite_backend(
            sandbox_backend, STATEFUL_PATHS, extra_routes=extra_routes)
    else:
        if secret_dir is not None:
            extra_routes["/secrets/"] = ReadOnlyFilesystemBackend(
                root_dir=secret_dir, virtual_mode=True)
        backend = _create_standard_backend(working_dir,
                                           extra_routes=extra_routes)

    egress_tools = _execution_egress(backend)
    skill_tools = list(tools) + list(egress_tools)
    # One skills middleware for the whole stack: its sources already include
    # SKILLS_ROUTE (so the egress skill is in the catalog) and its tool
    # definitions already include the egress tools.  A second, egress-specific
    # middleware would be a second SmallModelSkillsMiddleware and trip
    # create_agent's duplicate-instance assertion.
    skills_mw = SmallModelSkillsMiddleware(
        backend=backend,
        sources=[DISPATCH_SKILLS_ROUTE, SKILLS_ROUTE],
        bundled_sources=[DISPATCH_SKILLS_ROUTE, SKILLS_ROUTE],
        gated_sources=[DISPATCH_SKILLS_ROUTE, SKILLS_ROUTE],
        registered_tools=[_tool_name(t) for t in skill_tools],
        tool_definitions=skill_tools,
    )

    agent = create_deep_agent(
        model=model,
        checkpointer=checkpointer,
        system_prompt=base_prompt_for("deepagents/dispatch_agent.md.j2",
                                      domains=domains),
        backend=backend,
        tools=skill_tools,
        middleware=[
            BoundedSummarizationMiddleware(model, backend),
            _make_retry_middleware(),
            BadRequestRetryMiddleware(max_retries=3),
            JsonValidationMiddleware(strict=False),
            OutputSanitizationMiddleware(),
            LoopDetectionMiddleware(),
            ThreadQueueMiddleware(),
            EmptyResponseRecoveryMiddleware(),
            ExecutionLimitMiddleware(),
            skills_mw,
            ModelLoggingMiddleware("dispatch-agent"),
        ],
    )
    return agent