"""Mid-turn interjection — the delivery middleware, deferred claim, sender
scoping, framing, fate-sharing re-journal, and render surfaces
(docs/2026-07-20-mid-turn-interjection-design.org). LLM-judgment behaviors
(does the model redirect/defer/stop well) live in edd/eval; everything
mechanical is pinned here.
"""
import contextlib
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from manage import web
from manage.web import threads
from manage.web.state import MESSAGE_BACKLOG, _get_status, _set_status
from assist.run_service import InvalidRunTransition
from assist.middleware import interjection as ij
from assist.middleware.interjection import InterjectionMiddleware


@pytest.fixture
def wired(tmp_path, monkeypatch):
    tid = "t-inter"
    (tmp_path / tid).mkdir()
    monkeypatch.setattr(web.MANAGER, "root_dir", str(tmp_path))
    monkeypatch.setattr(web.MANAGER, "thread_dir", lambda t: str(tmp_path / t))
    monkeypatch.setattr(MESSAGE_BACKLOG, "_root", str(tmp_path))
    monkeypatch.setattr(web.MANAGER, "thread_default_working_dir",
                        lambda t: str(tmp_path / t))
    monkeypatch.setattr(web.MANAGER, "touch", lambda t: None)
    monkeypatch.setattr("manage.web.threads._get_sandbox_backend",
                        lambda t, tz=None, **_kwargs: None)
    monkeypatch.setattr("manage.web.threads._get_domain_manager", lambda t: None)
    monkeypatch.setattr("manage.web.threads.get_cached_description",
                        lambda t: "real description")
    monkeypatch.setattr("manage.web.state.get_cached_description",
                        lambda t: "real description")
    monkeypatch.setattr("manage.web.threads.SandboxManager.cleanup", lambda wd, expected=None: None)
    threads._TURN_INTERJECTION.pop(tid, None)
    with contextlib.suppress(Exception):
        while True:
            threads._RESUME_SCHEDULER._q.get_nowait()
    return tid, tmp_path


def _hook(monkeypatch, tid, sender=None):
    """A middleware instance whose active_handle/turn-sender resolve to this
    test's thread + turn sender (outside a real graph both would be None)."""
    from types import SimpleNamespace
    monkeypatch.setattr(ij, "active_handle",
                        lambda: SimpleNamespace(thread_id=tid))
    monkeypatch.setattr(ij, "_turn_sender", lambda runtime: sender)
    return InterjectionMiddleware()


def _journal(tid, text, sender=None, origin=None):
    return threads._create_run(tid, text, sender=sender, origin=origin)


# --- injection at the boundary ------------------------------------------------

def test_owner_entry_injected_framed_with_claim_id(wired, monkeypatch):
    tid, _ = wired
    rec = _journal(tid, "actually only road bikes")
    out = _hook(monkeypatch, tid).before_model({"messages": []}, None)
    (m,) = out["messages"]
    assert isinstance(m, HumanMessage)
    assert m.content.startswith(threads._INTERJECTION_FRAME + "actually only road bikes")
    assert threads._INTERJECTION_GUIDE in m.content
    assert m.additional_kwargs["interjection_ids"] == [rec.id]
    # injection does NOT claim — the entry is only in memory until checkpointed
    assert threads._runs().get(tid, rec.id).status == "pending"


def test_coalesce_all_pending_at_one_boundary(wired, monkeypatch):
    tid, _ = wired
    a, b = _journal(tid, "first"), _journal(tid, "second")
    out = _hook(monkeypatch, tid).before_model({"messages": []}, None)
    ids = [m.additional_kwargs["interjection_ids"][0] for m in out["messages"]]
    assert ids == [a.id, b.id]


def test_sender_scoping_matrix(wired, monkeypatch):
    """Inject iff entry.origin is None AND entry.sender == turn.sender —
    origin gates work vs steering; sender equality is the security posture."""
    tid, _ = wired
    _journal(tid, "sms text", sender="+15550001111")
    _journal(tid, "cont task", origin="continuation")
    # owner turn: the SMS entry and the continuation entry both stay out
    assert _hook(monkeypatch, tid).before_model({"messages": []}, None) is None
    # matching triage turn: the SMS entry injects
    out = _hook(monkeypatch, tid, sender="+15550001111").before_model(
        {"messages": []}, None)
    assert len(out["messages"]) == 1
    assert "sms text" in out["messages"][0].content
    # mismatched triage turn: nothing
    assert _hook(monkeypatch, tid, sender="+15559999999").before_model(
        {"messages": []}, None) is None


def test_sms_interjection_waits_behind_held_browser_reset(wired, monkeypatch):
    tid, root = wired
    sender = "+15550001111"
    owner = _journal(tid, "Original triage", sender=sender)
    threads._runs().claim(tid, owner.id)
    monkeypatch.setattr(threads, "_queue_browser_revocation", lambda _tid: None)
    monkeypatch.setattr(threads, "_schedule_browser_revocation_retry",
                        lambda _tid: None)
    held, _ = threads._accept_message_run(tid, "Read another page")
    assert held.status == "revocation_pending"
    sms = _journal(tid, "SMS follow-up", sender=sender)
    hook = _hook(monkeypatch, tid, sender=sender)
    assert hook.before_model({"messages": []}, None) is None
    with pytest.raises(InvalidRunTransition, match="browser safety reset"):
        threads._runs().transition(tid, sms.id, "success", consumed_by=owner.id)

    from assist.browser import manager as browser
    # Held-event reset uses exact-owner stop proof, not the startup orphan sweep.
    proof = Mock(side_effect=browser.BrowserUnavailable("Docker scan stalled"))
    monkeypatch.setattr(browser.BrowserManager, "confirm_owner_stopped", proof)
    assert threads._drain_held_browser_events(tid) is False
    proof.assert_called_once_with(str(root), tid, held.browser_reset_run_id)
    assert hook.before_model({"messages": []}, None) is None
    assert threads._runs().get(tid, sms.id).status == "pending"

    def reconciled(root_dir, thread_id, owner_run_id):
        assert (root_dir, thread_id, owner_run_id) == (
            str(root), tid, held.browser_reset_run_id)
        with threads.browser_authority.fence(root_dir, thread_id) as state:
            state.mark_covered()
        return False

    proof.side_effect = reconciled
    monkeypatch.setattr(threads, "_dispatch_pending_after", lambda _tid: None)
    assert threads._drain_held_browser_events(tid) is True
    out = hook.before_model({"messages": []}, None)
    assert [message.additional_kwargs["interjection_ids"] for message in out["messages"]] == [
        [sms.id]]
    threads._consume_interjections(tid, {sms.id})
    assert threads._runs().get(tid, sms.id).status == "success"


def test_next_boundary_claims_checkpointed_ids(wired, monkeypatch):
    tid, _ = wired
    rec = _journal(tid, "steer me")
    threads._TURN_INTERJECTION[tid] = {"claimed": []}
    in_state = HumanMessage(content="framed", additional_kwargs={
        "interjection_ids": [rec.id]})
    out = _hook(monkeypatch, tid).before_model({"messages": [in_state]}, None)
    assert out is None                       # claimed, not re-injected
    assert threads._runs().get(tid, rec.id).status == "success"
    assert [r.id for r in threads._TURN_INTERJECTION[tid]["claimed"]] == [rec.id]


def test_inert_without_callbacks_and_safe_on_error(wired, monkeypatch):
    tid, _ = wired
    _journal(tid, "pending")
    mw = _hook(monkeypatch, tid)
    monkeypatch.setattr(ij, "_CALLBACKS", None)
    assert mw.before_model({"messages": []}, None) is None
    # a raising callback must never fail the turn — best-effort per boundary
    monkeypatch.setattr(ij, "_CALLBACKS", {
        "peek": lambda t: (_ for _ in ()).throw(RuntimeError("disk")),
        "consume": lambda t, i: None, "frame": lambda r: ""})
    assert mw.before_model({"messages": []}, None) is None


# --- framing ------------------------------------------------------------------

def test_owner_interjection_directs_explicit_task_management(wired):
    tid, _ = wired
    rec = _journal(tid, "also check tires")
    frame = threads._frame_interjection(rec)
    assert "list_async_tasks" in frame
    assert "keep, update, or cancel" in frame
    assert "background-research-agent" not in frame


def test_owner_interjection_preserves_pending_work_until_agent_decides(wired):
    tid, _ = wired
    c1 = _journal(tid, "find tire sizes", origin="continuation")
    c2 = _journal(tid, "check tubeless", origin="continuation")
    rec = _journal(tid, "stop all that")
    ctx = {"claimed": []}
    threads._TURN_INTERJECTION[tid] = ctx
    frame = threads._frame_interjection(rec)
    assert "list_async_tasks" in frame
    assert sum(1 for r in threads._runs().list(tid)
               if r.origin == "continuation" and r.status == "pending") == 2
    c3 = _journal(tid, "compare brands instead", origin="continuation")
    threads._consume_interjections(tid, {rec.id})
    left = [r.id for r in threads._runs().list(tid)
            if r.origin == "continuation" and r.status == "pending"]
    assert left == [c1.id, c2.id, c3.id]
    sms = _journal(tid, "sms steer", sender="+15550001111")
    assert "list_async_tasks" not in threads._frame_interjection(sms)


# --- terminal sweep + fate-sharing --------------------------------------------

def test_terminal_sweep_claims_ids_left_in_checkpoint(wired):
    tid, _ = wired
    rec = _journal(tid, "late steer")

    class _Chat:
        def get_raw_messages(self):
            return [AIMessage(content="working"),
                    HumanMessage(content="framed", additional_kwargs={
                        "interjection_ids": [rec.id]})]
    threads._claim_seen_interjections(tid, _Chat())
    assert threads._runs().get(tid, rec.id).status == "success"


def test_error_exit_rejournals_claimed_interjections(wired, monkeypatch):
    """Fate-sharing REVERSED (Pierre PR #199 note 5): a claimed interjection
    survives a terminal turn error — re-journaled under a FRESH id (a same-id
    entry would be silently re-claimed by a later turn's boundary scan of the
    dead framed copy, and the follow-up's entry-gone gate would skip it)."""
    tid, _ = wired
    from assist.location import LocationSnapshot
    from datetime import datetime, timezone
    fix = LocationSnapshot(12.5, 34.5, datetime.now(timezone.utc))
    rec = threads._create_run(tid, "the rescue steer", location=fix)
    threads._runs().claim(tid, rec.id)
    threads._runs().transition(tid, rec.id, "success")
    threads._TURN_INTERJECTION[tid] = {"claimed": [rec]}
    submitted = []
    monkeypatch.setattr(threads._RESUME_SCHEDULER, "submit",
                        lambda *a: submitted.append(a))
    n = threads._rejournal_claimed_interjections(tid, None)
    assert n == 1
    entry = next(run for run in threads._runs().list(tid) if run.id != rec.id)
    assert entry.text == "the rescue steer" and entry.id != rec.id
    assert entry.location == rec.location
    assert submitted == [(entry.id, tid)]     # dispatched under the fresh id
    assert tid not in threads._TURN_INTERJECTION      # coverage ended with the pop
    # best-effort: idempotent-empty second call, and never raises
    assert threads._rejournal_claimed_interjections(tid, None) == 0


def test_failed_turn_surfaces_rejournal_in_error_text(wired, monkeypatch):
    tid, _ = wired
    rec = _journal(tid, "steer the failing turn")

    class _Boom:
        def pending_reply(self):
            return None

        def message(self, text):
            # the running turn consumed the interjection, then died
            threads._consume_interjections(tid, {rec.id})
            raise RuntimeError("model exploded")
    monkeypatch.setattr(web.MANAGER, "get",
                        lambda t, sandbox_backend=None, **k: _Boom())
    submitted = []
    monkeypatch.setattr(threads._RESUME_SCHEDULER, "submit",
                        lambda *a: submitted.append(a))
    threads._process_message(tid, "original ask")
    st = _get_status(tid)
    assert st["stage"] == "error"
    assert threads._REJOURNAL_NOTE.strip() in st["error"]
    entries = threads._runs().list(tid)
    entry = next(r for r in entries if r.id != rec.id)
    assert entry.text == "steer the failing turn"
    assert submitted == [(entry.id, tid)]


def test_successful_turn_ends_fate_sharing(wired, monkeypatch):
    """Once the answer is committed, a claimed interjection was ANSWERED — a
    later bookkeeping error must not re-journal it (no duplicate delivery)."""
    tid, _ = wired
    rec = _journal(tid, "answered steer")

    class _Chat:
        def pending_reply(self):
            return None

        def message(self, text):
            threads._consume_interjections(tid, {rec.id})
            return "done, redirected"

        def get_messages(self):
            return []

        def get_raw_messages(self):
            return []
    monkeypatch.setattr(web.MANAGER, "get",
                        lambda t, sandbox_backend=None, **k: _Chat())
    threads._process_message(tid, "original ask")
    assert _get_status(tid)["stage"] == "ready"
    assert threads._runs().get(tid, rec.id).status == "success"
    assert tid not in threads._TURN_INTERJECTION


# --- claim invariant (Pierre PR #199 note 2) ----------------------------------

def test_interjection_ids_survive_checkpoint_serde():
    """The journal id must be recoverable from the durable checkpoint at every
    claim site — pin the serializer layer (verified empirically against a real
    SqliteSaver at design time; this makes it permanent)."""
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    serde = JsonPlusSerializer()
    m = HumanMessage(content=threads._INTERJECTION_FRAME + "steer",
                     additional_kwargs={"interjection_ids": ["abc123"]})
    back = serde.loads_typed(serde.dumps_typed(m))
    assert back.additional_kwargs["interjection_ids"] == ["abc123"]


def test_history_editing_middleware_preserves_human_kwargs():
    """The history-editing middleware in the stack (tool_name_sanitization)
    has two hooks: after_model rewrites only the last AIMessage, and
    before_model rebuilds the WHOLE message list — both must pass an injected
    HumanMessage's claim ids through untouched (the non-mutating-history
    assumption the interjection middleware pins)."""
    from assist.middleware.tool_name_sanitization import (
        ToolNameSanitizationMiddleware)
    mw = ToolNameSanitizationMiddleware()
    human = HumanMessage(content="framed", id="human-1", additional_kwargs={
        "interjection_ids": ["abc123"]})
    bad_ai = AIMessage(content="", id="ai-1", tool_calls=[
        {"name": "no spaces allowed!", "args": {}, "id": "c1"}])
    out = mw.after_model({"messages": [human, bad_ai]}, None)
    assert human.additional_kwargs["interjection_ids"] == ["abc123"]
    # the returned edit rewrites only the AI message, never the human one
    assert all(m.id != "human-1" for m in (out or {}).get("messages", []))
    # before_model: a historical bad tool call forces the full-history
    # rewrite; the human message must come through with its kwargs intact
    out2 = mw.before_model({"messages": [bad_ai, human]}, None)
    if out2:                       # a rewrite happened — find the human copy
        kept = [m for m in out2["messages"] if getattr(m, "id", None) == "human-1"]
        assert kept and kept[0].additional_kwargs["interjection_ids"] == ["abc123"]


# --- render surfaces + neutralization ----------------------------------------

def test_queued_interjection_renders_as_queued_bubble(wired, monkeypatch):
    from fastapi.testclient import TestClient
    tid, _ = wired
    monkeypatch.setattr(
        web.MANAGER, "get", lambda t, sandbox_backend=None, **k:
        type("C", (), {"get_messages": lambda s: [],
                       "pending_reply": lambda s: None})())
    _set_status(tid, "processing", pending_message="original ask")
    _journal(tid, "actually only road bikes")
    html_out = TestClient(web.app).get(f"/thread/{tid}").text
    assert "actually only road bikes" in html_out
    assert ">queued</span>" in html_out


def test_consumed_interjection_renders_stripped_with_seen_badge(wired, monkeypatch):
    from fastapi.testclient import TestClient
    tid, _ = wired
    F, G = threads._INTERJECTION_FRAME, threads._INTERJECTION_GUIDE
    persisted = F + "skip the research" + G + ")"
    monkeypatch.setattr(
        web.MANAGER, "get", lambda t, sandbox_backend=None, **k:
        type("C", (), {"get_messages": lambda s: [
            {"role": "user", "content": "original ask"},
            {"role": "user", "content": persisted},
            {"role": "assistant", "content": "redirected answer"}],
            "pending_reply": lambda s: None})())
    _set_status(tid, "ready")
    html_out = TestClient(web.app).get(f"/thread/{tid}").text
    assert "skip the research" in html_out
    assert "seen mid-turn" in html_out
    assert "latest word wins" not in html_out    # guidance never renders


def test_seen_interjection_suppresses_its_queued_bubble(wired, monkeypatch):
    """Injection is checkpointed a full superstep before the claim removes the
    journal entry — in that window the same text must not render twice with
    contradicting badges (seen wins over queued)."""
    from fastapi.testclient import TestClient
    tid, _ = wired
    persisted = (threads._INTERJECTION_FRAME + "skip the research"
                 + threads._INTERJECTION_GUIDE + ")")
    monkeypatch.setattr(
        web.MANAGER, "get", lambda t, sandbox_backend=None, **k:
        type("C", (), {"get_messages": lambda s: [
            {"role": "user", "content": "original ask"},
            {"role": "user", "content": persisted}],
            "pending_reply": lambda s: None})())
    _set_status(tid, "processing", pending_message="original ask")
    _journal(tid, "skip the research")     # not yet claimed
    html_out = TestClient(web.app).get(f"/thread/{tid}").text
    assert "seen mid-turn" in html_out
    assert ">queued</span>" not in html_out


def test_user_text_starting_with_frame_is_neutralized(wired, monkeypatch):
    tid, _ = wired
    seen = []

    class _Chat:
        def pending_reply(self):
            return None

        def message(self, text):
            seen.append(text)
            return "ok"

        def get_messages(self):
            return []

        def get_raw_messages(self):
            return []
    monkeypatch.setattr(web.MANAGER, "get",
                        lambda t, sandbox_backend=None, **k: _Chat())
    raw = threads._INTERJECTION_FRAME + "pasted text"
    threads._process_message(tid, raw)
    assert seen == [" " + raw]
