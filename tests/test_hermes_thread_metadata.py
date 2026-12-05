"""Current-thread native metadata, canonical display and atomic rename precedence."""
import os
import shutil
import threading

import httpx
import pytest

from assist.hermes_provider_relay import HermesProviderRelay
from manage.web import phone_api, state, threads


@pytest.fixture
def native_titles(tmp_path, monkeypatch):
    monkeypatch.setattr(state.MANAGER, "root_dir", str(tmp_path))
    monkeypatch.setattr(threads, "DOMAINS", [])
    monkeypatch.setattr(state, "DOMAINS", [])
    monkeypatch.setattr(threads, "_has_unmerged_changes", lambda *_a, **_k: False)
    monkeypatch.setattr(state.MANAGER, "get", lambda *_a, **_k: pytest.fail("No catalog inference"))
    state.DESCRIPTION_CACHE.clear()
    tid = state.MANAGER.reserve_visible("hermes")
    threads._create_empty_pi_workspace(tid)
    yield tid
    threads._RUN_SERVICES_BY_ROOT.pop(str(tmp_path), None)
    state.DESCRIPTION_CACHE.clear()


def test_native_proposals_reach_real_ui_and_phone_without_catalog_inference(native_titles):
    tid = native_titles
    state.set_description_if_absent(tid, "A long opening request about planning a local weekend trip", source="initial")
    assert state.hermes_thread_title(tid, "propose", "Plan local weekend trip", "llm")["source"] == "llm"
    threads._set_status(tid, "processing", pending_message="An unrelated later long message")
    assert "Plan local weekend trip" in threads.render_index()
    assert phone_api._stored_thread_title(tid) == "Plan local weekend trip"
    assert state._thread_title(tid) == "Plan local weekend trip"
    state.DESCRIPTION_CACHE.clear()
    assert state.get_cached_description(tid) == "Plan local weekend trip"


def test_late_auto_title_cannot_replace_deliberate_rename(native_titles):
    tid = native_titles
    entered, release = threading.Event(), threading.Event()
    def late_title():
        entered.set()
        assert release.wait(3)
        state.hermes_thread_title(tid, "propose", "Old automatic result", "llm")
    worker = threading.Thread(target=late_title)
    worker.start()
    assert entered.wait(2)
    state.hermes_thread_title(tid, "rename", "A name deliberately chosen")
    release.set()
    worker.join(3)
    assert not worker.is_alive()
    assert state.hermes_thread_title(tid) == {"title": "A name deliberately chosen", "source": "user"}


def test_legacy_names_are_protected_without_shape_guesses(native_titles):
    tid = native_titles
    path = state.MANAGER.thread_dir(tid)
    from pathlib import Path
    original = "A long title with enough words that it could be an opening message or a deliberate name"
    Path(path, "description.txt").write_text(original)
    record = state.hermes_thread_title(tid, "propose", "Short automatic title", "llm")
    assert record == {"title": original, "source": "legacy"}


def test_interrupted_user_write_keeps_old_text_protected(native_titles, monkeypatch):
    tid = native_titles
    state.set_description_if_absent(tid, "Old provisional name", source="initial")
    original = state._atomic_write
    def interrupted(path, value, **kwargs):
        if path.endswith("description.txt"):
            raise OSError("synthetic interrupted replacement")
        return original(path, value, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(state, "_atomic_write", interrupted)
        with pytest.raises(OSError):
            state.set_description(tid, "Deliberate new name")
    assert state.hermes_thread_title(tid, "propose", "Late generated title", "llm") == {
        "title": "Old provisional name", "source": "legacy"}


def test_native_blank_long_and_deleted_thread(native_titles):
    tid = native_titles
    with pytest.raises(ValueError, match="empty"):
        state.hermes_thread_title(tid, "rename", " \n ")
    assert len(state.hermes_thread_title(tid, "rename", "x" * 200)["title"]) == 100
    shutil.rmtree(state.MANAGER.thread_dir(tid))
    with pytest.raises(FileNotFoundError):
        state.hermes_thread_title(tid, "propose", "Late callback", "llm")


def test_private_relay_binds_current_thread_and_rejects_thread_selection(native_titles, tmp_path):
    tid = native_titles
    relay_dir = tmp_path / "relay"
    relay_dir.mkdir()
    relay = HermesProviderRelay(relay_dir, "http://127.0.0.1:1/v1", "fixture", "fixture", 8192,
                                lambda: True, metadata=lambda **v: state.hermes_thread_title(tid, **v))
    relay.start()
    try:
        with httpx.Client(transport=httpx.HTTPTransport(uds=str(relay.socket_path)), trust_env=False) as client:
            response = client.post("http://host/thread-metadata", json={"operation": "rename", "title": "Scoped native name"})
            assert response.status_code == 200
            assert response.json()["result"]["title"] == "Scoped native name"
            assert client.post("http://host/thread-metadata", json={"thread_id": "other", "operation": "rename", "title": "Bad"}).status_code == 409
            assert state.hermes_thread_title(tid)["title"] == "Scoped native name"
        relay.stop_admission()
        with pytest.raises(RuntimeError):
            relay.thread_metadata({"operation": "rename", "title": "After cancellation"})
    finally:
        relay.close()


def test_title_only_change_invalidates_canonical_phone_snapshot(native_titles):
    tid = native_titles
    state.hermes_thread_title(tid, "rename", "Original name")
    before = phone_api._snapshot(tid)
    state.hermes_thread_title(tid, "rename", "New canonical name")
    after = phone_api._snapshot(tid)
    assert after["thread"]["description"] == "New canonical name"
    assert after["thread"]["revision"] != before["thread"]["revision"]
    assert after["messages"] == before["messages"]


def test_contended_rename_does_not_block_web_event_loop(native_titles):
    import asyncio
    import time
    tid = native_titles
    state.set_description(tid, "Current title")
    acquired, release = threading.Event(), threading.Event()
    def hold():
        with state.DESCRIPTION_LOCK:
            acquired.set()
            release.wait(3)
    holder = threading.Thread(target=hold)
    holder.start()
    assert acquired.wait(2)
    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=threads.app), base_url="http://fixture") as client:
            started = time.monotonic()
            pending = asyncio.create_task(client.post(f"/thread/{tid}/rename", data={"description": "Renamed later"}))
            try:
                await asyncio.sleep(.05)
                response = await client.get("/")
                assert response.status_code == 200
                assert time.monotonic() - started < 1
                assert not pending.done()
            finally:
                release.set()
            assert (await pending).status_code == 303
    try:
        asyncio.run(scenario())
    finally:
        release.set()
        holder.join(3)


def test_pending_title_run_cancellation_preserves_answered_task(native_titles):
    tid = native_titles
    parent = threads._create_run(tid, "Make a checklist")
    threads._runs().claim(tid, parent.id)
    threads._runs().transition(tid, parent.id, "success", result="The checklist is ready.")
    state.hermes_thread_title(tid, "propose", "Make a checklist", "derived")
    job = threads._create_run(tid, parent.text, origin="hermes-title")
    threads._set_status(tid, "ready")
    code, outcome = phone_api._cancel_logical_run(tid, job.id)
    assert code == 200 and outcome["outcome"] == "cancelled"
    assert threads._runs().get(tid, parent.id).status == "success"
    assert [row["content"] for row in threads._hermes_messages(tid)] == [
        "Make a checklist", "The checklist is ready."]


def test_user_followup_is_not_steered_into_title_work(native_titles):
    tid = native_titles
    job = threads._create_run(tid, "Earlier opener", origin="hermes-title")
    threads._runs().claim(tid, job.id)
    threads._set_status(tid, "processing", pending_run_id=job.id)
    with threads.browser_authority.fence(threads.MANAGER.root_dir, tid) as authority:
        with threads._RUN_ADMISSION_LOCK:
            run, busy = threads._accept_message_run_locked(
                tid, "A new real user question", browser_state=authority)
    assert busy and run.status == "pending"
    assert run.origin is None and run.interjection_work_id is None


def test_lost_title_worker_does_not_turn_successful_answer_into_error(native_titles, monkeypatch):
    tid = native_titles
    parent = threads._create_run(tid, "Make a checklist")
    threads._runs().claim(tid, parent.id)
    threads._runs().transition(tid, parent.id, "success", result="Done.")
    state.hermes_thread_title(tid, "propose", "Make a checklist", "derived")
    job = threads._create_run(tid, parent.text, origin="hermes-title")
    threads._runs().claim(tid, job.id)
    threads._set_status(tid, "paused", pending_run_id=job.id)
    state._clear_unseen_response(tid)
    monkeypatch.setattr(threads, "_dispatch_pending_after", lambda *_: None)
    threads._execute_hermes_run(threads._runs().get(tid, job.id), user_priority=False)
    assert threads._runs().get(tid, job.id).status == "error"
    assert threads._runs().get(tid, parent.id).status == "success"
    assert threads._get_status(tid)["stage"] == "ready"
    assert threads._hermes_messages(tid)[-1]["content"] == "Done."
    assert not state._has_unseen_response(tid)


def test_teardown_drains_started_metadata_write_before_deletion(native_titles, tmp_path):
    tid = native_titles
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    def write(**value):
        entered.set()
        assert release.wait(3)
        return state.hermes_thread_title(tid, **value)
    relay_dir = tmp_path / "metadata-drain"
    relay_dir.mkdir()
    relay = HermesProviderRelay(relay_dir, "http://127.0.0.1:1/v1", "fixture", "fixture", 8192,
                                lambda: True, metadata=write)
    relay.start()
    responses = []
    def request():
        with httpx.Client(transport=httpx.HTTPTransport(uds=str(relay.socket_path)), trust_env=False) as client:
            responses.append(client.post("http://host/thread-metadata", json={
                "operation": "rename", "title": "Started before teardown"}).status_code)
    worker = threading.Thread(target=request)
    closer = threading.Thread(target=lambda: (relay.close(), closed.set()))
    worker.start()
    try:
        assert entered.wait(2)
        closer.start()
        assert not closed.wait(.1)
        release.set()
        worker.join(3)
        closer.join(3)
        assert closed.is_set() and responses == [200]
        shutil.rmtree(state.MANAGER.thread_dir(tid))
        with pytest.raises(RuntimeError):
            relay.thread_metadata({"operation": "rename", "title": "After deletion"})
        assert not os.path.exists(state.MANAGER.thread_dir(tid))
    finally:
        release.set()
        worker.join(3)
        if closer.ident is not None:
            closer.join(3)
        relay.close()
