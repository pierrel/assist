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


def test_cold_cache_busy_native_title_reads_canonical_file(native_titles):
    tid = native_titles
    state.set_description(tid, "A saved deliberate title")
    state.DESCRIPTION_CACHE.clear()
    threads._set_status(tid, "processing", pending_message="Unrelated pending text")
    assert state._thread_title(tid) == "A saved deliberate title"


def test_lost_title_worker_preserves_latest_ordinary_error(native_titles, monkeypatch):
    tid = native_titles
    parent = threads._create_run(tid, "Original task")
    threads._runs().claim(tid, parent.id)
    threads._runs().transition(tid, parent.id, "success", result="Done")
    job = threads._create_run(tid, parent.text, origin="hermes-title")
    followup = threads._create_run(tid, "Follow-up task")
    threads._runs().claim(tid, followup.id)
    threads._runs().transition(tid, followup.id, "error", error="Actual task failed")
    threads._runs().claim(tid, job.id)
    threads._set_status(tid, "processing", pending_run_id=job.id)
    monkeypatch.setattr(threads, "_dispatch_pending_after", lambda *_: None)
    threads._execute_hermes_run(threads._runs().get(tid, job.id), user_priority=False)
    status = threads._get_status(tid)
    assert status["stage"] == "error" and status["error"] == "Actual task failed"


def test_cancel_paused_title_successor_does_not_create_unread(native_titles, monkeypatch):
    tid = native_titles
    parent = threads._create_run(tid, "Original task")
    threads._runs().claim(tid, parent.id)
    threads._runs().transition(tid, parent.id, "success", result="Done")
    job = threads._create_run(tid, parent.text, origin="hermes-title")
    threads._runs().claim(tid, job.id)
    threads._runs().transition(tid, job.id, "interrupted")
    successor = threads._create_run(tid, None, resume=True, work_id=job.work_id,
                                    origin="hermes-title", pending_text=job.text)
    threads._set_status(tid, "paused", pending_run_id=successor.id)
    state._clear_unseen_response(tid)
    monkeypatch.setattr(threads, "_dispatch_pending_after", lambda *_: None)
    code, _ = phone_api._cancel_logical_run(tid, successor.id)
    assert code == 200
    assert threads._get_status(tid)["stage"] == "ready"
    assert not state._has_unseen_response(tid)


@pytest.mark.parametrize("title_outcome", ["success", "error"])
def test_terminal_title_startup_keeps_ordinary_outcome(native_titles, monkeypatch, title_outcome):
    tid = native_titles
    parent = threads._create_run(tid, "Original task")
    threads._runs().claim(tid, parent.id)
    threads._runs().transition(tid, parent.id, "error", error="Actual task failed")
    job = threads._create_run(tid, parent.text, origin="hermes-title")
    threads._runs().claim(tid, job.id)
    threads._runs().transition(tid, job.id, title_outcome, error="Auxiliary failed" if title_outcome == "error" else None)
    threads._set_status(tid, "processing", pending_run_id=job.id)
    state._clear_unseen_response(tid)
    monkeypatch.setattr(threads, "_dispatch_pending_after", lambda *_: None)
    monkeypatch.setattr(threads, "_recovery_decision", lambda *_: pytest.fail("No checkpoint recovery for title work"))
    threads.queue_recovery_runs()
    status = threads._get_status(tid)
    assert status["stage"] == "error" and status["error"] == "Actual task failed"
    assert not state._has_unseen_response(tid)


@pytest.mark.parametrize("user_resume", [False, True])
def test_title_waiter_rechecks_user_priority_before_claim(native_titles, monkeypatch, user_resume):
    from contextlib import contextmanager
    from assist.thread_queue import ThreadAffinityQueue
    tid = native_titles
    state.hermes_thread_title(tid, "propose", "A provisional title", "derived")
    job = threads._create_run(tid, "Earlier opener", origin="hermes-title")
    queue = ThreadAffinityQueue()
    acquire = queue.acquire
    users, dispatched = [], []

    @contextmanager
    def acquire_after_user_arrives(*args, **kwargs):
        with acquire(*args, **kwargs) as handle:
            users.append(threads._create_run(
                tid, None if user_resume else "A later real user request",
                resume=user_resume, pending_text="A later real user request" if user_resume else None))
            yield handle

    monkeypatch.setattr(queue, "acquire", acquire_after_user_arrives)
    monkeypatch.setattr(threads, "THREAD_QUEUE", queue)
    monkeypatch.setattr(threads, "_dispatch_pending_after", lambda *a: dispatched.append(a))
    monkeypatch.setattr(threads.HERMES_PREVIEW, "admits", lambda *_: True)
    monkeypatch.setattr(threads.GitLifecycle, "acquire", lambda *_a, **_k: pytest.fail("Unstarted title must defer before checkout"))
    threads._execute_hermes_run(job, user_priority=False)
    assert threads._runs().get(tid, job.id).status == "pending"
    assert threads._runs().get(tid, users[0].id).status == "pending"
    assert dispatched == [(tid, job.id)]


@pytest.mark.parametrize("owner_state", ["pending", "running"])
def test_title_cleanup_cannot_overwrite_newer_ordinary_owner(native_titles, owner_state):
    tid = native_titles
    ordinary = threads._create_run(tid, "A new ordinary task")
    if owner_state == "running":
        threads._runs().claim(tid, ordinary.id)
    threads._set_status(tid, "processing", pending_run_id=ordinary.id,
                        pending_message=ordinary.text)
    before = threads._get_status(tid)
    with threads._RUN_ADMISSION_LOCK:
        threads._restore_hermes_title_status(tid)
    assert threads._get_status(tid) == before


def test_skipped_title_restores_owned_stale_busy_status(native_titles, monkeypatch):
    tid = native_titles
    parent = threads._create_run(tid, "Answered task")
    threads._runs().claim(tid, parent.id)
    threads._runs().transition(tid, parent.id, "success", result="Done")
    job = threads._create_run(tid, parent.text, origin="hermes-title")
    state.set_description(tid, "A deliberate name already saved")
    threads._set_status(tid, "processing", pending_run_id=job.id)
    state._clear_unseen_response(tid)
    monkeypatch.setattr(threads, "_dispatch_pending_after", lambda *_: None)
    threads._execute_hermes_run(job, user_priority=False)
    assert threads._runs().get(tid, job.id).status == "success"
    assert threads._get_status(tid)["stage"] == "ready"
    assert not state._has_unseen_response(tid)


def test_multiple_titles_dispatch_egress_instead_of_each_other(native_titles, monkeypatch):
    tid = native_titles
    titles = [threads._create_run(tid, "Earlier task", origin="hermes-title") for _ in range(2)]
    egress = threads._create_run(tid, "Approved destination", origin="egress")
    scheduled = []
    monkeypatch.setattr(threads._RESUME_SCHEDULER, "submit", lambda rid, *_a, **_k: scheduled.append(rid))
    for title in titles:
        threads._dispatch_pending_after(tid, title.id)
    assert scheduled == [egress.id, egress.id]


def test_consumed_followup_receipt_does_not_hide_failed_owner(native_titles):
    from assist.hermes_steering import offer_followups
    tid = native_titles
    owner = threads._create_run(tid, "Ordinary task", user_origin=True)
    threads._runs().claim(tid, owner.id)
    receipt = threads._create_run(tid, "A consumed follow-up", user_origin=True,
                                  interjection_work_id=owner.work_id)
    with threads._RUN_ADMISSION_LOCK:
        assert offer_followups(threads._runs(), owner, threads._runs().list(tid), [receipt.id]) == []
        threads._runs().transition(tid, owner.id, "error", error="Owning ordinary task failed")
        threads._restore_hermes_title_status(tid)
    assert threads._runs().get(tid, receipt.id).consumed_by == owner.id
    status = threads._get_status(tid)
    assert status["stage"] == "error" and status["error"] == "Owning ordinary task failed"


@pytest.mark.parametrize("value", ["\u200b", "\x00\u202e\ufeff"])
def test_native_empty_after_sanitation_keeps_canonical_name(native_titles, value):
    tid = native_titles
    state.set_description(tid, "A deliberate existing name")
    for write in [lambda: state.hermes_thread_title(tid, "rename", value),
                  lambda: state.set_description(tid, value)]:
        with pytest.raises(ValueError, match="empty"):
            write()
        assert state.hermes_thread_title(tid) == {"title": "A deliberate existing name", "source": "user"}


def test_native_sanitation_matches_pinned_character_rules(native_titles):
    value = "  Garden\u200b\x00\u202e  plan\ud800\t next  "
    expected = "Garden plan\ufffd next"
    assert state.hermes_thread_title(native_titles, "rename", value)["title"] == expected
    assert state.hermes_thread_title(native_titles)["title"] == expected


def test_web_native_rename_sanitizes_before_bound_and_rejects_empty(native_titles):
    import asyncio
    tid = native_titles
    state.set_description(tid, "Existing name")

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=threads.app),
                                     base_url="http://fixture") as client:
            for value in ["", " ", "\u200b", "\x00\u202e"]:
                response = await client.post(f"/thread/{tid}/rename", data={"description": value})
                assert response.status_code == 422
                assert "current title was kept" in response.json()["detail"]
                assert state.hermes_thread_title(tid)["title"] == "Existing name"
            value = "\u200b" * 150 + "  Garden\x00  plan  "
            response = await client.post(f"/thread/{tid}/rename", data={"description": value})
            assert response.status_code == 303
            assert state.hermes_thread_title(tid) == {"title": "Garden plan", "source": "user"}
    asyncio.run(scenario())


def test_title_cleanup_orders_logical_work_not_physical_resume_rows(native_titles):
    tid = native_titles
    owner = threads._create_run(tid, "An older ordinary task", user_origin=True)
    threads._runs().claim(tid, owner.id)
    follower = threads._create_run(tid, "A later unconsumed follow-up", user_origin=True,
                                  interjection_work_id=owner.work_id)
    threads._runs().transition(tid, owner.id, "interrupted")
    resumed = threads._create_run(tid, None, resume=True, work_id=owner.work_id,
                                  user_event_id=owner.user_event_id, pending_text=owner.text)
    threads._runs().claim(tid, resumed.id)
    threads._runs().transition(tid, resumed.id, "success", result="Older task answered")
    threads._runs().claim(tid, follower.id)
    threads._runs().transition(tid, follower.id, "error", error="Later follow-up failed")
    with threads._RUN_ADMISSION_LOCK:
        threads._restore_hermes_title_status(tid)
    status = threads._get_status(tid)
    assert status["stage"] == "error" and status["error"] == "Later follow-up failed"


def test_restart_uses_actual_fair_paused_title_successor(native_titles, monkeypatch):
    from types import SimpleNamespace
    from assist.thread_queue import ThreadAffinityQueue, ThreadPauseRequested
    tid = native_titles
    parent = threads._create_run(tid, "An already answered task")
    threads._runs().claim(tid, parent.id)
    threads._runs().transition(tid, parent.id, "success", result="Done")
    state.hermes_thread_title(tid, "propose", "An answered task", "derived")
    title = threads._create_run(tid, parent.text, origin="hermes-title")

    def pause(*_a, **_k):
        raise ThreadPauseRequested()

    monkeypatch.setattr(threads, "THREAD_QUEUE", ThreadAffinityQueue())
    monkeypatch.setattr(threads, "_HERMES_RUNTIME", SimpleNamespace(
        run_slice=pause, release_slice=lambda *_: None, stop_work=lambda *_: True))
    monkeypatch.setattr(threads.HERMES_PREVIEW, "admits", lambda *_: True)
    monkeypatch.setattr(threads._RESUME_SCHEDULER, "reserve", lambda rid, *_a, **_k: rid)
    monkeypatch.setattr(threads._RESUME_SCHEDULER, "commit", lambda *_: None)
    threads._execute_hermes_run(title, user_priority=False)
    before = threads._runs().list(tid)
    successor = next(run for run in before if run.work_id == title.work_id and run.resume)
    produced = threads._get_status(tid)
    assert produced["stage"] == "paused"
    scheduled = []
    monkeypatch.setattr(threads._RESUME_SCHEDULER, "submit", lambda rid, *_a, **_k: scheduled.append(rid))
    monkeypatch.setattr(threads, "_recovery_decision", lambda *_: pytest.fail("Answered opener reached checkpoint replay"))
    threads.queue_recovery_runs()
    assert scheduled == [successor.id]
    assert threads._runs().list(tid) == before
    assert produced["pending_run_id"] == successor.id


@pytest.mark.parametrize("ending", ["resume", "stop", "cancelled"])
def test_startup_metadata_waits_for_resume_and_rejects_stop(native_titles, tmp_path, ending):
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location("metadata_worker_fixture", Path(__file__).parents[1] / "assist/hermes_runtime/worker.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    directory = tmp_path / "paused-metadata"
    directory.mkdir()
    allowed = {"value": True}
    relay = HermesProviderRelay(directory, "http://127.0.0.1:1/v1", "fixture", "fixture", 8192,
                                lambda: allowed["value"], metadata=lambda **v: state.hermes_thread_title(native_titles, **v))
    relay.start()
    worker._CONTROL = str(relay.socket_path)
    database = SimpleNamespace(get_compression_tip=lambda value: value, get_session=lambda *_: None)
    metadata = worker._ThreadMetadata(database, "synthetic-session")
    outcome = []

    def invoke():
        try:
            outcome.append(getattr(metadata, "startup", metadata.exchange)())
        except Exception as error:
            outcome.append(error)

    assert relay.request_pause()
    relay.confirm_parked()
    thread = threading.Thread(target=invoke)
    thread.start()
    try:
        thread.join(.1)
        assert thread.is_alive(), "Startup sync failed instead of waiting at the cooperative boundary"
        if ending == "stop":
            relay.stop_admission()
        else:
            allowed["value"] = ending != "cancelled"
            relay.resume()
        thread.join(3)
        assert not thread.is_alive()
        assert len(outcome) == 1
        if ending != "resume":
            assert isinstance(outcome[0], httpx.HTTPStatusError)
        else:
            assert outcome[0] == state.hermes_thread_title(native_titles)
    finally:
        relay.stop_admission()
        thread.join(3)
        relay.close()


@pytest.mark.parametrize("new_thread", [False, True])
@pytest.mark.parametrize("body,expected", [
    ("\u200b\nPlease help me plan a balcony garden.", "Please help me plan a balcony garden."),
    ("Please help me plan a balcony garden.", "Please help me plan a balcony garden."),
    ("First visible line\nA second line", "First visible line"),
    ("\u200b", "Hermes thread"),
])
def test_provisional_title_does_not_reject_initial_message(native_titles, monkeypatch, new_thread, body, expected):
    monkeypatch.setattr(threads.HERMES_PREVIEW, "admits", lambda *_: True)
    before = set(state.MANAGER.list())
    if new_thread:
        tid, run_id, selected = threads.create_thread_with_message_core(body, None, engine="hermes")
        assert selected is None
        assert set(state.MANAGER.list()) - before == {tid}
        run = threads._runs().get(tid, run_id)
    else:
        tid = native_titles
        with threads.browser_authority.fence(state.MANAGER.root_dir, tid) as authority:
            with threads._RUN_ADMISSION_LOCK:
                run, _ = threads._accept_message_run_locked(tid, body, browser_state=authority)
        assert set(state.MANAGER.list()) == before
    assert run.text == body and run.status == "pending"
    assert len(threads._runs().list(tid)) == 1
    assert state.hermes_thread_title(tid) == {"title": expected, "source": "initial"}


def test_pi_initial_title_semantics_are_unchanged():
    assert threads._pi_initial_description("\u200b\nA visible question") == "\u200b"
    assert threads._pi_initial_description("First line\nSecond line") == "First line"
