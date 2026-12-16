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
        "title": "Old provisional name", "source": "user"}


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






@pytest.mark.parametrize("ending", ["resume", "stop", "cancelled"])
@pytest.mark.parametrize("publication", [False, True])
def test_startup_metadata_waits_for_resume_and_rejects_stop(native_titles, tmp_path, ending, publication):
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
            outcome.append(metadata.propose("New native title", "llm") if publication else metadata.synchronized_exchange())
        except Exception as error:
            outcome.append(error)

    assert relay.request_pause()
    relay.confirm_parked()
    thread = threading.Thread(target=invoke)
    thread.start()
    try:
        thread.join(.1)
        assert thread.is_alive(), "Metadata sync failed instead of waiting at the cooperative boundary"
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
            assert outcome[0] == (None if publication else state.hermes_thread_title(native_titles))
            if publication:
                assert state.hermes_thread_title(native_titles)["title"] == "New native title"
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


def test_hermes_provenance_is_a_simple_source_marker(native_titles):
    import json
    from pathlib import Path
    tid = native_titles
    state.set_description(tid, "Deliberate name")
    assert json.loads(Path(state.MANAGER.thread_dir(tid), "description.meta.json").read_text()) == {"source": "user"}


def test_deep_description_keeps_original_text_and_no_hermes_sidecar(native_titles):
    from pathlib import Path
    tid = state.MANAGER.reserve_visible("deepagents")
    original = "  Deliberate\nmultiline description  "
    state.set_description(tid, original)
    directory = Path(state.MANAGER.thread_dir(tid))
    assert (directory / "description.txt").read_text() == original
    assert not (directory / "description.meta.json").exists()
    assert state.DESCRIPTION_CACHE[tid] == original


def test_previously_hashed_provenance_remains_readable(native_titles):
    import hashlib
    import json
    from pathlib import Path
    tid = native_titles
    directory = Path(state.MANAGER.thread_dir(tid))
    title = "Previously deliberate name"
    (directory / "description.txt").write_text(title)
    (directory / "description.meta.json").write_text(json.dumps({"source": "user", "sha256": hashlib.sha256(title.encode()).hexdigest()}))
    assert state.hermes_thread_title(tid, "propose", "Late title", "llm") == {"title": title, "source": "user"}


@pytest.mark.parametrize("metadata", ["null", "42", "[]", '\"invalid\"', '{"source": []}', '{"source": {}}'])
def test_invalid_provenance_keeps_existing_name_protected(native_titles, metadata):
    from pathlib import Path
    tid = native_titles
    directory = Path(state.MANAGER.thread_dir(tid))
    (directory / "description.txt").write_text("Existing name")
    (directory / "description.meta.json").write_text(metadata)
    assert state.hermes_thread_title(tid, "propose", "Automatic name", "llm") == {"title": "Existing name", "source": "legacy"}


def test_title_normalization_is_idempotent_at_truncation(native_titles):
    tid = native_titles
    title = "a" * 99 + " next word"
    result = state.hermes_thread_title(tid, "rename", title)
    assert result == state.hermes_thread_title(tid)
    assert result["title"] == "a" * 99


@pytest.mark.parametrize("hashed", [False, True])
def test_failed_automatic_text_write_can_retry_native_title(native_titles, monkeypatch, hashed):
    tid = native_titles
    state.set_description_if_absent(tid, "Opening snippet", source="initial")
    if hashed:
        import hashlib, json
        from pathlib import Path
        Path(state.MANAGER.thread_dir(tid), "description.meta.json").write_text(json.dumps({
            "source": "initial", "sha256": hashlib.sha256(b"Opening snippet").hexdigest()}))
    original = state._atomic_write
    def fail_text(path, value, **kwargs):
        if path.endswith("description.txt"):
            raise OSError("synthetic text replacement failure")
        return original(path, value, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(state, "_atomic_write", fail_text)
        with pytest.raises(OSError):
            state.hermes_thread_title(tid, "propose", "Concise native title", "llm")
    assert state.hermes_thread_title(tid)["source"] == "initial"
    assert state.hermes_thread_title(tid, "propose", "Concise native title", "llm") == {
        "title": "Concise native title", "source": "llm"}


@pytest.mark.parametrize("reader", [state.get_cached_description, phone_api._stored_thread_title])
def test_cache_miss_cannot_replace_a_concurrently_published_name(native_titles, monkeypatch, reader):
    import builtins
    import os
    tid = native_titles
    state.set_description(tid, "Old title")
    state.DESCRIPTION_CACHE.clear()
    original = builtins.open
    path = os.path.join(state.MANAGER.thread_dir(tid), "description.txt")
    class ReadThenPublish:
        def __init__(self, source): self.source = source
        def __enter__(self): return self
        def __exit__(self, *args): self.source.close()
        def read(self, *args):
            old = self.source.read(*args)
            state.set_description(tid, "New deliberate title")
            return old
    def race(name, mode="r", *args, **kwargs):
        source = original(name, mode, *args, **kwargs)
        return ReadThenPublish(source) if os.fspath(name) == path and mode == "r" else source
    monkeypatch.setattr(builtins, "open", race)
    assert reader(tid) == "New deliberate title"
    assert state.DESCRIPTION_CACHE[tid] == "New deliberate title"


def test_final_auto_marker_failure_keeps_published_text_and_cache_aligned(native_titles, monkeypatch):
    from pathlib import Path
    tid = native_titles
    state.set_description_if_absent(tid, "Old opening title", source="initial")
    original = state._atomic_write
    marker_writes = []
    def fail_final_marker(path, value, **kwargs):
        if path.endswith("description.meta.json"):
            marker_writes.append(value)
            if len(marker_writes) == 2:
                raise OSError("synthetic final marker failure")
        return original(path, value, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(state, "_atomic_write", fail_final_marker)
        with pytest.raises(OSError):
            state.hermes_thread_title(tid, "propose", "New native title", "llm")
    assert Path(state.MANAGER.thread_dir(tid), "description.txt").read_text() == "New native title"
    assert state.get_cached_description(tid) == phone_api._stored_thread_title(tid) == "New native title"
    assert state.hermes_thread_title(tid)["source"] == "initial"
    assert state.hermes_thread_title(tid, "propose", "New native title", "llm")["source"] == "llm"


@pytest.mark.parametrize("new_thread", [False, True])
def test_first_message_does_not_rewrite_unchanged_initial_marker(native_titles, monkeypatch, new_thread):
    monkeypatch.setattr(threads.HERMES_PREVIEW, "admits", lambda *_: True)
    original = state._atomic_write
    marker_writes = []
    def reject_redundant_marker(path, value, **kwargs):
        if path.endswith("description.meta.json"):
            marker_writes.append(value)
            if len(marker_writes) > 1:
                raise OSError("synthetic redundant marker replacement failure")
        return original(path, value, **kwargs)
    monkeypatch.setattr(state, "_atomic_write", reject_redundant_marker)
    body = "Please help me plan a balcony garden."
    if new_thread:
        tid, run_id, _ = threads.create_thread_with_message_core(body, None, engine="hermes")
        run = threads._runs().get(tid, run_id)
    else:
        tid = native_titles
        with threads.browser_authority.fence(state.MANAGER.root_dir, tid) as authority:
            with threads._RUN_ADMISSION_LOCK:
                run, _ = threads._accept_message_run_locked(tid, body, browser_state=authority)
    assert run.status == "pending" and run.text == body
    assert len(threads._runs().list(tid)) == 1
    assert len(marker_writes) == 1
    assert state.hermes_thread_title(tid) == {"title": body, "source": "initial"}


@pytest.mark.parametrize("case", ["success", "cancelled", "preview-revoked", "worker-error", "failed-result", "container-replaced", "lease-replaced", "teardown-error"])
def test_expired_native_completion_requires_current_authority_and_teardown(native_titles, tmp_path, case):
    from types import SimpleNamespace
    from assist.hermes_runtime import HermesRuntimeManager, HermesRuntimeError, _Turn
    from assist.thread_queue import ThreadAffinityQueue, ThreadHoldExpired
    tid = native_titles
    run = threads._create_run(tid, "An ordinary task")
    threads._runs().claim(tid, run.id)
    if case == "cancelled":
        threads._runs().transition(tid, run.id, "cancelled")
    control = tmp_path / "completion-relay"
    control.mkdir()
    relay = HermesProviderRelay(control, "http://127.0.0.1:1/v1", "fixture", "fixture", 8192, lambda: False)
    relay.start()
    relay.result = {"reply": "Completed ordinary reply", "failed": case == "failed-result"}
    relay.request_pause();relay.confirm_parked()
    container = SimpleNamespace(id="owned-generation")
    stopped = []
    def cleanup(*_args):
        if case == "teardown-error":
            raise RuntimeError("synthetic teardown unconfirmed")
        stopped.append(True)
    sandbox = SimpleNamespace(current_container=lambda _: object() if case == "container-replaced" else container,
                              cleanup_verified=cleanup)
    runtime = HermesRuntimeManager(sandbox_manager=sandbox)
    turn = _Turn(run.work_id, "workspace", control, relay, run.id,
                 (state.MANAGER.root_dir, tid), backend=SimpleNamespace(container=container), paused=True)
    if case == "worker-error":turn.error = RuntimeError("observed worker failure")
    runtime.turns[tid] = turn
    with threads.browser_authority.fence(state.MANAGER.root_dir, tid) as owner:
        owner.begin(run.id, 0);owner.add_generation(run.id, container.id)
        if case == "lease-replaced":
            owner.remove_generation(run.id, container.id);owner.clear(run.id);owner.begin("replacement", 1)
    queue = ThreadAffinityQueue()
    resumed = SimpleNamespace(thread_id=tid, id=run.id, work_id=run.work_id, resume=True)
    try:
        with queue.acquire(tid, before_release=lambda: None) as handle:
            handle.expired = True
            def completed_owner():
                return (case != "preview-revoked" and queue.current_handle() is handle
                        and threads._runs().get(tid, run.id).status == "running")
            def invoke():
                return runtime.run_slice(resumed, work_dir="workspace", agent_dir="unused",
                    thread_scope=(state.MANAGER.root_dir, tid), handle=handle,
                    admitted=lambda: False, completion_allowed=completed_owner)
            if case == "success":
                assert invoke() == "Completed ordinary reply"
                assert stopped and tid not in runtime.turns
            elif case == "teardown-error":
                with pytest.raises(RuntimeError, match="teardown unconfirmed"):invoke()
                assert not stopped
            elif case == "container-replaced":
                with pytest.raises(HermesRuntimeError, match="generation changed"):invoke()
                assert not stopped
            else:
                with pytest.raises(ThreadHoldExpired):invoke()
                assert stopped and tid not in runtime.turns
    finally:
        if tid in runtime.turns:
            sandbox.cleanup_verified = lambda *_: stopped.append(True)
            runtime.stop(tid)
