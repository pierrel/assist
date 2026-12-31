"""Native release proof and retirement share one generation critical section."""
import threading
from types import SimpleNamespace

import pytest

from assist.hermes_runtime import HermesRuntimeManager
from assist.thread_queue import ThreadAffinityQueue


@pytest.mark.parametrize('backend_available,redirect', [(False,None),(True,None),(True,'hermes'),(True,'bot-desktop'),(True,'leaf')])
def test_fresh_backend_discards_only_retired_display_socket_before_worker(tmp_path, monkeypatch, backend_available, redirect):
    import socket
    import tempfile
    from pathlib import Path
    from assist import hermes_runtime
    with tempfile.TemporaryDirectory(prefix='native-profile-') as directory:
        agent = Path(directory) / 'agent'
        agent.mkdir()
        foreign = Path(directory) / 'foreign'
        foreign.mkdir()
        if redirect == 'hermes':
            (agent / 'hermes').symlink_to(foreign, target_is_directory=True)
        elif redirect == 'bot-desktop':
            (agent / 'hermes').mkdir()
            (agent / 'hermes/bot-desktop').symlink_to(foreign, target_is_directory=True)
        screen = agent / 'hermes/bot-desktop/rfb.sock'
        screen.parent.mkdir(parents=True, exist_ok=True)
        target = foreign / 'rfb.sock' if redirect == 'leaf' else screen.resolve()
        with socket.socket(socket.AF_UNIX) as stale:
            stale.bind(str(target))
        if redirect == 'leaf':
            screen.symlink_to(target)
        assert screen.is_socket()
        events = []
        class API:
            def exec_create(self, *_a, **_kw):
                events.append(('worker sees old socket', screen.exists()))
                return {'Id': 'synthetic-exec'}
            def exec_start(self, *_a, **_kw): return []
            def exec_inspect(self, *_a): return {'ExitCode': 0}
        container = SimpleNamespace(id='new-generation', client=SimpleNamespace(api=API()))
        def backend(*_a, **_kw):
            assert screen.is_socket(), 'Do not remove profile state before backend admission'
            return SimpleNamespace(container=container) if backend_available else None
        class Relay:
            def __init__(self, *_a, **_kw):
                self.server = SimpleNamespace(server_close=lambda: None)
                self.changed = threading.Event()
            def start(self): pass
            def stop_admission(self): pass
            def close(self): pass
        monkeypatch.setattr(hermes_runtime, 'HermesProviderRelay', Relay)
        manager = HermesRuntimeManager(sandbox_manager=SimpleNamespace(get_hermes_sandbox_backend=backend,
            cleanup_verified=lambda *_a: events.append(('backend stopped',True))),
            model_config=lambda: SimpleNamespace(url='http://127.0.0.1:9',api_key='synthetic',model='synthetic',context_len=4096))
        run = SimpleNamespace(thread_id='synthetic',work_id='work',id='run',text='Read a local file',rider=None,
                              origin='manual-web')
        if not backend_available:
            with pytest.raises(hermes_runtime.HermesRuntimeError, match='sandbox is unavailable'):
                manager._start(run,str(tmp_path),str(agent),('synthetic-root','synthetic'),lambda:False,())
            assert screen.is_socket() and not events
        elif redirect:
            try:
                with pytest.raises((OSError, hermes_runtime.HermesRuntimeError)):
                    manager._start(run,str(tmp_path),str(agent),('synthetic-root','synthetic'),lambda:False,())
            finally:
                assert target.is_socket(), 'A redirected foreign socket must survive'
            assert screen.is_socket()
            assert events == [('backend stopped',True)] and not manager.turns
            from assist import hermes_display
            assert hermes_display.offer(manager, 'synthetic') is None
        else:
            turn = manager._start(run,str(tmp_path),str(agent),('synthetic-root','synthetic'),lambda:False,())
            assert turn.finished.wait(2) and turn.error is None
            assert events == [('worker sees old socket', False)]
            assert not screen.exists()
            manager.turns.clear()
            import shutil
            shutil.rmtree(turn.control_dir)


def test_retired_socket_cleanup_accepts_missing_fresh_profile_and_preserves_leaf_symlink(tmp_path):
    from assist.hermes_runtime import _discard_retired_display_socket
    _discard_retired_display_socket(tmp_path)
    desktop = tmp_path / 'hermes/bot-desktop'
    desktop.mkdir(parents=True)
    _discard_retired_display_socket(tmp_path)
    foreign = tmp_path / 'foreign'
    foreign.write_text('preserve')
    (desktop / 'rfb.sock').symlink_to(foreign)
    with pytest.raises(RuntimeError, match='cannot be a symbolic link'):
        _discard_retired_display_socket(tmp_path)
    assert (desktop / 'rfb.sock').is_symlink() and foreign.read_text() == 'preserve'


def test_paused_proof_serializes_retirement_before_competitor_admission(tmp_path):
    inspecting = threading.Event()
    finish_inspection = threading.Event()
    retiring = threading.Event()
    removed = threading.Event()
    errors = []
    def parked():
        inspecting.set()
        assert finish_inspection.wait(2)
        if removed.is_set():
            raise RuntimeError("generation disappeared during paused proof")
        return True
    class Relay:
        parked = property(lambda self: parked())
        connections = {}
        def stop_admission(self): pass
        def close(self): pass
    container = SimpleNamespace()
    manager = HermesRuntimeManager(sandbox_manager=SimpleNamespace(
        cleanup_verified=lambda *_args: removed.set()))
    control = tmp_path / "control"
    control.mkdir()
    manager.turns["native"] = SimpleNamespace(human=None, work_id="work", work_dir="workspace", paused=True,
        backend=SimpleNamespace(container=container), control_dir=control,
        relay=Relay())
    queue = ThreadAffinityQueue()
    def release():
        try:
            with queue.acquire("native", before_release=lambda: manager.release_slice("native")):
                pass
        except Exception as error:
            errors.append(error)
    def retire():
        retiring.set()
        manager.retire("native")
    first = threading.Thread(target=release)
    second = threading.Thread(target=retire)
    first.start()
    try:
        assert inspecting.wait(2)
        second.start()
        assert retiring.wait(2)
        assert not removed.wait(0.1), "retirement overtook the in-flight paused proof"
    finally:
        finish_inspection.set()
        first.join(2)
        if second.ident is not None:
            second.join(2)
    assert not first.is_alive() and not second.is_alive()
    assert errors == [] and removed.is_set()
    assert queue.current_handle() is None
    with queue.acquire("competitor", wait_timeout_s=0.01):
        pass


@pytest.mark.parametrize("failure", ["relay", "map"])
def test_retirement_retry_keeps_verified_container_stop_after_cleanup_failure(
        tmp_path, monkeypatch, failure):
    from assist.sandbox_manager import SandboxManager
    from assist import sandbox_expiry

    work_dir = str(tmp_path / "workspace")
    control = tmp_path / "control"
    control.mkdir()
    stopped = []
    container = SimpleNamespace(id="private-generation", kill=lambda: stopped.append("kill"),
                                wait=lambda **_kwargs: stopped.append("wait"))
    monkeypatch.setattr(SandboxManager, "_containers", {work_dir: container})
    monkeypatch.setattr(SandboxManager, "_generation_owners", {})
    monkeypatch.setattr(SandboxManager, "_egress_client_ips", {})
    monkeypatch.setattr(sandbox_expiry, "cancel", lambda _generation: None)
    drain_attempts = []

    def close():
        drain_attempts.append(True)
        if failure == "relay" and len(drain_attempts) == 1:
            raise RuntimeError("fixture cleanup unconfirmed")

    map_path = tmp_path / "maps" / "client-map.json"
    if failure == "map":
        map_path.parent.mkdir()
        map_path.write_text("[]")
        monkeypatch.setattr(SandboxManager, "_egress_client_ips", {
            work_dir: (str(map_path.parent), "172.30.0.2", container.id)})

    runtime = HermesRuntimeManager()
    runtime.turns["native"] = SimpleNamespace(
        human=None, backend=SimpleNamespace(container=container), work_dir=work_dir,
        control_dir=control, relay=SimpleNamespace(stop_admission=lambda: None, close=close))
    with pytest.raises(RuntimeError if failure == "relay" else ValueError,
                       match="cleanup unconfirmed" if failure == "relay" else "invalid proxy client map"):
        runtime.retire("native")
    assert "native" in runtime.turns
    assert (SandboxManager.current_container(work_dir) is container) == (failure == "map")
    if failure == "map":
        map_path.write_text("{}")
    runtime.retire("native")
    assert "native" not in runtime.turns
    assert stopped == ["kill", "wait"] * (2 if failure == "map" else 1)
    assert len(drain_attempts) == (1 if failure == "map" else 2)
    assert not control.exists()


def test_model_revocation_keeps_cleanup_owner_and_rejects_other_work():
    closed = []
    runtime = HermesRuntimeManager()
    turn = SimpleNamespace(work_id="original", relay=SimpleNamespace(
        close=lambda *, drain_egress=True: closed.append(drain_egress)))
    runtime.turns["native"] = turn
    assert not runtime.revoke_model("native", "unrelated")
    assert not closed and runtime.turns["native"] is turn
    assert runtime.revoke_model("native", "original")
    assert closed == [False] and runtime.turns["native"] is turn
