"""Real shared WebSocket admission with native and voice application bounds."""
import json
import runpy
import socket
import threading
from types import SimpleNamespace

import pytest
import uvicorn
from websockets.sync.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from manage.web import app, state, native_browser
from manage.voice import wire


@pytest.fixture
def transport(monkeypatch, tmp_path):
    configs = []
    with monkeypatch.context() as entry:
        entry.setattr(state, 'ROOT', str(tmp_path))
        entry.delenv('ASSIST_SSL_CERT', raising=False)
        entry.delenv('ASSIST_SSL_KEY', raising=False)
        def configured(server):
            configs.append(server.config)
            server.started = True
        entry.setattr(uvicorn.Server, 'run', configured)
        runpy.run_module('manage.web', run_name='__main__')
    config = configs[0]
    config.app = app
    config.lifespan = 'off'
    config.log_level = 'error'
    listener = socket.socket()
    listener.bind(('127.0.0.1', 0))
    address = 'ws://127.0.0.1:' + str(listener.getsockname()[1])
    ready = threading.Event()
    class Server(uvicorn.Server):
        async def startup(self, *args, **kwargs):
            await super().startup(*args, **kwargs)
            ready.set()
    server = Server(config)
    worker = threading.Thread(target=lambda: server.run(sockets=[listener]))
    worker.start()
    assert ready.wait(3)
    try:
        yield address
    finally:
        server.should_exit = True
        worker.join(5)
        listener.close()
        assert not worker.is_alive()


@pytest.mark.parametrize('size', [4096, 5120, 65536, 65537])
def test_actual_native_handler_receives_up_to_its_bound(transport, monkeypatch, size):
    written, closed = threading.Event(), threading.Event()
    received = []
    stream = SimpleNamespace(read=lambda: (closed.wait(5), b'')[-1],
                             write=lambda data: (received.append(data), written.set()),
                             close=closed.set)
    monkeypatch.setenv('ASSIST_PHONE_API_TOKEN', 'synthetic-native')
    monkeypatch.setattr(native_browser, '_thread_dir', lambda _: '/synthetic')
    monkeypatch.setattr(native_browser.hermes_display, 'attach', lambda *_: stream)
    monkeypatch.setattr(native_browser.hermes_display, 'detach', lambda *_: stream.close())
    headers = {'Authorization':'Bearer synthetic-native', 'X-Browser-Attachment':'synthetic'}
    with connect(transport + '/api/v1/phone/threads/thread/browser/native/stream',
                 additional_headers=headers, compression=None, proxy=None, close_timeout=2) as remote:
        payload = b'x' * size
        remote.send(payload)
        if size <= 65536:
            assert written.wait(2)
            assert b''.join(received) == payload
        else:
            with pytest.raises(ConnectionClosed) as error:
                remote.recv(timeout=2)
            assert error.value.rcvd.code == 1009
            assert not received
            # Admission refusal is already observed. Wake the fake producer for fixture teardown.
            closed.set()
    assert closed.wait(3)


@pytest.mark.parametrize('invalid', ['text', 'pcm'])
def test_voice_keeps_own_control_and_pcm_limits(transport, monkeypatch, invalid):
    monkeypatch.setenv('ASSIST_VOICE_SECRET', 'synthetic-voice')
    wire._release_call()
    def echo(_ring, buffers):
        buffers.outbound.put({'type':'answer'})
        try:
            while True:
                data = buffers.inbound.get()
                if isinstance(data, bytes):
                    buffers.outbound.put(data)
        except wire.BufferClosed:
            return
    wire.configure_call_runner(echo)
    try:
        with pytest.raises(InvalidStatus) as denied:
            connect(transport + '/call', proxy=None)
        assert denied.value.response.status_code == 403
        with connect(transport + '/call', additional_headers={
                'Authorization':'Bearer synthetic-voice'}, compression=None, proxy=None) as remote:
            remote.send(json.dumps({'type':'ring','call_id':'synthetic','caller':'+15555550100'}))
            assert json.loads(remote.recv(timeout=2))['type'] == 'answer'
            prefix = '{"type":"future","padding":"'
            control = prefix + 'x' * (4096 - len(prefix) - 2) + '"}'
            assert len(control.encode()) == wire.MAX_WS_MESSAGE_BYTES
            remote.send(control)
            remote.send(b'\0' * wire.PCM_FRAME_BYTES)
            assert remote.recv(timeout=2) == b'\0' * 640
            remote.send(control + ' ' if invalid == 'text' else b'\0' * 641)
            with pytest.raises(ConnectionClosed) as rejected:
                remote.recv(timeout=3)
            assert rejected.value.rcvd.code == 1008
    finally:
        wire.configure_call_runner(None)
        wire._release_call()
