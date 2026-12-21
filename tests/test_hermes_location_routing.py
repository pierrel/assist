"""Native location routing must settle with its existing generation on expiry."""
from datetime import datetime, timezone
from pathlib import Path
import http.server
import json
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from assist.browser import authority
from assist.hermes_runtime import HermesRuntimeManager
from assist.run_service import RunService


@pytest.fixture
def native_location_setup(tmp_path):
    root = tmp_path / "threads"
    (root / "native").mkdir(parents=True)
    authority.mark_new_thread(str(root), "native")
    fix = {"lat": 12.5, "lon": 34.5, "observed_at": datetime.now(timezone.utc).isoformat()}
    run = RunService(str(root)).create("native", "general-agent", "How far is it?",
                                      location=fix, user_origin=True)
    run = RunService(str(root)).claim("native", run.id)
    with authority.fence(str(root), "native") as state:
        state.begin(run.id, run.admission_sequence)
        state.add_generation(run.id, "fixture")
    released = threading.Event()
    def execute(*_args, **_kwargs):
        released.wait(15)
        return iter(())
    api = SimpleNamespace(exec_create=lambda *_a, **_kw: {"Id": "fixture"},
                          exec_start=execute, exec_inspect=lambda *_a: {"ExitCode": 0})
    backend = SimpleNamespace(container=SimpleNamespace(id="fixture", client=SimpleNamespace(api=api)))
    runtime = HermesRuntimeManager(
        sandbox_manager=SimpleNamespace(get_hermes_sandbox_backend=lambda *_a, **_kw: backend,
            current_container=lambda *_a: backend.container,
            cleanup_verified=lambda *_a: released.set()),
        model_config=lambda: SimpleNamespace(url="http://127.0.0.1:1/v1", api_key="fixture",
                                             model="fixture", context_len=8192))
    try:
        yield runtime, run, str(tmp_path / "workspace"), str(tmp_path / "agent"), (str(root), "native")
    finally:
        released.set()
        runtime.stop("native")


@pytest.fixture
def native_location_runtime(native_location_setup):
    runtime, run, work, agent, scope = native_location_setup
    turn = runtime._start(run, work, agent, scope, lambda: True, ())
    return runtime, turn


def test_expiry_interrupts_bound_native_route_without_later_modes(native_location_runtime, monkeypatch):
    runtime, turn = native_location_runtime
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    calls=[]
    class Backend(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args): pass
        def do_GET(self):
            calls.append(self.path)
            entered.set()
            assert release.wait(12)
            body=json.dumps({"direct":[],"itineraries":[]}).encode()
            try:
                self.send_response(200); self.send_header("Content-Length",str(len(body)))
                self.end_headers(); self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
    server=http.server.ThreadingHTTPServer(("127.0.0.1",0),Backend)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    monkeypatch.setenv("ASSIST_ROUTING_URL",f"http://127.0.0.1:{server.server_port}")
    outcome=[]
    def invoke():
        try:
            with httpx.Client(transport=httpx.HTTPTransport(uds=str(turn.relay.socket_path)),
                              timeout=12,trust_env=False) as client:
                outcome.append(client.post("http://relay/egress",json={"name":"travel",
                    "arguments":{"origin":"CURRENT_LOCATION","destination":"1,2"}}))
        finally:
            finished.set()
    worker=threading.Thread(target=invoke)
    worker.start()
    try:
        assert entered.wait(2), "routing must be in flight before expiry"
        started=time.monotonic()
        runtime.stop("native")
        assert time.monotonic()-started < 2
        assert finished.wait(1)
        assert len(calls)==1, "expiry must not start later travel modes"
        assert not runtime.turns and not turn.relay.operations
        root, tid = turn.thread_scope
        service = RunService(root)
        service.transition(tid, turn.owner_run_id, "error", error="Synthetic expiry")
        following = service.create(tid, "general-agent", "Next invocation", user_origin=True)
        with authority.fence(root, tid) as state:
            state.remove_generation(turn.owner_run_id, "fixture")
            state.clear(turn.owner_run_id)
            state.begin(following.id, following.admission_sequence)
            state.add_generation(following.id, "fixture")
        next_turn = runtime._start(following, turn.work_dir, str(Path(turn.work_dir).parent / "agent"),
                                   turn.thread_scope, lambda: True, ())
        assert next_turn.owner_run_id == following.id
        runtime.stop(tid)
    finally:
        release.set(); worker.join(5)
        server.shutdown(); server.server_close()


@pytest.mark.parametrize("host,delay,budget,max_calls", [
    ("127.0.0.1",0.25,0.6,3),
    ("localhost",0,4,4),
])
def test_routing_modes_share_deadline_and_support_hostnames(
        native_location_runtime, monkeypatch, host, delay, budget, max_calls):
    from assist import hermes_provider_relay as module
    runtime, turn = native_location_runtime
    calls=[]
    class Backend(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args): pass
        def do_GET(self):
            calls.append((self.path,self.headers.get("Host")))
            threading.Event().wait(delay)
            body=b'{"direct":[],"itineraries":[]}'
            try:
                self.send_response(200); self.send_header("Content-Length",str(len(body)))
                self.end_headers(); self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError):pass
    server=http.server.ThreadingHTTPServer(("127.0.0.1",0),Backend)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    monkeypatch.setattr(module,"_ROUTING_SECONDS",budget)
    monkeypatch.setenv("ASSIST_ROUTING_URL",f"http://{host}:{server.server_port}")
    try:
        with httpx.Client(transport=httpx.HTTPTransport(uds=str(turn.relay.socket_path)),
                          timeout=3,trust_env=False) as client:
            response=client.post("http://relay/egress",json={"name":"travel",
                "arguments":{"origin":"CURRENT_LOCATION","destination":"1,2"}})
        assert response.status_code==200
        assert calls and len(calls)<=max_calls
        if host=="localhost":
            assert len(calls)==4 and all(authority.startswith("localhost:") for _,authority in calls)
        assert not turn.relay.connections and not turn.relay.operations
    finally:
        server.shutdown(); server.server_close()


def test_slow_hostname_resolver_is_terminated_and_reaped(monkeypatch):
    from assist import hermes_provider_relay as module
    real_run,real_popen=module.subprocess.run,module.subprocess.Popen
    children=[]
    def tracked(*args,**kwargs):
        child=real_popen(*args,**kwargs); children.append(child); return child
    def delayed(command,**kwargs):
        command=list(command)
        command[3]="import time; time.sleep(10); "+command[3]
        return real_run(command,**kwargs)
    monkeypatch.setattr(module.subprocess,"Popen",tracked)
    monkeypatch.setattr(module.subprocess,"run",delayed)
    started=time.monotonic()
    with pytest.raises(module.HermesRelayError,match="name resolution timed out"):
        module._routing_addresses("localhost",1,0.1)
    assert time.monotonic()-started<1
    assert len(children)==1 and children[0].poll() is not None


@pytest.mark.parametrize("status,body", [(503, b'{}'), (200, b'x' * (2 * 1024 * 1024 + 1))],
                         ids=("http-error", "oversized-body"))
def test_routing_response_closed_before_transport_unregistered(native_location_runtime, monkeypatch, status, body):
    import http.client
    from assist.hermes_provider_relay import HermesRelayError
    _, turn = native_location_runtime
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_): pass
        def do_GET(self):
            self.send_response(status)
            self.send_header('Connection', 'close')
            self.send_header('Content-Length', str(len(body) + 1))
            self.end_headers()
            self.wfile.write(body)
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    closed = []
    original = http.client.HTTPResponse.close
    def close(response):
        if response.fp is not None:
            closed.append(bool(turn.relay.connections))
        return original(response)
    monkeypatch.setattr(http.client.HTTPResponse, 'close', close)
    try:
        with turn.relay.routing() as getter:
            with pytest.raises(HermesRelayError) as retained_error:
                getter(f'http://127.0.0.1:{server.server_port}/plan', {})
            assert retained_error.value is not None
            assert closed and all(closed)
        assert not turn.relay.connections
    finally:
        server.shutdown()
        server.server_close()
        worker.join(2)


@pytest.mark.parametrize('framing,truncated', [
    ('length', False), ('length', True), ('close', False),
    ('chunked', False), ('chunked', True)])
def test_routing_valid_json_requires_complete_http_body(native_location_runtime, framing, truncated):
    from assist.hermes_provider_relay import HermesRelayError
    _, turn = native_location_runtime

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_): pass
        def do_GET(self):
            self.send_response(200)
            if framing == 'length':
                self.send_header('Content-Length', '3' if truncated else '2')
            elif framing == 'chunked':
                self.send_header('Transfer-Encoding', 'chunked')
            self.send_header('Connection', 'close')
            self.end_headers()
            if framing == 'chunked':
                self.wfile.write(b'2\r\n{}\r\n' + (b'' if truncated else b'0\r\n\r\n'))
            else:
                self.wfile.write(b'{}')

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        with turn.relay.routing() as getter:
            if truncated:
                with pytest.raises(HermesRelayError):
                    getter(f'http://127.0.0.1:{server.server_port}/plan', {})
            else:
                assert getter(f'http://127.0.0.1:{server.server_port}/plan', {}) == {}
        assert not turn.relay.connections
    finally:
        server.shutdown(); server.server_close(); worker.join(2)


def test_queue_expiry_blocks_later_route_before_stop_dispatch(native_location_setup, monkeypatch):
    from assist.thread_queue import ThreadAffinityQueue, ThreadHoldExpired
    runtime, run, work, agent, scope = native_location_setup
    started, entered, release_http, stopping, release_stop, completed = [threading.Event() for _ in range(6)]
    errors, responses, calls, handles = [], [], [], []
    original_start, original_stop = runtime._start, runtime.stop
    def start(*args, **kwargs):
        turn = original_start(*args, **kwargs)
        started.set()
        return turn
    def stop(tid):
        stopping.set()
        assert release_stop.wait(4)
        original_stop(tid)
    monkeypatch.setattr(runtime, '_start', start)
    monkeypatch.setattr(runtime, 'stop', stop)
    queue = ThreadAffinityQueue()
    def drive():
        try:
            with queue.acquire('native', hold_timeout_s=1, before_release=lambda: runtime.release_slice('native')) as handle:
                handles.append(handle)
                runtime.run_slice(run, work_dir=work, agent_dir=agent, thread_scope=scope,
                                  handle=handle, admitted=lambda: True)
        except Exception as error:
            errors.append(error)
    driver = threading.Thread(target=drive)
    driver.start()
    assert started.wait(2)
    turn = runtime.turns['native']
    class Backend(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_): pass
        def do_GET(self):
            calls.append(self.path)
            entered.set()
            assert release_http.wait(4)
            body = b'{"direct":[],"itineraries":[]}'
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Backend)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv('ASSIST_ROUTING_URL', f'http://127.0.0.1:{server.server_port}')
    def invoke():
        try:
            with httpx.Client(transport=httpx.HTTPTransport(uds=str(turn.relay.socket_path)), timeout=5, trust_env=False) as client:
                responses.append(client.post('http://relay/egress', json={'name': 'travel',
                    'arguments': {'origin': 'CURRENT_LOCATION', 'destination': '1,2'}}))
        finally:
            completed.set()
    worker = threading.Thread(target=invoke)
    worker.start()
    try:
        assert entered.wait(2)
        assert stopping.wait(2)
        assert handles[0].expired and not turn.relay.stopped
        release_http.set()
        assert completed.wait(2)
        assert len(calls) == 1
        assert responses[0].status_code == 200
    finally:
        release_http.set()
        release_stop.set()
        worker.join(5)
        driver.join(5)
        server.shutdown()
        server.server_close()
    assert len(errors) == 1 and isinstance(errors[0], ThreadHoldExpired)
    assert not driver.is_alive()


def test_resumed_route_uses_new_queue_handle(native_location_runtime, monkeypatch):
    from dataclasses import replace
    from assist.thread_queue import ThreadAffinityQueue
    runtime, turn = native_location_runtime
    queue = ThreadAffinityQueue()
    with queue.acquire('old-slice', hold_timeout_s=0.02, before_release=lambda: None) as old:
        old.cap_timer.join(1)
        assert old.expired
    turn.relay.slice_expired = lambda: old.expired
    assert turn.relay.request_pause()
    turn.relay.confirm_parked()
    turn.paused = True
    run = replace(RunService(turn.thread_scope[0]).get('native', turn.owner_run_id), resume=True)
    resumed = threading.Event()
    original = turn.relay.resume
    def resume():
        original()
        resumed.set()
    monkeypatch.setattr(turn.relay, 'resume', resume)
    results, errors, calls = [], [], []
    def drive():
        try:
            with queue.acquire('native', hold_timeout_s=5, before_release=lambda: runtime.release_slice('native')) as handle:
                results.append(runtime.run_slice(run, work_dir=turn.work_dir,
                    agent_dir=str(Path(turn.work_dir).parent / 'agent'), thread_scope=turn.thread_scope,
                    handle=handle, admitted=lambda: True))
        except Exception as error:
            errors.append(error)
    driver = threading.Thread(target=drive)
    driver.start()
    assert resumed.wait(2)
    assert not turn.relay.slice_expired()
    class Backend(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_): pass
        def do_GET(self):
            calls.append(self.path)
            body = b'{"direct":[],"itineraries":[]}'
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Backend)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv('ASSIST_ROUTING_URL', f'http://127.0.0.1:{server.server_port}')
    try:
        with httpx.Client(transport=httpx.HTTPTransport(uds=str(turn.relay.socket_path)), timeout=3, trust_env=False) as client:
            response = client.post('http://relay/egress', json={'name': 'travel',
                'arguments': {'origin': 'CURRENT_LOCATION', 'destination': '1,2'}})
        assert response.status_code == 200 and len(calls) == 4
        turn.relay.result = {'reply': 'finished', 'failed': False}
        turn.finished.set()
        turn.relay.changed.set()
        driver.join(3)
        assert results == ['finished'] and not errors
    finally:
        turn.finished.set()
        turn.relay.changed.set()
        server.shutdown()
        server.server_close()
        driver.join(5)
