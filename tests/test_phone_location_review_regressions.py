"""Deterministic regressions at cached-location admission/recovery boundaries."""
from datetime import datetime, timedelta, timezone
import json

import pytest

from assist.location import LocationSnapshot
from assist.hermes_runtime import HermesRuntimeManager
from assist.thread_queue import ThreadAffinityQueue
from manage.web import phone_api, threads
from tests.test_phone_api import _real_run_admission, _client, _auth
from tests.test_hermes_steering import owner_and_followers, receipt_database
from tests.test_web_hermes import hermes_threads


@pytest.mark.parametrize("endpoint", ["/api/v1/phone/threads", "/api/v1/phone/threads/thread-a/messages"])
@pytest.mark.parametrize("location", ['{"lat":12.5,"lon":34.5}', '{"lat":NaN,"lon":34.5,"observed_at":"2026-12-16T12:00:00Z"}'])
def test_invalid_phone_location_is_422_without_coordinate_echo(tmp_path, monkeypatch, endpoint, location):
    _real_run_admission(tmp_path, monkeypatch)
    response = _client(monkeypatch).post(endpoint,
        headers={**_auth(), "Idempotency-Key": "invalid-location-review", "Content-Type": "application/json"},
        content='{"message":"hello","location":'+location+'}')
    assert response.status_code == 422
    assert "12.5" not in response.text and "34.5" not in response.text


def test_browser_same_coordinates_with_new_timestamp_still_interject(tmp_path, monkeypatch):
    service, _ = _real_run_admission(tmp_path, monkeypatch)
    first = LocationSnapshot(12.5, 34.5, datetime.now(timezone.utc)-timedelta(seconds=1))
    owner, _ = threads._accept_message_run("thread-a", "First browser message", location=first)
    owner = service.claim("thread-a", owner.id)
    monkeypatch.setattr(threads, "_get_status", lambda _: {"stage": "processing"})
    monkeypatch.setattr(threads, "_TURN_INTERJECTION", {"thread-a": {"run_id": owner.id}})
    follower, _ = threads._accept_message_run("thread-a", "Browser follow-up",
        location=LocationSnapshot(first.lat, first.lon, datetime.now(timezone.utc)))
    assert [item.id for item in threads._pending_run_records("thread-a")] == [follower.id]


def _changed_phone_follower(hermes_threads):
    tid, owner, _ = owner_and_followers(hermes_threads, count=0)
    follower, _ = threads._accept_message_run(tid, "Where am I now?",
        location=LocationSnapshot(12.5, 34.5, datetime.now(timezone.utc)),
        dispatch_key="phone:changed-location-review")
    assert threads._hermes_steering(owner) == []
    return tid, owner, follower


def test_unoffered_changed_fix_is_not_consumed_by_matching_receipt(hermes_threads):
    tid, owner, follower = _changed_phone_follower(hermes_threads)
    receipt_database(tid, owner, [follower.id])
    threads._reconcile_hermes_steering(tid)
    assert threads._runs().get(tid, follower.id).status == "pending"


def test_unoffered_changed_fix_runs_despite_unreadable_unrelated_receipts(hermes_threads, monkeypatch):
    hermes_threads.set_enabled(True)
    tid, owner, follower = _changed_phone_follower(hermes_threads)
    receipt_database(tid, owner, []).write_bytes(b"Synthetic unreadable old receipts")
    threads._runs().transition(tid, owner.id, "success", result="Original completed")
    calls=[]
    runtime = HermesRuntimeManager()
    monkeypatch.setattr(runtime, "run_slice", lambda run, **kwargs: calls.append(run.location) or "Own fix used")
    monkeypatch.setattr(threads, "_HERMES_RUNTIME", runtime)
    monkeypatch.setattr(threads, "THREAD_QUEUE", ThreadAffinityQueue())
    threads._execute_run(follower.id, tid)
    result = threads._runs().get(tid, follower.id)
    assert result.status == "success" and result.consumed_by is None
    assert calls == [follower.location]


def test_ack_without_peek_does_not_expose_new_native_tickets(hermes_threads):
    tid, owner, _ = owner_and_followers(hermes_threads, count=0)
    follower, _ = threads._accept_message_run(tid, "Not polled yet")
    assert threads._hermes_steering(owner, [follower.id], peek=False) == []
    actual = threads._runs().get(tid, follower.id)
    assert actual.status == "pending" and actual.steering_offered is False
    receipt_database(tid, owner, [follower.id])
    threads._reconcile_hermes_steering(tid)
    assert threads._runs().get(tid, follower.id).status == "pending"


def test_legacy_exposure_metadata_keeps_receipt_reconciliation(hermes_threads):
    from pathlib import Path
    tid, owner, followers = owner_and_followers(hermes_threads, count=1)
    path = Path(threads.MANAGER.thread_dir(tid)) / "runs.json"
    records = json.loads(path.read_text())
    for record in records:
        record.pop("steering_offered", None)
    path.write_text(json.dumps(records))
    receipt_database(tid, owner, [followers[0].id])
    threads._reconcile_hermes_steering(tid)
    assert threads._runs().get(tid, followers[0].id).status == "success"


def test_equivalent_offset_fix_does_not_split_phone_steering():
    from types import SimpleNamespace
    from assist.location import changes_saved_phone_location
    owner = SimpleNamespace(location={"lat": 12.5, "lon": 34.5,
                                      "observed_at": "2026-12-16T12:00:00+00:00"})
    candidate = SimpleNamespace(location={**owner.location, "observed_at": "2026-12-16T04:00:00-08:00"},
                                dispatch_key="phone:offset-control")
    assert not changes_saved_phone_location(candidate, owner)
    candidate.location["observed_at"] = "2026-12-16T04:00:01-08:00"
    assert changes_saved_phone_location(candidate, owner)


@pytest.mark.parametrize("name,arguments", [
    ("travel", {"origin": [], "destination": "Station"}),
    ("directions", {"origin": "Station", "destination": {}, "mode": "walk"}),
    ("directions", {"origin": "Station", "destination": "Park", "mode": None}),
])
def test_native_route_rejects_nontext_before_transport(name, arguments):
    from assist.location import native_location_tools
    def routing():
        raise AssertionError("invalid arguments must not acquire routing transport")
    tools = {tool.__name__: tool for tool in native_location_tools(None, routing)}
    assert "must be text" in tools[name](**arguments)


def test_message_replay_rejects_explicit_changed_fix_but_accepts_omission(tmp_path, monkeypatch):
    _real_run_admission(tmp_path, monkeypatch)
    client = _client(monkeypatch)
    headers = {**_auth(), "Idempotency-Key": "same-observation-retry"}
    path = "/api/v1/phone/threads/thread-a/messages"
    fix = {"lat": 12.5, "lon": 34.5, "observed_at": "2026-12-16T12:00:00+00:00"}
    assert client.post(path, headers=headers, json={"message": "Where am I?", "location": fix}).status_code == 200
    equivalent = {**fix, "observed_at": "2026-12-16T04:00:00-08:00"}
    assert client.post(path, headers=headers, json={"message": "Where am I?", "location": equivalent}).status_code == 200
    assert client.post(path, headers=headers, json={"message": "Where am I?", "location": {**fix, "lat": 13.5}}).status_code == 409
    assert client.post(path, headers=headers, json={"message": "Where am I?"}).status_code == 200


def test_create_replay_rejects_explicit_changed_fix_but_accepts_omission(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from manage.web import state
    key = "first-observation-retry"
    tid = phone_api._phone_thread_id(key)
    (tmp_path / tid).mkdir()
    monkeypatch.setattr(state.MANAGER, "root_dir", str(tmp_path))
    monkeypatch.setattr(state.MANAGER, "thread_dir", lambda _: str(tmp_path / tid))
    monkeypatch.setattr(phone_api, "read_thread_engine", lambda _: SimpleNamespace(name="deepagents"))
    monkeypatch.setattr(state, "_get_status", lambda _: {"stage": "idle"})
    fix = {"lat": 12.5, "lon": 34.5, "observed_at": "2026-12-16T12:00:00+00:00"}
    replay = SimpleNamespace(id="accepted", text="Where am I?", status="pending", location=fix)
    monkeypatch.setattr(phone_api, "_find_dispatch", lambda *_: replay)
    assert phone_api._create_and_submit(phone_api._CreateThread(message="Where am I?"), key)[3]
    assert phone_api._create_and_submit(phone_api._CreateThread.model_validate_json(json.dumps({"message": "Where am I?", "location": fix})), key)[3]
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as failure:
        phone_api._create_and_submit(phone_api._CreateThread.model_validate_json(json.dumps({"message": "Where am I?", "location": {**fix, "lon": 35.5}})), key)
    assert failure.value.status_code == 409


@pytest.mark.parametrize("status", [200, 503])
def test_real_routing_response_does_not_log_private_observation(tmp_path, monkeypatch, caplog, status):
    import http.server
    import threading
    from langchain_core.runnables.config import set_config_context
    from assist import tools
    from assist.location import LOCATION_CONTEXT_KEY
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_): pass
        def do_GET(self):
            body = b'{"direct":[],"itineraries":[]}'
            self.send_response(status)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    monkeypatch.setenv('ASSIST_ROUTING_URL', f'http://127.0.0.1:{server.server_port}')
    fix = LocationSnapshot(12.5, 34.5, datetime.now(timezone.utc))
    try:
        with set_config_context({'configurable': {LOCATION_CONTEXT_KEY: fix}}) as context:
            result = context.run(tools.directions, 'CURRENT_LOCATION', '1,2', 'walk')
        if status == 503:
            assert 'unavailable' in result.lower()
            assert 'MOTIS /api/v1/plan' in caplog.text and 'HTTPError' in caplog.text
        else:
            assert 'unavailable' not in result.lower()
        assert '12.5' not in caplog.text and '34.5' not in caplog.text
        assert 'fromPlace=' not in caplog.text and 'http://' not in caplog.text
    finally:
        server.shutdown()
        server.server_close()
        worker.join(2)


@pytest.mark.parametrize('malformed', [False, True])
def test_routing_header_diagnostics_do_not_log_private_query(monkeypatch, caplog, malformed):
    import http.server
    import logging
    import threading
    from assist import tools
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_): pass
        def do_GET(self):
            body = b'{"direct":[],"itineraries":[]}'
            headers = b'HTTP/1.1 200 OK\r\nContent-Length: ' + str(len(body)).encode() + b'\r\n'
            if malformed:
                headers += b'Invalid header without colon\r\n'
            self.connection.sendall(headers + b'Connection: close\r\n\r\n' + body)
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    monkeypatch.setenv('ASSIST_ROUTING_URL', f'http://127.0.0.1:{server.server_port}')
    caplog.set_level(logging.DEBUG)
    try:
        assert tools._motis_get('/api/v1/plan', {'fromPlace': '12.5,34.5'}) == {'direct': [], 'itineraries': []}
        assert '12.5' not in caplog.text and '34.5' not in caplog.text
        assert 'fromPlace' not in caplog.text
    finally:
        server.shutdown(); server.server_close(); worker.join(2)


def test_routing_redirect_does_not_forward_private_query(monkeypatch):
    import http.server
    import threading
    from assist import tools
    received = []
    class Destination(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_): pass
        def do_GET(self):
            received.append(self.path)
            body = b'{}'
            self.send_response(200); self.send_header('Content-Length', str(len(body)))
            self.end_headers(); self.wfile.write(body)
    destination = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Destination)
    class Origin(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_): pass
        def do_GET(self):
            self.send_response(302)
            self.send_header('Location', f'http://127.0.0.1:{destination.server_port}' + self.path)
            self.send_header('Content-Length', '0'); self.end_headers()
    origin = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Origin)
    workers = [threading.Thread(target=s.serve_forever, daemon=True) for s in (origin, destination)]
    for worker in workers: worker.start()
    monkeypatch.setenv('ASSIST_ROUTING_URL', f'http://127.0.0.1:{origin.server_port}')
    try:
        with pytest.raises(tools._TravelBackendError, match='HTTPError'):
            tools._motis_get('/api/v1/plan', {'fromPlace': '12.5,34.5'})
        assert received == []
    finally:
        for server in (origin, destination): server.shutdown(); server.server_close()
        for worker in workers: worker.join(2)


def test_private_routing_logs_do_not_suppress_concurrent_unrelated_requests(monkeypatch, caplog):
    import http.server
    import logging
    import threading
    from assist import tools

    entered, release = threading.Event(), threading.Event()
    results = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_): pass
        def do_GET(self):
            if self.path.startswith('/private'):
                entered.set()
                assert release.wait(3)
            body = b'{}'
            self.connection.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\n'
                b'Invalid header without colon\r\nConnection: close\r\n\r\n' + body)

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    base = f'http://127.0.0.1:{server.server_port}'
    caplog.set_level(logging.DEBUG)
    private = threading.Thread(target=lambda: results.append(
        tools._routing_json_get(base + '/private', {'fromPlace': '12.5,34.5'})))
    private.start()
    try:
        assert entered.wait(2)
        public = tools.requests.get(base + '/public', params={'q': 'public-canary'}, timeout=2)
        assert public.json() == {}
        release.set()
        private.join(3)
        assert not private.is_alive() and results == [{}]
        assert 'public-canary' in caplog.text
        assert any(record.name == 'urllib3.connection' and record.levelno == logging.WARNING
                   for record in caplog.records)
        assert '12.5' not in caplog.text and '34.5' not in caplog.text
        assert 'fromPlace' not in caplog.text
    finally:
        release.set(); private.join(3)
        server.shutdown(); server.server_close(); serving.join(2)
