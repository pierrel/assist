"""Exercise both real provider transports with synthetic local HTTP/SSE."""
from contextlib import contextmanager
import http.server
import importlib.util
import json
from pathlib import Path
import threading

import httpx
import pytest

from assist import hermes_provider_relay as host

spec = importlib.util.spec_from_file_location(
    "streaming_worker_test", Path(__file__).parents[1] / "assist/hermes_runtime/worker.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


@pytest.fixture
def transport(tmp_path, monkeypatch):
    @contextmanager
    def start(hop, payload, *, content_type="text/event-stream; charset=utf-8", status=200,
              pause=None):
        requests = []

        class Provider(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    for offset in range(0, len(payload), 4096):
                        self.wfile.write(payload[offset:offset + 4096])
                        self.wfile.flush()
                    if pause is not None:
                        pause.wait(10)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # A bounded response may close before the fixture finishes.

        upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Provider)
        relay = host.HermesProviderRelay(
            tmp_path, f"http://127.0.0.1:{upstream.server_port}/v1", "fixture",
            "fixture", 131072, lambda: True)
        monkeypatch.setattr(worker, "_CONTROL", str(relay.socket_path))
        bridge = http.server.ThreadingHTTPServer(("127.0.0.1", 0), worker._ProviderBridge)
        servers = [upstream, bridge]
        threads = [threading.Thread(target=server.serve_forever, daemon=True) for server in servers]
        if hop == "bridge":
            # Let a large ordinary body reach the second hop to test its own guard.
            monkeypatch.setattr(host, "_MAX_BODY", 8 * 1024 * 1024)
        for thread in threads:
            thread.start()
        relay.start()
        connection = (httpx.HTTPTransport(uds=str(relay.socket_path)) if hop == "host"
                      else httpx.HTTPTransport())
        url = ("http://relay" if hop == "host"
               else f"http://127.0.0.1:{bridge.server_port}")
        try:
            with httpx.Client(transport=connection, timeout=5, trust_env=False) as client:
                yield client, url, relay, requests
        finally:
            if pause is not None:
                pause.set()
            relay.close()
            for server in servers:
                server.shutdown()
                server.server_close()
            for thread in threads:
                thread.join(2)
                assert not thread.is_alive()

    return start


def event(delta, finish=None):
    return ("data: " + json.dumps({
        "id": "fixture", "object": "chat.completion.chunk", "created": 1,
        "model": "fixture", "choices": [{"index": 0, "delta": delta,
                                           "finish_reason": finish}],
    }) + "\n\n").encode()


@pytest.mark.parametrize("hop", ["host", "both"])
def test_long_completion_keeps_final_event_and_done(transport, hop):
    count = 9000
    reasoning = event({"reasoning_content": "A synthetic reasoning token. " * 4})
    final = event({"content": "Complete."}) + event({}, "stop") + b"data: [DONE]\n\n"
    payload = reasoning * count + final
    assert len(payload) > 2 * 1024 * 1024
    with transport(hop, payload) as (client, url, relay, requests):
        with client.stream("POST", url + "/v1/chat/completions",
                           json={"model": "fixture", "stream": True}) as response:
            assert response.status_code == 200
            frames = [line[6:] for line in response.iter_lines() if line.startswith("data: ")]
        assert len(frames) == count + 3
        assert json.loads(frames[-3])["choices"][0]["delta"] == {"content": "Complete."}
        assert json.loads(frames[-2])["choices"][0]["finish_reason"] == "stop"
        assert frames[-1] == "[DONE]"
        assert requests == [{"model": "fixture", "stream": True}]
        with relay.condition:
            assert relay.condition.wait_for(lambda: not relay.connections, timeout=2)


@pytest.mark.parametrize("hop", ["host", "bridge"])
@pytest.mark.parametrize("stream,content_type,status", [
    (False, "application/json", 200),
    (True, "application/json", 200),
    (False, "text/event-stream", 200),
    (True, "text/event-stream", 500),
])
def test_nonstream_and_error_responses_remain_bounded(
        transport, hop, stream, content_type, status):
    payload = b"x" * (2 * 1024 * 1024 + 65536)
    with transport(hop, payload, content_type=content_type, status=status) as (client, url, _, _):
        response = client.post(url + "/v1/chat/completions",
                               json={"model": "fixture", "stream": stream})
        assert response.status_code == status
        assert 0 < len(response.content) <= 2 * 1024 * 1024
        assert set(response.content) == {ord("x")}, "No second HTTP status or diagnostic in the body"


def test_first_event_and_stop_reach_worker_before_upstream_eof(transport):
    release = threading.Event()
    first = threading.Event()
    exited = threading.Event()
    lines = []
    payload = event({"content": "First."})
    with transport("both", payload, pause=release) as (client, url, relay, _):
        def consume():
            try:
                with client.stream("POST", url + "/v1/chat/completions",
                                   json={"model": "fixture", "stream": True}) as response:
                    for line in response.iter_lines():
                        if line:
                            lines.append(line)
                            first.set()
            finally:
                exited.set()

        reader = threading.Thread(target=consume, daemon=True)
        reader.start()
        try:
            assert first.wait(2), "The worker must not buffer a short event until EOF"
            assert not release.is_set()
            assert relay.connections
            relay.stop_admission()
            assert exited.wait(2), "Revocation must close both hops while upstream is held"
            assert lines == [payload.decode().strip()]
            with relay.condition:
                assert relay.condition.wait_for(lambda: not relay.connections, timeout=2)
        finally:
            release.set()
            reader.join(3)
        assert not reader.is_alive()


@pytest.mark.parametrize("hop,expected", [("host", 409), ("both", 413)])
def test_requests_remain_bounded(transport, hop, expected):
    with transport(hop, b"{}") as (client, url, relay, requests):
        response = client.post(url + "/v1/chat/completions", content=b" " * (2 * 1024 * 1024 + 1))
        assert response.status_code == expected
        assert not requests
        assert not relay.connections
