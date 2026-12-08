"""Real HTTP/Unix relay admission and cancellation without a model."""
import http.server
import threading

import httpx
import pytest

from assist.hermes_provider_relay import HermesProviderRelay
from assist.thread_queue import ThreadAffinityQueue


@pytest.mark.parametrize("response_started", [False, True])
def test_cross_thread_admission_and_stop_drains_active_provider(tmp_path, response_started):
    reached = threading.Event()
    release = threading.Event()
    exited = threading.Event()

    class Provider(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            if response_started:
                self.send_response(200)
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(b"first")
                self.wfile.flush()
            reached.set()
            release.wait(10)

    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    queue = ThreadAffinityQueue(hold_timeout_s=30, wait_timeout_s=2)
    relay = None
    try:
        with queue.acquire("a") as handle:
            relay = HermesProviderRelay(
                tmp_path, f"http://127.0.0.1:{upstream.server_port}/v1", "fixture",
                "fixture", 131072,
                lambda: queue.current_handle() is handle and not handle.expired)
            relay.start()

            def request():
                try:
                    with httpx.Client(transport=httpx.HTTPTransport(uds=str(relay.socket_path)),
                                      timeout=10, trust_env=False) as client:
                        client.post("http://relay/v1/chat/completions", json={"model": "fixture"})
                finally:
                    exited.set()

            worker = threading.Thread(target=request, daemon=True)
            worker.start()
            assert reached.wait(3), "HTTP worker must see the globally owned queue handle"
            assert relay.connections
            relay.close()
            assert not relay.connections
            assert exited.wait(2), "Stop must wake a blocked provider reader"
        with queue.acquire("b"):
            assert not relay.connections
    finally:
        release.set()
        if relay is not None:
            relay.close()
        upstream.shutdown()
        upstream.server_close()


def test_provider_fence_denies_request_without_native_hook(tmp_path):
    relay = HermesProviderRelay(tmp_path, "http://127.0.0.1:1/v1", "fixture",
                                "fixture", 131072, lambda: False)
    relay.start()
    try:
        with httpx.Client(transport=httpx.HTTPTransport(uds=str(relay.socket_path)),
                          timeout=3, trust_env=False) as client:
            response = client.post("http://relay/v1/chat/completions", json={"model": "fixture"})
        assert response.status_code == 409
        assert not relay.connections
    finally:
        relay.close()


def test_waiting_provider_rechecks_admission_after_relay_contention(tmp_path, monkeypatch):
    prepared = threading.Event()
    reached = threading.Event()
    allowed = True
    responses = []

    class Provider(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            reached.set()
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()

    def admitted():
        return allowed

    relay = HermesProviderRelay(tmp_path, f"http://127.0.0.1:{upstream.server_port}/v1",
                                "fixture", "fixture", 131072, admitted)
    relay.start()
    from assist import hermes_provider_relay as module
    original_connection = module.http.client.HTTPConnection

    def connection(*args, **kwargs):
        result = original_connection(*args, **kwargs)
        prepared.set()
        return result

    monkeypatch.setattr(module.http.client, "HTTPConnection", connection)

    def request():
        with httpx.Client(transport=httpx.HTTPTransport(uds=str(relay.socket_path)),
                          timeout=5, trust_env=False) as client:
            responses.append(client.post("http://relay/v1/chat/completions",
                                         json={"model": "fixture"}).status_code)

    try:
        # Simulate a bounded connect/send holding the relay condition. A
        # request which checked before waiting must not use that cached grant.
        with relay.condition:
            worker = threading.Thread(target=request, daemon=True)
            worker.start()
            assert prepared.wait(2)
            allowed = False
        worker.join(3)
        assert not worker.is_alive()
        assert responses == [409]
        assert not reached.is_set()
    finally:
        relay.close()
        upstream.shutdown()
        upstream.server_close()


def test_public_text_uses_real_control_transport_and_stops_with_its_owner(tmp_path):
    from manage.web.run_stream import RunStreamJournal
    journal = RunStreamJournal()
    assert journal.reserve("a", "work") and journal.activate("a", "work")
    admitted = True
    relay = HermesProviderRelay(tmp_path, "http://127.0.0.1:1/v1", "fixture",
        "fixture", 131072, lambda: admitted,
        on_text=lambda text: journal.publish_delta("a", "work", text))
    relay.start()
    try:
        with httpx.Client(transport=httpx.HTTPTransport(uds=str(relay.socket_path)),
                          timeout=3, trust_env=False) as client:
            def post(text):
                return client.post("http://relay/text", json={"text": text})
            assert post("First public text").status_code == 200
            assert journal.read("a", "work")["deltas"][0]["text"] == "First public text"
            assert journal.read("b", "work") is None
            assert post({"reasoning": "private"}).status_code == 409
            admitted = False
            assert post("stale").status_code == 409
            admitted = True
            relay.parked = True
            assert post("parked").status_code == 409
            relay.parked = False
            assert post(" after resume").status_code == 200
            assert client.post("http://relay/result", json={"failed": False, "reply": "Final"}).status_code == 200
            assert post("after final").status_code == 409
            relay.result = None
            relay.stop_admission()
            assert post("after stop").status_code == 409
        assert [d["text"] for d in journal.read("a", "work")["deltas"]] == [
            "First public text", " after resume"]
    finally:
        relay.close()


def test_public_text_rechecks_admission_after_real_condition_contention(tmp_path):
    """Admission lost while the real relay lock is held cannot publish later."""
    attempting_lock = threading.Event()
    main_thread = threading.current_thread()
    allowed = True
    published, responses, errors = [], [], []

    class ObservedCondition(threading.Condition):
        def __enter__(self):
            if threading.current_thread() is not main_thread:
                attempting_lock.set()
            return super().__enter__()

    relay = HermesProviderRelay(tmp_path, "http://127.0.0.1:1/v1", "fixture",
        "fixture", 131072, lambda: allowed, on_text=published.append)
    relay.condition = ObservedCondition()
    relay.start()

    def publish():
        try:
            with httpx.Client(transport=httpx.HTTPTransport(uds=str(relay.socket_path)),
                              timeout=3, trust_env=False) as client:
                responses.append(client.post("http://relay/text", json={"text": "stale"}).status_code)
        except Exception as error:
            errors.append(error)

    worker = threading.Thread(target=publish)
    try:
        with relay.condition:
            worker.start()
            assert attempting_lock.wait(2), "Real HTTP handler did not reach the held relay lock"
            allowed = False
        worker.join(3)
        assert not worker.is_alive() and not errors, errors
        assert responses == [409]
        assert published == []
    finally:
        worker.join(3)
        relay.close()
