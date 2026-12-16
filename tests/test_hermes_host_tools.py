"""Exercise host credential, operation and retained-generation boundaries over real sockets."""
import http.server
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import httpx
import pytest

from assist import hermes_provider_relay as module


SEARCH = {"query": "fixture", "max_results": 5, "include_raw_content": False, "include_images": False}


@pytest.fixture
def web_relay(tmp_path, monkeypatch):
    state = {"calls": [], "body": b'{"results": []}', "status": 200, "allowed": True}

    class Upstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            state["calls"].append((self.path, self.headers["Authorization"],
                                    json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(state["status"])
            self.send_header("Content-Length", str(len(state["body"])))
            self.end_headers()
            self.wfile.write(state["body"])

    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    connection = module.http.client.HTTPConnection

    def fake_connection(host, port=None, timeout=None):
        assert host == "api.tavily.com" and port is None
        return connection("127.0.0.1", upstream.server_port, timeout=timeout)

    key = tmp_path / "host-key"
    key.write_text("host-only-canary")
    key.chmod(0o600)
    monkeypatch.setenv("TAVILY_API_KEY_FILE", str(key))
    monkeypatch.setenv("TAVILY_API_KEY", "legacy-key-must-not-be-used")
    monkeypatch.setattr(module.http.client, "HTTPSConnection", fake_connection)
    monkeypatch.setattr(module, "resolve_targets", lambda *_a, **_k: ("93.184.216.34",))
    control = tmp_path / "control"
    control.mkdir()
    relay = module.HermesProviderRelay(control, "http://127.0.0.1:1/v1", "fixture", "fixture", 8192,
                                       lambda: True,
                                       extraction_allowed=lambda host, port: state["allowed"] and
                                       host == "approved.example.org" and port == 443)
    relay.start()
    try:
        with httpx.Client(transport=httpx.HTTPTransport(uds=str(relay.socket_path)),
                          timeout=3, trust_env=False) as client:
            yield relay, client, state, key
    finally:
        relay.close()
        upstream.shutdown()
        upstream.server_close()


def test_only_native_operations_and_fields_reach_fixed_upstream(web_relay):
    relay, client, state, key = web_relay
    assert client.post("http://relay/tavily/search", json=SEARCH).status_code == 200
    assert state["calls"] == [("/search", "Bearer host-only-canary", SEARCH)]
    for path, value in [("search", {**SEARCH, "api_key": "attacker"}),
                        ("search", {**SEARCH, "base_url": "https://evil.example.org"}),
                        ("extract", {"urls": ["https://approved.example.org", "https://other.example.org"],
                                     "include_images": False}),
                        ("extract", {"urls": ["https://user:pass@approved.example.org"], "include_images": False}),
                        ("extract", {"urls": ["https://approved.example.org:0/"], "include_images": False}),
                        ("crawl", SEARCH), ("search?path=/usage", SEARCH)]:
        assert client.post("http://relay/tavily/" + path, json=value).status_code in {404, 409}
    assert client.get("http://relay/tavily/search").status_code == 404
    assert len(state["calls"]) == 1
    key.unlink()
    assert client.post("http://relay/tavily/search", json=SEARCH).status_code == 409
    assert len(state["calls"]) == 1, "legacy env key cannot rescue an unavailable host file"


@pytest.mark.parametrize("body,status", [(b'not-json', 200), (b'x' * (2 * 1024 * 1024 + 1), 200),
                                         (b'{"detail":"host-only-canary"}', 500), (b'{}', 302),
                                         (b'[]', 200), (b'{}', 200),
                                         (b'{"detail":"host-only-cana\\u0072y"}', 500)],
                         ids=["invalid-json", "oversized-body", "literal-key-reflection",
                              "redirect", "array-response", "incomplete-object", "escaped-key-reflection"])
def test_invalid_oversized_redirect_and_key_reflection_never_reach_worker(web_relay, body, status):
    relay, client, state, _ = web_relay
    state.update(body=body, status=status)
    response = client.post("http://relay/tavily/search", json=SEARCH)
    assert response.status_code == 409
    assert "host-only-canary" not in response.text
    assert not relay.connections and not relay.operations


def test_key_file_cannot_be_container_mounted_or_public(web_relay, monkeypatch):
    relay, client, state, key = web_relay
    key.chmod(0o644)
    assert client.post("http://relay/tavily/search", json=SEARCH).status_code == 409
    key.chmod(0o600)
    mounted_key = relay.socket_path.parent / "key"
    mounted_key.write_bytes(key.read_bytes())
    mounted_key.chmod(0o600)
    monkeypatch.setenv("TAVILY_API_KEY_FILE", str(mounted_key))
    assert client.post("http://relay/tavily/search", json=SEARCH).status_code == 409
    assert not state["calls"]


def test_other_thread_workspace_cannot_hold_native_host_key(web_relay, tmp_path, monkeypatch):
    from assist import hermes_runtime

    relay, client, state, key = web_relay
    threads_root = tmp_path / "threads"
    work = threads_root / "requester" / "domain"
    agent = threads_root / "requester" / "agent"
    other_workspace = threads_root / "other" / "domain"
    other_workspace.mkdir(parents=True)
    other_key = other_workspace / "provider-key"
    other_key.write_bytes(key.read_bytes())
    other_key.chmod(0o600)
    captured = {}

    class BoundaryCaptured(Exception):
        pass

    def capture_boundary(*_args, **kwargs):
        captured.update(kwargs)
        raise BoundaryCaptured

    monkeypatch.setattr(hermes_runtime, "HermesProviderRelay", capture_boundary)
    runtime = hermes_runtime.HermesRuntimeManager(model_config=lambda: SimpleNamespace(
        url="http://127.0.0.1:1/v1", api_key="fixture", model="fixture", context_len=8192))
    with pytest.raises(BoundaryCaptured):
        runtime._start(None, str(work), str(agent), (str(threads_root), "requester"),
                       lambda: True, ())
    relay.container_mounts = tuple(os.path.realpath(path) for path in captured["container_mounts"])
    monkeypatch.setenv("TAVILY_API_KEY_FILE", str(other_key))
    response = client.post("http://relay/tavily/search", json=SEARCH)
    assert response.status_code == 409
    assert "outside container mounts" in response.text
    assert not state["calls"], "another thread can read its mounted owner-only workspace file"


def test_base_allowlisted_extraction_survives_disabled_approvals(web_relay, tmp_path):
    relay, client, state, _ = web_relay
    probe = """
import json
from unittest.mock import patch
with patch('assist.model_manager._probe_endpoint', side_effect=AssertionError('model probe forbidden')):
    from manage.web import state
assert state.EGRESS_STORE is None
assert not state._egress_tools
print('BASEHOSTS ' + json.dumps(sorted(state.EGRESS_BASE_HOSTS)))
"""
    environment = dict(os.environ)
    environment.update(ASSIST_THREADS_DIR=str(tmp_path / "startup-threads"),
                       ASSIST_EGRESS_APPROVALS_DIR="", ASSIST_DOMAINS="", TRAVEL_INFRA_DIR="")
    result = subprocess.run([sys.executable, "-c", probe],
        cwd=Path(__file__).resolve().parents[1], env=environment,
        capture_output=True, text=True, timeout=15, check=True)
    hosts = json.loads(next(line.removeprefix("BASEHOSTS ") for line in result.stdout.splitlines()
                            if line.startswith("BASEHOSTS ")))
    relay.extraction_allowed = lambda host, port: host in hosts
    response = client.post("http://relay/tavily/extract", json={
        "urls": ["https://pypi.org/"], "include_images": False})
    assert response.status_code == 200
    assert state["calls"] == [("/extract", "Bearer host-only-canary", {
        "urls": ["https://pypi.org/"], "include_images": False})]
    denied = client.post("http://relay/tavily/extract", json={
        "urls": ["https://unapproved.example.org/"], "include_images": False})
    assert denied.status_code == 409 and "not approved" in denied.text
    assert "request_egress" not in denied.text, "approval tools are absent in this configuration"
    assert len(state["calls"]) == 1


@pytest.mark.parametrize("error,message", [(module.ControlApiDenied("private diagnostic"), "control APIs"),
                                           (OSError("private diagnostic"), "could not be validated")])
def test_pre_send_destination_failures_establish_no_paid_request(web_relay, monkeypatch, error, message):
    relay, client, state, _ = web_relay

    def fail(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(module, "resolve_targets", fail)
    response = client.post("http://relay/tavily/extract", json={
        "urls": ["https://approved.example.org/"], "include_images": False})
    assert response.status_code == 409
    assert message in response.text and "no Tavily request was sent" in response.text
    assert "private diagnostic" not in response.text and "unknown" not in response.text
    assert not state["calls"]


def test_revocation_parking_and_lost_generation_prevent_paid_request(web_relay):
    relay, client, state, _ = web_relay
    extract = {"urls": ["https://approved.example.org/"], "include_images": False}
    assert client.post("http://relay/tavily/extract", json=extract).status_code == 200
    state["allowed"] = False
    assert client.post("http://relay/tavily/extract", json=extract).status_code == 409
    assert relay.request_pause()
    relay.confirm_parked()
    assert client.post("http://relay/tavily/search", json=SEARCH).status_code == 409
    relay.resume()
    relay.admitted = lambda: False
    assert client.post("http://relay/tavily/search", json=SEARCH).status_code == 409
    assert len(state["calls"]) == 1


def test_cancellation_during_authorization_drains_and_never_sends(web_relay):
    relay, client, state, _ = web_relay
    entered, finish = threading.Event(), threading.Event()
    responses = []

    def authorize(*_args):
        entered.set()
        assert finish.wait(3)
        return True

    relay.extraction_allowed = authorize
    worker = threading.Thread(target=lambda: responses.append(client.post("http://relay/tavily/extract",
        json={"urls": ["https://approved.example.org/"], "include_images": False}).status_code))
    worker.start()
    try:
        assert entered.wait(1)
        assert not relay.request_pause(), "authorization is part of the tracked host operation"
        relay.stop_admission()
        assert worker.is_alive(), "revocation must not wait for store or DNS I/O"
    finally:
        finish.set()
        worker.join(3)
    assert responses == [409] and not state["calls"]
