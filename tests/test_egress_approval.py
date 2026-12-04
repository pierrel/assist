"""Egress approval HITL — store state machine, projection, tools, proxy
functions, routes, render (docs/2026-07-21-egress-approval-hitl.org). The
live-proxy half (real containers) lives in dockerfiles/test-sandbox-egress.sh.
"""
import base64
import hashlib
import importlib.util
import json
import os
import socket
from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

from assist.egress.store import (APPROVALS_SUBDIR, EgressRequest, EgressStore, EgressWaiter,
                                 PROJECTION_FILE, REVOKED_ONLY, request_key)
from assist.egress.store import resolution_prompt
from assist.egress import tools as egress_tools_mod
from assist.egress.tools import (EGRESS_ORIGIN_THREAD_ID, EGRESS_WAITER_RUN_ID,
                                 EGRESS_WAITER_THREAD_ID, egress_tools,
                                 _parse_host_port)
from assist.egress.client_map import (
    ClientRecord, record_client, forget_client, read_client,
    arm_sandbox_browser)


def _store(tmp_path):
    return EgressStore(str(tmp_path))


def _projection(tmp_path) -> dict:
    with open(tmp_path / APPROVALS_SUBDIR / PROJECTION_FILE) as f:
        return json.load(f)


def _req(tid="t1", host="api.example.com", port=443, task="fetch the releases"):
    return EgressRequest(host=host, port=port, task=task, origin_tid=tid,
                         created_at=datetime.now(timezone.utc).isoformat())


# --- store state machine + projection ----------------------------------------

def test_pending_approve_hour_projects_and_expires(tmp_path):
    st = _store(tmp_path)
    st.add_pending(_req())
    assert _projection(tmp_path) == {}          # pending projects nothing
    rec = st.resolve(request_key("t1", "api.example.com", 443), "hour")
    assert rec.state == "approved"
    proj = _projection(tmp_path)
    (entry,) = proj.values()
    assert entry["host"] == "api.example.com" and entry["port"] == 443
    assert entry["origin_tid"] == "t1"
    exp = datetime.fromisoformat(entry["expires_at"])
    assert exp.tzinfo is not None and exp > datetime.now(timezone.utc)


def test_always_grant_and_revoke(tmp_path):
    st = _store(tmp_path)
    st.add_pending(_req())
    st.resolve(request_key("t1", "api.example.com", 443), "always")
    (entry,) = _projection(tmp_path).values()
    assert entry["expires_at"] == REVOKED_ONLY
    assert st.revoke(request_key("t1", "api.example.com", 443))
    assert _projection(tmp_path) == {}


def test_decline_is_persistent_and_projects_nothing(tmp_path):
    st = _store(tmp_path)
    st.add_pending(_req())
    rec = st.resolve(request_key("t1", "api.example.com", 443), "decline")
    assert rec.state == "declined"
    assert _projection(tmp_path) == {}
    # double-resolve (double-click) is a no-op
    assert st.resolve(request_key("t1", "api.example.com", 443), "hour") is None


def test_child_waiters_share_one_card_and_consume_once(tmp_path):
    st = _store(tmp_path)
    key = request_key("t1", "api.example.com", 443)
    st.add_pending(_req())
    first = EgressWaiter("sub-one", "run-one")
    second = EgressWaiter("sub-two", "run-two")
    assert st.wait_for_resolution(key, first).waiters == (first,)
    assert st.wait_for_resolution(key, first).waiters == (first,)
    assert st.wait_for_resolution(key, second).waiters == (first, second)
    assert st.has_waiter("t1", first)
    st.resolve(key, "decline")
    assert st.resolved_waiters("t1") == [first, second]
    assert st.remove_waiter("t1", first)
    assert st.resolved_waiters("t1") == [second]
    assert st.remove_waiter("t1", second)
    assert st.resolved_waiters("t1") == []


def test_expired_grant_pruned_on_mutation(tmp_path):
    st = _store(tmp_path)
    st.add_pending(_req())
    st.resolve(request_key("t1", "api.example.com", 443), "hour")
    # force-expire by rewriting the record
    recs = st._load()
    k = request_key("t1", "api.example.com", 443)
    from dataclasses import replace
    recs[k] = replace(recs[k], expires_at=(
        datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat())
    with st._lock:
        st._mutate(recs)
    assert _projection(tmp_path) == {}
    assert st.live_grants() == []


def test_remove_thread_scopes_cleanup(tmp_path):
    st = _store(tmp_path)
    st.add_pending(_req(tid="t1"))
    st.add_pending(_req(tid="t2", host="other.example.com"))
    st.resolve(request_key("t2", "other.example.com", 443), "always")
    assert st.remove_thread("t2") == 1
    assert _projection(tmp_path) == {}
    assert [r.origin_tid for r in st.all()] == ["t1"]


def test_corrupt_files_degrade_not_raise(tmp_path):
    st = _store(tmp_path)
    (tmp_path / "egress-requests.json").write_text("{corrupt")
    assert st.all() == [] and st.peek() == []
    assert st.resolve("t1:x:443", "hour") is None


# --- tool validation + correctives -------------------------------------------

@pytest.mark.parametrize("host,port,want", [
    ("https://api.github.com/repos/x/releases", None, ("api.github.com", 443)),
    ("http://legacy.example.com/data", None, ("legacy.example.com", 80)),
    ("http://legacy.example.com/data", 0, ("legacy.example.com", 80)),
    ("api.github.com:8443", None, ("api.github.com", 8443)),
    ("API.Example.COM.", "443", ("api.example.com", 443)),
    ("xn--bcher-kva.example", 443, ("xn--bcher-kva.example", 443)),
])
def test_parse_host_port_tolerant(host, port, want):
    h, p, err = _parse_host_port(host, port)
    assert err is None and (h, p) == want


@pytest.mark.parametrize("host,port", [
    ("127.0.0.1", 443), ("0x7f.0x0.0x0.0x1", 443), ("2130706433.", 443),
    ("host.docker.internal", 443), ("svc.internal", 443), ("10.0.0.1", 80),
    ("nodots", 443), ("api.example.com", 99999), ("api.example.com", "abc"),
    ("", 443), ("a..b", 443), ("-bad.example.com", 443),
    ("bad-.example.com", 443), ("x" * 64 + ".example.com", 443),
])
def test_parse_host_port_rejects(host, port):
    h, p, err = _parse_host_port(host, port)
    assert err is not None


def test_request_flow_correctives(tmp_path, monkeypatch):
    st = _store(tmp_path)
    monkeypatch.setattr(egress_tools_mod, "_thread_id", lambda: "t1")
    request, list_hosts, remove, _batch = egress_tools(st, frozenset({"pypi.org"}))
    # events flow through the thread_dir seam when wired; unwired here — the
    # tools must still work (CLI/eval shape)
    base_reply = request("pypi.org", 443, "x")
    assert "already on the base allowlist" in base_reply
    assert "egress approval cannot override" in base_reply
    out = request("https://api.github.com/x", None, "fetch releases and summarize")
    assert "awaits the user's approval" in out
    assert "already awaiting" in request("api.github.com", 443, "again")
    # cap: 2 more pending fills the 3-cap
    request("b.example.com", 443, "t")
    request("c.example.com", 443, "t")
    assert "awaiting approval" in request("d.example.com", 443, "t")
    # decline → corrective, and no re-card
    st.resolve(request_key("t1", "api.github.com", 443), "decline")
    assert "DECLINED" in request("api.github.com", 443, "retry")
    # approve → "just retry"
    st.resolve(request_key("t1", "b.example.com", 443), "hour")
    assert "already approved" in request("b.example.com", 443, "t")
    # list shows base + grant with lifetime; remove drops the grant
    listing = list_hosts()
    assert "pypi.org (base allowlist" in listing
    assert "Assist control APIs remain blocked" in listing
    assert "any port" not in listing
    assert "b.example.com:443" in listing and "min left" in listing
    assert "Removed" in remove("b.example.com", 443)
    assert "no grant" in remove("b.example.com", 443)
    assert "operator-managed" in remove("pypi.org", 443)


def test_tools_without_thread_are_inert(tmp_path, monkeypatch):
    st = _store(tmp_path)
    monkeypatch.setattr(egress_tools_mod, "_thread_id", lambda: None)
    request, list_hosts, remove, _batch = egress_tools(st, frozenset())
    assert "no active thread" in request("a.example.com", 443, "t").lower()
    assert st.all() == []


def test_batch_validates_all_targets_before_creating_any_card(tmp_path, monkeypatch):
    st = _store(tmp_path)
    monkeypatch.setattr(egress_tools_mod, "_origin_thread_id", lambda: "t1")
    batch = egress_tools(st, frozenset())[3]
    answer = batch([
        {"host": "api.example.com", "port": 443},
        {"host": "host.docker.internal", "port": 80}], "read the page")
    assert "approval is unavailable" in answer
    assert st.all() == []


def test_batch_uses_ordinary_cards_and_reports_partial_cap(tmp_path, monkeypatch):
    st = _store(tmp_path)
    monkeypatch.setattr(egress_tools_mod, "_origin_thread_id", lambda: "t1")
    st.add_pending(_req(host="first.example.com"))
    st.add_pending(_req(host="second.example.com"))
    batch = egress_tools(st, frozenset({"pypi.org"}))[3]
    answer = batch([
        {"host": "pypi.org", "port": 443},
        {"host": "third.example.com", "port": 443},
        {"host": "fourth.example.com", "port": 443}], "read dependencies")
    assert "pypi.org:443: already on the base allowlist" in answer
    assert "third.example.com:443: awaiting individual approval" in answer
    assert "fourth.example.com:443: not recorded (thread-cap)" in answer
    assert st.get(request_key("t1", "third.example.com", 443)).dispatch_main
    assert st.get(request_key("t1", "fourth.example.com", 443)) is None


def test_child_batch_registers_all_waiters_before_one_interrupt(tmp_path, monkeypatch):
    st = _store(tmp_path)
    waiter = EgressWaiter("sub-browser", "run-123")
    monkeypatch.setattr(egress_tools_mod, "_origin_thread_id", lambda: "parent")
    monkeypatch.setattr(egress_tools_mod, "_child_waiter", lambda: waiter)
    observed = []
    def checkpoint(value):
        observed.append(value)
        assert all(st.get(key).waiters == (waiter,)
                   for key in value["egress_requests"])
    monkeypatch.setattr(egress_tools_mod, "interrupt", checkpoint)
    batch = egress_tools(st, frozenset())[3]
    answer = batch([
        {"host": "a.example.com", "port": 443},
        {"host": "b.example.com", "port": 443}], "finish observed page")
    assert len(observed) == 1
    assert len(observed[0]["egress_requests"]) == 2
    assert answer.count("awaiting individual approval") == 2


def test_child_request_uses_parent_scope_and_parks_exact_run(tmp_path, monkeypatch):
    st = _store(tmp_path)
    waiter = EgressWaiter("sub-research", "run-123")
    monkeypatch.setattr(egress_tools_mod, "_origin_thread_id", lambda: "parent")
    monkeypatch.setattr(egress_tools_mod, "_child_waiter", lambda: waiter)
    paused = []
    monkeypatch.setattr(egress_tools_mod, "interrupt", lambda value: paused.append(value))
    request, _, _, _ = egress_tools(st, frozenset())

    request("api.example.com", 443, "fetch the public API")

    rec = st.get(request_key("parent", "api.example.com", 443))
    assert rec is not None and rec.waiters == (waiter,) and not rec.dispatch_main
    assert paused == [{"egress_request": rec.key}]
    st.resolve(rec.key, "hour")
    assert resolution_prompt(st.take_undispatched("parent")) is None


def test_child_manages_the_parent_egress_scope(tmp_path, monkeypatch):
    st = _store(tmp_path)
    monkeypatch.setattr(egress_tools_mod, "_origin_thread_id", lambda: "parent")
    request, list_hosts, remove, _batch = egress_tools(st, frozenset())
    request("api.example.com", 443, "fetch the public API")
    st.resolve(request_key("parent", "api.example.com", 443), "hour")

    assert "api.example.com:443" in list_hosts()
    assert "Removed" in remove("api.example.com", 443)
    assert st.for_thread("parent") == []


def test_main_request_joining_child_card_keeps_main_resolution(tmp_path, monkeypatch):
    """One card may park a child and retain the visible main continuation."""
    st = _store(tmp_path)
    waiter = EgressWaiter("sub-research", "run-123")
    monkeypatch.setattr(egress_tools_mod, "_origin_thread_id", lambda: "parent")
    monkeypatch.setattr(egress_tools_mod, "_child_waiter", lambda: waiter)
    monkeypatch.setattr(egress_tools_mod, "interrupt", lambda _: None)
    request, _, _, _ = egress_tools(st, frozenset())

    request("api.example.com", 443, "fetch the public API")
    monkeypatch.setattr(egress_tools_mod, "_child_waiter", lambda: None)
    assert "already awaiting" in request(
        "api.example.com", 443, "summarize the public API"
    )

    key = request_key("parent", "api.example.com", 443)
    assert st.get(key).dispatch_main is True
    assert st.get(key).main_task == "summarize the public API"
    st.resolve(key, "hour")
    batch = st.take_undispatched("parent")
    assert [rec.host for rec in batch] == ["api.example.com"]
    assert "summarize the public API" in resolution_prompt(batch)
    assert "fetch the public API" not in resolution_prompt(batch)


def test_resolved_waiters_wait_for_the_thread_card_batch(tmp_path):
    st = _store(tmp_path)
    waiter = EgressWaiter("sub-research", "run-123")
    first = request_key("parent", "a.example.com", 443)
    st.add_pending(EgressRequest(
        host="a.example.com", port=443, task="first", origin_tid="parent",
        waiters=(waiter,)))
    st.add_pending(EgressRequest(
        host="b.example.com", port=443, task="second", origin_tid="parent"))

    st.resolve(first, "hour")
    assert st.resolved_waiters("parent") == []
    st.resolve(request_key("parent", "b.example.com", 443), "decline")
    assert st.resolved_waiters("parent") == [waiter]


@pytest.mark.parametrize(("decision", "expected"), [
    ("hour", "already approved"),
    ("decline", "already DECLINED"),
])
def test_child_request_interrupts_then_resumes_from_stored_resolution(
        tmp_path, decision, expected):
    st = _store(tmp_path)
    request, _, _, _ = egress_tools(st, frozenset())
    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode([request]))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    graph = graph.compile(checkpointer=InMemorySaver())
    cfg = {"configurable": {
        "thread_id": "sub-research",
        EGRESS_ORIGIN_THREAD_ID: "parent",
        EGRESS_WAITER_THREAD_ID: "sub-research",
        EGRESS_WAITER_RUN_ID: "run-123",
    }}
    message = AIMessage(content="", tool_calls=[{
        "name": "request_egress",
        "args": {"host": "api.example.com", "port": 443, "task": "fetch API"},
        "id": "call-1", "type": "tool_call",
    }])

    graph.invoke({"messages": [message]}, cfg)
    assert graph.get_state(cfg).interrupts
    st.resolve(request_key("parent", "api.example.com", 443), decision)
    result = graph.invoke(Command(resume={"type": "approve"}), cfg)
    assert expected in result["messages"][-1].content


# --- client map ---------------------------------------------------------------

def test_client_map_roundtrip(tmp_path):
    d = str(tmp_path)
    record_client(d, "172.20.0.5", ClientRecord("t1", "old", "sandbox"))
    record_client(d, "172.20.0.5", ClientRecord("t2", "new", "sandbox"))
    path = tmp_path / "client-map.json"
    assert json.loads(path.read_text()) == {
        "172.20.0.5": {"thread_id": "t2", "generation": "new", "kind": "sandbox"}}
    forget_client(d, "172.20.0.5", "old")
    assert "172.20.0.5" in json.loads(path.read_text())
    forget_client(d, "172.20.0.5", "new")
    assert json.loads(path.read_text()) == {}


# --- proxy pure functions (imported by path) ----------------------------------

@pytest.fixture
def proxy_mod(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSIST_PORT", "5050")
    monkeypatch.delenv("ASSIST_BASE_URL", raising=False)
    monkeypatch.setenv("EGRESS_ALLOWLIST", "pypi.org,host.docker.internal")
    monkeypatch.setenv("APPROVALS_DIR", str(tmp_path))
    monkeypatch.setenv("CLIENT_MAP_DIR", str(tmp_path))
    monkeypatch.setenv("EGRESS_SANDBOX_CIDR", "172.20.0.0/16")
    monkeypatch.setenv("EGRESS_BROWSER_CIDR", "172.21.0.0/16")
    monkeypatch.setenv("EGRESS_THROTTLE_BODY", "request stopped locally\n")
    spec = importlib.util.spec_from_file_location(
        "egress_proxy_under_test",
        os.path.join(os.path.dirname(__file__), "..", "dockerfiles",
                     "egress-proxy.py"))
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, port, **kwargs: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", (
            "172.17.0.1" if host == "host.docker.internal" else "93.184.216.34", port))])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_approval(tmp_path, host="api.example.com", port=443, tid="t1",
                    expires=None):
    exp = expires if expires is not None else (
        datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    (tmp_path / "approved-hosts.json").write_text(json.dumps(
        {f"{tid}:{host}:{port}": {"host": host, "port": port,
                                  "origin_tid": tid, "expires_at": exp}}))
    (tmp_path / "client-map.json").write_text(json.dumps({
        "172.20.0.9": ClientRecord(tid, "generation", "sandbox").to_dict()}))


def test_proxy_approved_target_matrix(proxy_mod, tmp_path):
    _write_approval(tmp_path)
    ok = proxy_mod.approved_target
    assert ok("api.example.com", 443, "t1")
    assert not ok("api.example.com", 22, "t1")       # port-scoped
    assert not ok("api.example.com", 443, None)
    assert not ok("evil.example.com", 443, "t1")
    # wrong thread: same host approved for another tid
    assert not ok("api.example.com", 443, "t2")


def test_pi_recycled_ip_never_inherits_old_shell_approval(proxy_mod, tmp_path,
                                                          monkeypatch):
    _write_approval(tmp_path)
    monkeypatch.setattr(proxy_mod, "vet_resolved", lambda *_args, **_kwargs: ("93.184.216.34",))
    ip = "172.20.0.9"
    assert proxy_mod.target_policy("api.example.com", 443, ip) == (
        ("93.184.216.34",), None)
    record_client(str(tmp_path), ip, ClientRecord("t1", "pi-generation", "pi"))
    assert proxy_mod.target_policy("api.example.com", 443, ip)[1] == "host_not_approved"


@pytest.mark.parametrize("kind", ["hermes", "pi"])
def test_native_runtime_cannot_bypass_model_relay(proxy_mod, tmp_path, kind):
    ip = "172.20.0.9"
    record_client(str(tmp_path), ip, ClientRecord("t1", "native-generation", kind))
    assert proxy_mod.target_policy("host.docker.internal", 8000, ip)[1] == "host_requires_ordinary_attribution"
    assert proxy_mod.target_policy("pypi.org", 443, ip) == (("93.184.216.34",), None)


def test_native_search_exception_is_exact_and_cannot_be_widened_by_grants(
        proxy_mod, tmp_path, monkeypatch):
    monkeypatch.setattr(proxy_mod, "NATIVE_SEARCH_TARGET", "host.docker.internal:8890")
    _write_approval(tmp_path, host="host.docker.internal", port=8000)
    ip = "172.20.0.9"
    record_client(str(tmp_path), ip, ClientRecord("t1", "native-generation", "hermes"))
    assert proxy_mod.target_policy("host.docker.internal", 8890, ip) == (("172.17.0.1",), None)
    for port in (8000, 5050, 8891):
        assert proxy_mod.target_policy("host.docker.internal", port, ip)[1] == "host_requires_ordinary_attribution"
    (tmp_path / "client-map.json").unlink()
    assert proxy_mod.target_policy("host.docker.internal", 8890, ip)[1] == "host_requires_ordinary_attribution"
    record_client(str(tmp_path), ip, ClientRecord("t1", "pi-generation", "pi"))
    assert proxy_mod.target_policy("host.docker.internal", 8890, ip)[1] == "host_requires_ordinary_attribution"


def test_native_search_exception_retains_permanent_control_denial(proxy_mod, tmp_path, monkeypatch):
    monkeypatch.setattr(proxy_mod, "NATIVE_SEARCH_TARGET", "host.docker.internal:5050")
    ip = "172.20.0.9"
    record_client(str(tmp_path), ip, ClientRecord("t1", "native-generation", "hermes"))
    assert proxy_mod.target_policy("host.docker.internal", 5050, ip)[1] == "assist_control_api"


@pytest.mark.parametrize("search,model,expected", [
    ("http://127.0.0.1:8890", "http://localhost:8000/v1", "host.docker.internal:8890"),
    ("http://fixture-user:fixture-password@localhost:8890/search?fixture=1", "http://localhost:8000/v1",
     "host.docker.internal:8890"),
    ("http://localhost:8000", "http://localhost:8000/v1", ""),
    ("http://localhost:8890", "", ""),
    ("http://localhost:bad-port", "http://localhost:8000/v1", ""),
    ("http://localhost:0", "http://localhost:8000/v1", ""),
])
def test_native_search_target_is_trusted_sanitized_and_distinct(monkeypatch, search, model, expected):
    from assist.sandbox_manager import _native_search_proxy_target
    monkeypatch.setenv("ASSIST_SEARCH_URL", search)
    monkeypatch.setenv("ASSIST_MODEL_URL", model)
    assert _native_search_proxy_target() == expected


def test_native_search_target_changes_proxy_fingerprint(monkeypatch):
    from assist.sandbox_manager import _egress_proxy_config_hash
    monkeypatch.setenv("ASSIST_MODEL_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("ASSIST_SEARCH_URL", "http://localhost:8890")
    first = _egress_proxy_config_hash("host.docker.internal", None)
    monkeypatch.setenv("ASSIST_SEARCH_URL", "http://localhost:8891")
    assert _egress_proxy_config_hash("host.docker.internal", None) != first
    monkeypatch.setenv("ASSIST_SEARCH_URL", "http://localhost:8890")
    monkeypatch.setenv("ASSIST_MODEL_URL", "http://localhost:8890/v1")
    assert _egress_proxy_config_hash("host.docker.internal", None) != first


@pytest.mark.parametrize("contents", [None, "broken-json", "{}", '{"172.20.0.9":{"kind":"sandbox"}}'])
def test_model_host_requires_positive_ordinary_attribution(proxy_mod, tmp_path, contents):
    if contents is not None:
        (tmp_path / "client-map.json").write_text(contents)
    ip = "172.20.0.9"
    assert proxy_mod.target_policy("host.docker.internal", 8000, ip)[1] == "host_requires_ordinary_attribution"
    assert proxy_mod.target_policy("pypi.org", 443, ip) == (("93.184.216.34",), None)
    (tmp_path / "client-map.json").unlink(missing_ok=True)
    record_client(str(tmp_path), ip, ClientRecord("t1", "ordinary-generation", "sandbox"))
    assert proxy_mod.target_policy("host.docker.internal", 8000, ip) == (("172.17.0.1",), None)


def test_hermes_keeps_thread_scoped_external_approval(proxy_mod, tmp_path, monkeypatch):
    _write_approval(tmp_path)
    ip = "172.20.0.9"
    record_client(str(tmp_path), ip, ClientRecord("t1", "hermes-generation", "hermes"))
    monkeypatch.setattr(proxy_mod, "vet_resolved", lambda *_args, **_kwargs: ("93.184.216.34",))
    assert proxy_mod.target_policy("api.example.com", 443, ip) == (("93.184.216.34",), None)


def test_proxy_duration_fail_closed(proxy_mod, tmp_path):
    live = proxy_mod._grant_live
    assert live(proxy_mod.REVOKED_ONLY)
    assert live((datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat())
    assert not live((datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat())
    assert not live(None)
    assert not live("")                                     # missing ⇒ deny
    assert not live("2030-01-01T00:00:00")                  # naive ⇒ deny
    assert not live("garbage")


def test_proxy_files_fail_closed(proxy_mod, tmp_path):
    ok = proxy_mod.approved_target
    assert not ok("api.example.com", 443, "t1")     # no files at all
    (tmp_path / "approved-hosts.json").write_text("{corrupt")
    (tmp_path / "client-map.json").write_text("[1,2]")      # wrong shape
    assert not ok("api.example.com", 443, "t1")
    big = json.dumps({"k" + str(i): {} for i in range(9000)})
    (tmp_path / "approved-hosts.json").write_text(big)      # oversized
    _write_approval(tmp_path)  # rewrites both files validly
    (tmp_path / "approved-hosts.json").write_text(big)
    assert not ok("api.example.com", 443, "t1")


def test_proxy_vet_resolved(proxy_mod, monkeypatch):
    def fake_gai(host, port, proto=0):
        addr = {"private.example.com": "10.1.2.3",
                "meta.example.com": "169.254.169.254",
                "loop.example.com": "127.0.0.1",
                "good.example.com": "93.184.216.34"}[host]
        return [(2, 1, 6, "", (addr, port))]
    monkeypatch.setattr(proxy_mod.socket, "getaddrinfo", fake_gai)
    assert proxy_mod.vet_resolved("good.example.com", 443) == ("93.184.216.34",)
    assert proxy_mod.vet_resolved("private.example.com", 443) is None
    assert proxy_mod.vet_resolved("meta.example.com", 443) is None
    assert proxy_mod.vet_resolved("loop.example.com", 443) is None


def test_base_allowlist_unaffected_by_approvals(proxy_mod, tmp_path):
    """The approvals files can only ADD narrowly — a base decision never
    consults them (allowlist membership short-circuits)."""
    assert "pypi.org" in proxy_mod.ALLOWLIST
    # corrupt approvals in place: base host membership is a plain set check
    (tmp_path / "approved-hosts.json").write_text("{corrupt")
    assert "pypi.org" in proxy_mod.ALLOWLIST


def test_legacy_browser_network_cannot_borrow_ordinary_policy(
        proxy_mod, tmp_path, monkeypatch):
    ip = "172.21.0.8"
    assert proxy_mod.target_policy("pypi.org", 443, ip)[1] == "browser_attribution_missing"
    record_client(str(tmp_path), ip, ClientRecord("t1", "g1", "browser", "public"))
    assert proxy_mod.target_policy("pypi.org", 443, ip)[1] == "browser_attribution_missing"
    assert proxy_mod.target_policy("pypi.org", 443, "172.22.0.8")[1] == "unknown_proxy_source"

    # A new network CIDR never reclassifies an old browser address as shell.
    import ipaddress
    monkeypatch.setattr(proxy_mod, "BROWSER_CIDR", ipaddress.ip_network("172.23.0.0/16"))
    assert proxy_mod.target_policy("pypi.org", 443, ip)[1] == "unknown_proxy_source"


def test_sandbox_browser_listener_uses_same_target_policy_after_arming(
        proxy_mod, tmp_path, monkeypatch):
    ip = "172.20.0.8"
    shell = ClientRecord("t1", "g1", "sandbox")
    record_client(str(tmp_path), ip, shell)
    monkeypatch.setattr(proxy_mod, "vet_resolved", lambda host, port, **kwargs: (
        ("93.184.216.34",) if host == "pypi.org"
        else ("172.17.0.1",) if host == "host.docker.internal"
        and not kwargs.get("global_only", True) else None))
    assert proxy_mod.target_policy(
        "pypi.org", 443, ip, browser_listener=True)[1] == "browser_attribution_missing"
    assert proxy_mod.target_policy("host.docker.internal", 80, ip) == (("172.17.0.1",), None)
    arm_sandbox_browser(str(tmp_path), ip, shell)
    assert proxy_mod.target_policy(
        "pypi.org", 443, ip, browser_listener=True) == (("93.184.216.34",), None)
    assert proxy_mod.target_policy(
        "host.docker.internal", 80, ip, browser_listener=True) == (("172.17.0.1",), None)
    assert proxy_mod.target_policy("host.docker.internal", 80, ip) == (("172.17.0.1",), None)
    record_client(str(tmp_path), ip, ClientRecord("t2", "g2", "sandbox"))
    assert proxy_mod.target_policy(
        "pypi.org", 443, ip, browser_listener=True)[1] == "browser_attribution_missing"


@pytest.mark.parametrize("rejection", [None, "host_not_approved"])
def test_policy_preflight_never_dials_upstream(proxy_mod, monkeypatch, rejection):
    class Client:
        def __init__(self):
            self.writes = []
        def settimeout(self, _value):
            pass
        def sendall(self, data):
            self.writes.append(data)
        def close(self):
            pass

    client = Client()
    monkeypatch.setattr(proxy_mod, "read_request_head", lambda _client: (
        "POLICY api.example.com:443 HTTP/1.1", b""))
    monkeypatch.setattr(proxy_mod, "target_policy", lambda *_args, **_kwargs: (
        None, rejection))
    monkeypatch.setattr(proxy_mod, "connect_upstream", lambda *_args: (
        _ for _ in ()).throw(AssertionError("preflight must not dial")))
    proxy_mod.handle(client, ("172.20.0.8", 1234), browser_listener=True)
    reply = b"".join(client.writes)
    assert (b"200 OK" if rejection is None else b"403 Forbidden") in reply
    assert b"X-Assist-Egress-Result: " + (rejection or "allowed").encode() in reply


def test_proxy_rejects_legacy_and_kind_mismatched_records(proxy_mod, tmp_path):
    ip = "172.21.0.8"
    path = tmp_path / "client-map.json"
    path.write_text(json.dumps({ip: "t1"}))
    assert proxy_mod.target_policy("pypi.org", 443, ip)[1] == "browser_attribution_missing"
    record = ClientRecord("t1", "g1", "sandbox").to_dict()
    path.write_text(json.dumps({ip: record}))
    assert proxy_mod.target_policy("pypi.org", 443, ip)[1] == "browser_attribution_missing"
    # A pre-port internal record must lose access after policy upgrade.
    legacy_internal = {"thread_id": "t1", "generation": "old", "kind": "browser",
                       "browser_mode": "internal", "internal_host": "host.docker.internal"}
    path.write_text(json.dumps({ip: legacy_internal}))
    assert proxy_mod.target_policy("host.docker.internal", 80, ip)[1] == "browser_attribution_missing"


def test_recycled_browser_ip_cannot_use_previous_thread_grant(
        proxy_mod, tmp_path, monkeypatch):
    ip = "172.20.0.8"
    host = "api.example.com"
    monkeypatch.setattr(proxy_mod, "vet_resolved",
                        lambda *_args, **_kwargs: ("93.184.216.34",))
    _write_approval(tmp_path, host=host, tid="old-thread")
    old = ClientRecord("old-thread", "old-generation", "sandbox")
    record_client(str(tmp_path), ip, old)
    arm_sandbox_browser(str(tmp_path), ip, old)
    assert proxy_mod.target_policy(host, 443, ip, browser_listener=True) == (
        ("93.184.216.34",), None)
    record_client(str(tmp_path), ip, ClientRecord(
        "new-thread", "new-generation", "sandbox", browser_armed=True))
    forget_client(str(tmp_path), ip, "old-generation")
    assert proxy_mod.target_policy(host, 443, ip, browser_listener=True)[1] == "host_not_approved"
    assert read_client(str(tmp_path), ip).generation == "new-generation"


# --- proxy host throttle ------------------------------------------------------

def test_proxy_throttle_exponentially_spaces_repeated_host(proxy_mod):
    now = [100.0]
    throttle = proxy_mod.HostThrottle(clock=lambda: now[0])

    for interval in (2, 4, 8, 16, 60):
        throttle.admit("example.com")
        with pytest.raises(proxy_mod.HostThrottleBusy) as exc:
            throttle.admit("example.com")
        assert exc.value.retry_after_s == interval
        now[0] += interval


def test_proxy_throttle_resets_after_a_quiet_period(proxy_mod):
    now = [100.0]
    throttle = proxy_mod.HostThrottle(clock=lambda: now[0])

    for interval in (2, 4, 8):
        throttle.admit("example.com")
        now[0] += interval
    now[0] += proxy_mod.HOST_IDLE_RESET_S
    throttle.admit("example.com")
    with pytest.raises(proxy_mod.HostThrottleBusy) as exc:
        throttle.admit("example.com")
    assert exc.value.retry_after_s == 2


def test_proxy_throttle_counts_denied_attempts_as_non_quiet(proxy_mod):
    now = [100.0]
    throttle = proxy_mod.HostThrottle(clock=lambda: now[0])

    throttle.admit("example.com")
    now[0] += 1
    with pytest.raises(proxy_mod.HostThrottleBusy):
        throttle.admit("example.com")

    # A denial is traffic. It keeps the backoff at the second interval until
    # five quiet minutes have elapsed after that attempt.
    now[0] += proxy_mod.HOST_IDLE_RESET_S - 1
    throttle.admit("example.com")
    with pytest.raises(proxy_mod.HostThrottleBusy) as exc:
        throttle.admit("example.com")
    assert exc.value.retry_after_s == 4


def test_proxy_throttle_allows_independent_hosts(proxy_mod):
    throttle = proxy_mod.HostThrottle(clock=lambda: 100.0)
    throttle.admit("first.example")
    throttle.admit("second.example")


def test_proxy_throttle_rejects_concurrent_same_host_connections(proxy_mod):
    import concurrent.futures

    throttle = proxy_mod.HostThrottle(clock=lambda: 100.0)

    def attempt(_unused):
        try:
            throttle.admit("example.com")
            return "admitted"
        except proxy_mod.HostThrottleBusy as exc:
            return exc

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(attempt, range(4)))

    admitted = [result for result in results if result == "admitted"]
    denied = [result for result in results
              if isinstance(result, proxy_mod.HostThrottleBusy)]
    assert len(admitted) == 1
    assert [result.retry_after_s for result in denied] == [2, 2, 2]


def test_proxy_throttle_keeps_the_local_model_bridge_unthrottled(
    proxy_mod, monkeypatch):
    calls = []
    monkeypatch.setattr(proxy_mod.HOST_THROTTLE, "admit", lambda host: calls.append(host))
    assert proxy_mod.admit_host("host.docker.internal") is None
    assert calls == []


def test_proxy_connect_throttles_before_opening_upstream(proxy_mod, monkeypatch):
    calls = []
    upstream = object()
    monkeypatch.setattr(
        proxy_mod, "admit_host", lambda host, **_kwargs: calls.append(("admit", host)))
    monkeypatch.setattr(
        proxy_mod.socket, "create_connection",
        lambda target, timeout: calls.append(("connect", target, timeout)) or upstream)

    assert proxy_mod.connect_upstream("example.com", 443, ("93.184.216.34",)) is upstream
    assert calls == [
        ("admit", "example.com"),
        ("connect", ("93.184.216.34", 443), 10),
    ]


def test_proxy_throttle_response_never_contacts_the_upstream(proxy_mod):
    client, peer = socket.socketpair()
    try:
        proxy_mod.throttle(client, "172.30.0.2", "example.com", 8, None)
        response = peer.recv(4096).decode()
    finally:
        client.close()
        peer.close()
    assert response.startswith("HTTP/1.1 429 Too Many Requests\r\n")
    assert "THROTTLE" not in response
    assert "X-Assist-Egress-Result: throttled\r\n" in response
    assert "Retry-After: 8\r\n" in response
    assert response.endswith("request stopped locally\n")


def test_proxy_request_correlation_is_hashed_and_strict(proxy_mod):
    token = "assist-exec-" + "a" * 32
    header = "Proxy-Authorization: Basic " + base64.b64encode(
        f"{token}:".encode()).decode()
    assert proxy_mod.request_correlation(header) == hashlib.sha256(
        token.encode()).hexdigest()[:16]
    assert proxy_mod.request_correlation(
        "Proxy-Authorization: Basic not-base64") is None
    assert proxy_mod.request_correlation(
        "Proxy-Authorization: Basic " + base64.b64encode(b"other:").decode()) is None


# --- denial-signature matcher -------------------------------------------------

@pytest.mark.parametrize("output,hit", [
    ("curl: (56) CONNECT tunnel failed, response 403", True),
    ("curl: (56) Received HTTP code 403 from proxy after CONNECT", True),
    ("Tunnel connection failed: 403 Forbidden", True),
    ("Proxy tunneling failed: Forbidden", True),
    ("The requested URL returned error: 403", False),   # origin's own 403
    ("HTTP error 403 while getting url", False),
    ("connection refused", False),
])
def test_denial_signature(output, hit):
    from assist.sandbox import _looks_like_egress_denial
    assert _looks_like_egress_denial(output) is hit


# --- routes + render ----------------------------------------------------------

@pytest.fixture
def wired_web(tmp_path, monkeypatch):
    from manage import web
    from manage.web import egress as egress_routes
    from manage.web import threads as threads_mod
    st = EgressStore(str(tmp_path / "egress"))
    tid = "t-egress"
    (tmp_path / tid).mkdir()
    monkeypatch.setattr(web.MANAGER, "root_dir", str(tmp_path))
    monkeypatch.setattr(web.MANAGER, "thread_dir", lambda t: str(tmp_path / t))
    monkeypatch.setattr(egress_routes, "EGRESS_STORE", st)
    monkeypatch.setattr(threads_mod, "EGRESS_STORE", st)
    dispatched = []
    monkeypatch.setattr(threads_mod, "_scheduled_dispatch",
                        lambda t, prompt, tz: dispatched.append((t, prompt)))
    monkeypatch.setattr(threads_mod, "_mark_urgent", lambda t: None)
    return st, tid, dispatched


def test_routes_404_when_unconfigured():
    from fastapi.testclient import TestClient
    from manage import web
    from manage.web import egress as egress_routes
    if egress_routes.EGRESS_STORE is not None:
        pytest.skip("egress configured in this environment")
    assert TestClient(web.app).get("/egress").status_code == 404


def test_approve_batch_dispatches_once(wired_web, monkeypatch):
    from fastapi.testclient import TestClient
    from manage import web
    from manage.web import egress as egress_routes
    st, tid, dispatched = wired_web
    st.add_pending(_req(tid=tid, host="a.example.com", task="task A"))
    st.add_pending(_req(tid=tid, host="b.example.com", task="task B"))
    c = TestClient(web.app)
    tok = egress_routes.EGRESS_CSRF
    r = c.post("/egress/hour", data={"token": tok, "tid": tid,
                                     "review": egress_routes.approval_previews(tid)[0]["token"],
                                     "host": "a.example.com", "port": "443",
                                     "redirect": f"/thread/{tid}"},
               follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == f"/thread/{tid}"
    assert dispatched == []                     # b still pending — no dispatch
    c.post("/egress/decline", data={"token": tok, "tid": tid,
                                    "review": next(p["token"] for p in egress_routes.approval_previews(tid)
                                                   if p["host"] == "b.example.com"),
                                    "host": "b.example.com", "port": "443"},
           follow_redirects=False)
    assert len(dispatched) == 1                 # pending set emptied → ONE turn
    _, prompt = dispatched[0]
    assert "a.example.com:443 APPROVED" in prompt and "task A" in prompt
    assert "b.example.com:443 DECLINED" in prompt


def test_approve_requires_csrf_and_live_thread(wired_web):
    from fastapi.testclient import TestClient
    from manage import web
    from manage.web import egress as egress_routes
    st, tid, dispatched = wired_web
    st.add_pending(_req(tid="t-gone", host="a.example.com"))
    c = TestClient(web.app)
    assert c.post("/egress/hour", data={"token": "wrong", "tid": tid,
                                        "host": "a.example.com",
                                        "port": "443"}).status_code == 403
    # deleted thread: record dropped, nothing granted
    c.post("/egress/hour", data={"token": egress_routes.EGRESS_CSRF,
                                 "review": egress_routes.approval_previews("t-gone")[0]["token"],
                                 "tid": "t-gone", "host": "a.example.com",
                                 "port": "443"}, follow_redirects=False)
    assert st.all() == [] and dispatched == []


def test_thread_card_renders_and_clears(wired_web, monkeypatch):
    from fastapi.testclient import TestClient
    from manage import web
    from manage.web.state import _set_status
    st, tid, _ = wired_web
    monkeypatch.setattr(
        web.MANAGER, "get", lambda t, sandbox_backend=None, **k:
        type("C", (), {"get_messages": lambda s: [],
                       "pending_reply": lambda s: None})())
    monkeypatch.setattr("manage.web.threads.get_cached_description",
                        lambda t: "d")
    _set_status(tid, "ready")
    st.add_pending(_req(tid=tid, host="xn--bcher-kva.example",
                        task="fetch the <catalog>"))
    html_out = TestClient(web.app).get(f"/thread/{tid}").text
    assert "Network access request" in html_out
    assert "requested just now" in html_out          # D6's request-age line
    assert "xn--bcher-kva.example:443" in html_out
    assert "punycode" in html_out                       # IDN warning
    assert "&lt;catalog&gt;" in html_out                # task text escaped
    assert "Always allow for this thread" in html_out
    st.resolve(request_key(tid, "xn--bcher-kva.example", 443), "decline")
    assert "Network access request" not in TestClient(web.app).get(
        f"/thread/{tid}").text


def test_global_pending_cap(tmp_path):
    st = _store(tmp_path)
    for i in range(st.GLOBAL_PENDING_CAP):
        assert st.add_pending(_req(tid=f"t{i}", host=f"h{i}.example.com")) is None
    assert st.add_pending(_req(tid="t-extra", host="hx.example.com")) == "global-cap"


def test_take_undispatched_batches_once(tmp_path):
    """The resolution turn enumerates each resolution exactly ONCE — an old
    decline or a long-lived always-grant is not re-announced on later
    batches (review finding: unbounded re-enumeration re-ran old tasks)."""
    from assist.egress.store import resolution_prompt
    st = _store(tmp_path)
    st.add_pending(_req(tid="t1", host="a.example.com", task="task A"))
    st.resolve(request_key("t1", "a.example.com", 443), "always")
    batch1 = st.take_undispatched("t1")
    assert [r.host for r in batch1] == ["a.example.com"]
    assert "task A" in resolution_prompt(batch1)
    assert st.take_undispatched("t1") == []          # never re-announced
    # a later cycle only announces the NEW resolutions
    st.add_pending(_req(tid="t1", host="c.example.com", task="task C"))
    st.resolve(request_key("t1", "c.example.com", 443), "decline")
    batch2 = st.take_undispatched("t1")
    assert [r.host for r in batch2] == ["c.example.com"]
    prompt2 = resolution_prompt(batch2)
    assert "task A" not in prompt2 and "DECLINED" in prompt2


def test_malformed_tid_is_400_not_500(wired_web, monkeypatch):
    from fastapi.testclient import TestClient
    from manage import web
    from manage.web import egress as egress_routes
    from assist.thread_manager import ThreadManager
    # the fixture stubs thread_dir without validation — restore the real
    # validating implementation (bound to the patched root) for this test
    monkeypatch.setattr(web.MANAGER, "thread_dir",
                        lambda t: ThreadManager.thread_dir(web.MANAGER, t))
    c = TestClient(web.app)
    r = c.post("/egress/hour", data={"token": egress_routes.EGRESS_CSRF,
                                     "tid": "../escape", "host": "a.example.com",
                                     "port": "443"})
    assert r.status_code == 400


def test_stale_announced_declines_pruned(tmp_path):
    from dataclasses import replace as _replace
    from assist.egress.store import DECLINED_RETENTION
    st = _store(tmp_path)
    st.add_pending(_req(host="old.example.com"))
    st.resolve(request_key("t1", "old.example.com", 443), "decline")
    st.take_undispatched("t1")                      # announced
    # age it past retention
    recs = st._load()
    k = request_key("t1", "old.example.com", 443)
    recs[k] = _replace(recs[k], created_at=(
        datetime.now(timezone.utc) - DECLINED_RETENTION
        - timedelta(hours=1)).isoformat())
    with st._lock:
        st._mutate(recs)
    assert st.all() == []                           # pruned
    # an UNannounced decline is never pruned (the corrective still needs it)
    st.add_pending(_req(host="new.example.com"))
    st.resolve(request_key("t1", "new.example.com", 443), "decline")
    recs = st._load()
    k2 = request_key("t1", "new.example.com", 443)
    recs[k2] = _replace(recs[k2], created_at=(
        datetime.now(timezone.utc) - DECLINED_RETENTION
        - timedelta(hours=1)).isoformat())
    with st._lock:
        st._mutate(recs)
    assert [r.host for r in st.all()] == ["new.example.com"]


def test_from_dict_strict_dispatched_and_state():
    base = {"host": "a.example.com", "port": 443, "origin_tid": "t1"}
    assert EgressRequest.from_dict({**base, "dispatched": "false"}).dispatched is False
    assert EgressRequest.from_dict({**base, "dispatched": 1}).dispatched is False
    assert EgressRequest.from_dict({**base, "dispatched": True}).dispatched is True
    assert EgressRequest.from_dict({**base, "state": "granted"}) is None


def test_browser_script_connections_share_a_bounded_parallel_window(proxy_mod):
    import concurrent.futures
    now = [100.0]
    throttle = proxy_mod.HostThrottle(clock=lambda: now[0])
    def attempt(_):
        try:
            throttle.admit("scripts.example", burst=8)
            return True
        except proxy_mod.HostThrottleBusy:
            return False
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        assert sum(pool.map(attempt, range(16))) == 8
    with pytest.raises(proxy_mod.HostThrottleBusy):
        throttle.admit("scripts.example")
    now[0] += 2
    for _ in range(8):
        throttle.admit("scripts.example", burst=8)
    with pytest.raises(proxy_mod.HostThrottleBusy) as error:
        throttle.admit("scripts.example", burst=8)
    assert error.value.retry_after_s == 4


@pytest.mark.parametrize("kind,expected", [("hermes", 8), ("sandbox", 1),
                                           ("pi", 1), (None, 1), ("invalid", 1)])
@pytest.mark.parametrize("request_line", ["CONNECT pypi.org:443 HTTP/1.1",
                                         "GET http://pypi.org/resource HTTP/1.1"])
def test_native_client_reuses_browser_burst_without_widening_other_clients(
        proxy_mod, tmp_path, monkeypatch, kind, expected, request_line):
    if kind == "invalid":
        (tmp_path / "client-map.json").write_text(json.dumps({
            "172.20.0.9": {"kind": "hermes", "thread_id": "t1"}}))
    elif kind is not None:
        record_client(str(tmp_path), "172.20.0.9", ClientRecord("t1", "generation", kind))
    monkeypatch.setattr(proxy_mod, "HOST_THROTTLE", proxy_mod.HostThrottle(clock=lambda: 100.0))
    monkeypatch.setattr(proxy_mod, "vet_resolved", lambda *a, **kw: ("93.184.216.34",))
    dials = []

    def connect(*args, **kwargs):
        dials.append(args)
        raise OSError("fixture stops after admission")

    monkeypatch.setattr(socket, "create_connection", connect)
    for _ in range(9):
        client, peer = socket.socketpair()
        try:
            peer.sendall((request_line + "\r\n\r\n").encode())
            proxy_mod.handle(client, ("172.20.0.9", 1234))
        finally:
            client.close()
            peer.close()
    assert len(dials) == expected


@pytest.mark.parametrize("kind,browser,request_line", [
    (kind, browser, line)
    for kind, browser in [("sandbox", False), ("hermes", False), ("sandbox", True)]
    for line in ["CONNECT control.example.test:5050 HTTP/1.1",
                 "GET http://control.example.test:5050/path HTTP/1.1"]
] + [("sandbox", True, "POLICY control.example.test:5050 HTTP/1.1")])
@pytest.mark.parametrize("base", [False, True])
def test_control_destination_denies_base_and_grant_before_dial(
        proxy_mod, tmp_path, monkeypatch, kind, browser, base, request_line):
    host = "control.example.test"
    _write_approval(tmp_path, host=host, port=5050, expires=REVOKED_ONLY)
    record = ClientRecord("t1", "generation", kind)
    record_client(str(tmp_path), "172.20.0.9", record)
    if browser:
        arm_sandbox_browser(str(tmp_path), "172.20.0.9", record)
    if base:
        monkeypatch.setattr(proxy_mod, "ALLOWLIST", proxy_mod.ALLOWLIST | {host})
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, port, **kwargs: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.1.2.3", port))])
    dials = []
    monkeypatch.setattr(proxy_mod, "connect_upstream", lambda *a, **kw: dials.append(a))
    client, peer = socket.socketpair()
    peer.settimeout(1)
    try:
        peer.sendall((request_line + "\r\n\r\n").encode())
        proxy_mod.handle(client, ("172.20.0.9", 1234), browser_listener=browser)
        reply = peer.recv(8192)
    finally:
        client.close()
        peer.close()
    assert b"403 Forbidden" in reply
    assert b"X-Assist-Egress-Result: assist_control_api" in reply
    assert dials == []
    # A public destination on the same port retains the ordinary grant path.
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, port, **kwargs: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))])
    assert proxy_mod.target_policy(host, 5050, "172.20.0.9",
                                   browser_listener=browser) == (("93.184.216.34",), None)


def test_unapproved_destination_never_resolves(proxy_mod, monkeypatch):
    calls = []
    monkeypatch.setattr(proxy_mod, "resolve_targets", lambda *a, **kw: calls.append(a))
    assert proxy_mod.target_policy("unapproved.example.test", 443, "172.20.0.9")[1] == "host_not_approved"
    assert calls == []


def test_approved_mixed_addresses_keep_public_choice(proxy_mod, tmp_path, monkeypatch):
    _write_approval(tmp_path)
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, port, **kwargs: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))
        for ip in ("10.1.2.3", "93.184.216.34")])
    assert proxy_mod.target_policy("api.example.com", 443, "172.20.0.9") == (("93.184.216.34",), None)


def test_base_target_connection_falls_back_without_new_dns(proxy_mod, monkeypatch):
    resolutions = []
    def resolve(host, port, **kwargs):
        resolutions.append((host, port))
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, '', (ip, port))
                for ip in ('93.184.216.34', '93.184.216.35')]
    monkeypatch.setattr(socket, 'getaddrinfo', resolve)
    addresses, rejection = proxy_mod.target_policy('pypi.org', 443, '172.20.0.9')
    assert rejection is None
    connected = object()
    dials = []
    def connect(target, **kwargs):
        dials.append(target)
        if len(dials) == 1:
            raise OSError('synthetic first address unreachable')
        return connected
    monkeypatch.setattr(proxy_mod.socket, 'create_connection', connect)
    assert proxy_mod.connect_upstream('pypi.org', 443, addresses) is connected
    assert resolutions == [('pypi.org', 443)]
    assert dials == [('93.184.216.34', 443), ('93.184.216.35', 443)]
