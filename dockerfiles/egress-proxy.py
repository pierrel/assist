"""Egress allowlist proxy for Assist shell and browser clients.

Exact-match hostname allowlist.  Refuses anything not on the list with
HTTP 403.  Supports both CONNECT (HTTPS tunnel) and HTTP-via-proxy
(absolute-URL request line) so HTTPS traffic to pypi and HTTP traffic
to host.docker.internal:8000 (the local model endpoint) both flow
through the same gate. The local-model host exception requires a valid ordinary
sandbox attribution record; native Hermes/Pi and unattributed clients cannot
use it, including legacy deployments without a client map.
Hermes has a separate exact configured search-authority exception; permanent
control denial and the ordinary allowlist still apply to that search route.

Why custom Python instead of tinyproxy / squid:
  - The codebase prefers audit-friendly pieces (see the C git shim that
    replaced a bash version). Exact policy stays here instead of being
    expressed through a proxy's broad regex configuration.
  - Exact-string match is the security property we want.  A regex
    filter without explicit anchoring lets "evil-pypi.org" match
    "pypi.org" (the dot is a regex metachar) — silent allow.  Owning
    the comparison eliminates that class of bug.
  - No `Filter` regex, no MITM, no CA cert provisioning.  CONNECT is
    plaintext on the request line; we filter on the hostname there.

Allowlist source:
  EGRESS_ALLOWLIST env var (comma-separated) — set by
  SandboxManager._ensure_egress_proxy_running at container-create time.
  No file fallback; the env var is the wire protocol from host to proxy.

User-approved grants (docs/2026-07-21-egress-approval-hitl.org):
  On a base-allowlist MISS only, /approvals (an optional read-only host
  mount) is re-read: approved-hosts.json maps grant keys to {host, port,
  origin_tid, expires_at}. The separate /client-map read-only mount binds
  network IPs to thread and container generation. A grant requires an exact
  (host, port), the connecting client's thread, and a live duration marker.
  Missing or invalid attribution cannot use a grant. Without /approvals,
  ordinary shell clients retain their base-list-only behavior.

  Approved (non-base) hosts additionally pass a RESOLVED-ADDRESS guard:
  resolve, reject private/loopback/link-local/metadata space, and connect
  to the vetted IP — a user-approved hostname is attacker-influenceable
  (DNS rebinding), unlike the operator-curated base entries, so it must
  never be able to point into the host or LAN. Every admitted target, including base
  entries, passes the permanent Assist control-service denial and uses its
  vetted, pinned dial address. Unapproved targets are rejected before DNS. Base entries retain their other ports on both listeners. The browser listener
  additionally requires sandbox ingress and an armed exact-generation map
  record. A policy-only preflight returns the current decision without an
  upstream connection. The 403 body arrives via EGRESS_DENY_BODY in
  assist/egress/guidance.py.

Host throttling:
  Every allowed remote hostname receives new connections on a fixed 2s, 4s,
  8s, 16s, then 60s backoff across all sandbox turns. Excess requests receive
  a local HTTP 429 before reaching the host. The browser listener allows up
  to eight connections per such window so approved parallel scripts can load;
  that allowance is shared per hostname across turns, not per page or tool.
  Positively attributed Hermes clients are exempt from this connection throttle:
  native Chromium and terminal traffic still require destination authorization.
  The local model bridge
  ``host.docker.internal`` is excluded: it is not remote egress and normal
  model execution opens many connections through that name.  CONNECT remains
  opaque TLS forwarding, so this controls new connections rather than claiming
  to inspect encrypted response rate-limit headers.
"""
import base64
import hashlib
import ipaddress
import json
import math
import os
import re
import select
import socket
import sys
import threading
import time
from datetime import datetime, timezone
from urllib.parse import urlparse
from assist.control_api import ControlApiDenied, resolve_targets

LISTEN_PORT = int(os.environ.get("LISTEN_PORT", "8888"))
BROWSER_LISTEN_PORT = 8889
PIPE_TIMEOUT = 600  # seconds of idle on a tunnel before tearing down
APPROVALS_DIR = os.environ.get("APPROVALS_DIR", "/approvals")
CLIENT_MAP_DIR = os.environ.get("CLIENT_MAP_DIR", "/client-map")
NATIVE_SEARCH_TARGET = os.environ.get("EGRESS_NATIVE_SEARCH_TARGET", "")
APPROVALS_MAX_BYTES = 65536
REVOKED_ONLY = "revoked-only"
# Repeated connections to one host start quickly, then reach the one-minute
# ceiling on the fifth request.  This is a fixed proxy boundary, not a
# per-tool/model knob. The browser listener has a bounded eight-connection
# allowance in each shared window; ordinary clients retain one.
HOST_BACKOFF_INTERVALS_S = (2.0, 4.0, 8.0, 16.0, 60.0)
HOST_IDLE_RESET_S = 5 * 60.0
_THROTTLE_PRUNE_THRESHOLD = 256
# The proxy carries ordinary model requests to the local host through this
# name.  It is not remote egress, and throttling it would serialize every
# model call in a normal turn.
_UNTHROTTLED_HOSTS = frozenset({"host.docker.internal"})
_EXECUTION_TOKEN_RE = re.compile(r"assist-exec-[0-9a-f]{32}")


def _network(name: str):
    raw = os.environ.get(name)
    return ipaddress.ip_network(raw, strict=True) if raw else None


SANDBOX_CIDR = _network("EGRESS_SANDBOX_CIDR")
BROWSER_CIDR = _network("EGRESS_BROWSER_CIDR")


def source_kind(client_ip: str) -> str | None:
    """Unknown or overlapping proxy ingress gets no policy fallback."""
    try:
        ip = ipaddress.ip_address(client_ip)
    except ValueError:
        return None
    ordinary = SANDBOX_CIDR is not None and ip in SANDBOX_CIDR
    browser = BROWSER_CIDR is not None and ip in BROWSER_CIDR
    if ordinary == browser:
        return None
    return "browser" if browser else "sandbox"


def load_allowlist() -> frozenset[str]:
    raw = os.environ.get("EGRESS_ALLOWLIST", "")
    return frozenset(h.strip().lower() for h in raw.split(",") if h.strip())


ALLOWLIST = load_allowlist()
DENY_BODY = os.environ.get("EGRESS_DENY_BODY", "").encode("utf-8")
THROTTLE_BODY = os.environ.get("EGRESS_THROTTLE_BODY", "").encode("utf-8")


def log(msg: str) -> None:
    print(f"egress-proxy: {msg}", flush=True)


class HostThrottle:
    """Admit a bounded host window; browser callers may share a small burst."""

    def __init__(self, intervals_s=HOST_BACKOFF_INTERVALS_S,
                 clock=time.monotonic) -> None:
        self._intervals_s = intervals_s
        self._clock = clock
        self._lock = threading.Lock()
        self._states: dict[str, tuple[float, float, int, int]] = {}

    def admit(self, host: str, *, burst: int = 1) -> None:
        """Reserve one connection or raise without creating a waiting thread."""
        now = self._clock()
        with self._lock:
            next_allowed, last_request, count, used = self._states.get(
                host, (now, float("-inf"), 0, 0))
            if now - last_request >= HOST_IDLE_RESET_S:
                next_allowed, count = now, 0
            retry_after = max(1, math.ceil(next_allowed - now))
            if next_allowed > now and used >= burst:
                self._states[host] = (next_allowed, now, count, used)
                raise HostThrottleBusy(retry_after)
            if next_allowed <= now:
                interval_s = self._intervals_s[min(count, len(self._intervals_s) - 1)]
                next_allowed, count, used = now + interval_s, count + 1, 0
            self._states[host] = (next_allowed, now, count, used + 1)
            self._prune(now)

    def _prune(self, now: float) -> None:
        if len(self._states) <= _THROTTLE_PRUNE_THRESHOLD:
            return
        self._states = {
            host: state for host, state in self._states.items()
            if now - state[1] < HOST_IDLE_RESET_S
        }


class HostThrottleBusy(Exception):
    """A local rate limit that prevented an upstream connection."""

    def __init__(self, retry_after_s: int) -> None:
        self.retry_after_s = retry_after_s


HOST_THROTTLE = HostThrottle()


def admit_host(host: str, *, browser_burst: bool = False, native_client: bool = False) -> None:
    """Apply the shared remote-host admission boundary before connect."""
    if native_client or host in _UNTHROTTLED_HOSTS:
        return
    if browser_burst:
        HOST_THROTTLE.admit(host, burst=8)
    else:
        HOST_THROTTLE.admit(host)


def connect_upstream(host: str, port: int,
                     dial_addresses: tuple[str, ...], *,
                     browser_burst: bool = False, native_client: bool = False) -> socket.socket:
    """Admit once, then try vetted numeric addresses without resolving again."""
    admit_host(host, browser_burst=browser_burst, native_client=native_client)
    for address in dial_addresses:
        try:
            return socket.create_connection((address, port), timeout=10)
        except OSError as error:
            last_error = error
    raise last_error


def deny(client: socket.socket, host: str, reason: str) -> None:
    log(f"DENY {host} ({reason})")
    try:
        code = reason if re.fullmatch(r"[a-z_]+", reason) else "proxy_denied"
        body = (b"Assist control APIs are unavailable to agents; egress approval cannot allow them.\n"
                if reason == "assist_control_api" else DENY_BODY)
        client.sendall(
            b"HTTP/1.1 403 Forbidden\r\n"
            b"Content-Type: text/plain\r\n"
            + f"X-Assist-Egress-Result: {code}\r\n".encode()
            + f"Content-Length: {len(body)}\r\n".encode()
            + b"Connection: close\r\n\r\n" + body
        )
    except OSError:
        pass


def request_correlation(header_block: str) -> str | None:
    """Return a hashed per-execution proxy marker, if one is well formed.

    The sandbox host sets a fresh username in its proxy URL for every command.
    Clients put it in Proxy-Authorization, which is visible before a CONNECT
    tunnel starts. Hash it before logging: the log only needs a correlation
    marker and must not retain the token itself.
    """
    for line in header_block.split("\r\n"):
        name, separator, value = line.partition(":")
        if not separator or name.strip().lower() != "proxy-authorization":
            continue
        scheme, separator, encoded = value.strip().partition(" ")
        if scheme.lower() != "basic" or not separator:
            return None
        try:
            username, _, _ = base64.b64decode(encoded, validate=True).decode(
                "utf-8").partition(":")
        except (UnicodeDecodeError, ValueError):
            return None
        if _EXECUTION_TOKEN_RE.fullmatch(username):
            return hashlib.sha256(username.encode()).hexdigest()[:16]
        return None
    return None


def throttle(client: socket.socket, client_ip: str, host: str,
             retry_after_s: int, correlation: str | None) -> None:
    """Return a local bounded-rate response without contacting the host."""
    # The host backend reads timestamped proxy events matching both this
    # container's egress-network IP and its fresh execution marker. That is
    # trusted provenance for clients which discard a 429 body and headers.
    log(f"THROTTLE client={client_ip} host={host} retry after {retry_after_s}s "
        f"execution={correlation or '-'}")
    try:
        client.sendall(
            b"HTTP/1.1 429 Too Many Requests\r\n"
            b"Content-Type: text/plain\r\n"
            b"X-Assist-Egress-Result: throttled\r\n"
            + f"Retry-After: {retry_after_s}\r\n".encode()
            + f"Content-Length: {len(THROTTLE_BODY)}\r\n".encode()
            + b"Connection: close\r\n\r\n" + THROTTLE_BODY
        )
    except OSError:
        pass


def _read_small_json(name: str, directory: str = APPROVALS_DIR) -> dict:
    """Fail-closed read of one /approvals file: any problem — missing,
    oversized, unparseable, wrong shape — is an empty dict (base list only)."""
    path = os.path.join(directory, name)
    try:
        if os.path.getsize(path) > APPROVALS_MAX_BYTES:
            log(f"ignoring oversized {name}")
            return {}
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _grant_live(expires_at) -> bool:
    if expires_at == REVOKED_ONLY:
        return True
    try:
        exp = datetime.fromisoformat(str(expires_at))
        return exp.tzinfo is not None and exp > datetime.now(timezone.utc)
    except Exception:
        return False


def client_record(client_ip: str, kind: str) -> dict | None:
    """Read exact-kind attribution; a Pi marker never grants shell approval."""
    value = _read_small_json("client-map.json", CLIENT_MAP_DIR).get(client_ip)
    if not isinstance(value, dict) or value.get("kind") != kind:
        return None
    required = {"thread_id", "generation", "kind"}
    if kind == "browser" or (kind == "sandbox" and "browser_mode" in value):
        required.add("browser_mode")
        if value.get("browser_mode") == "internal":
            required.update({"internal_host", "internal_port"})
        elif value.get("browser_mode") != "public":
            return None
    elif kind == "sandbox" and "browser_armed" in value:
        if value["browser_armed"] is not True:
            return None
        required.add("browser_armed")
    if set(value) != required:
        return None
    if (not isinstance(value.get("thread_id"), str)
            or not value["thread_id"] or len(value["thread_id"]) > 128
            or not isinstance(value.get("generation"), str)
            or not value["generation"] or len(value["generation"]) > 128):
        return None
    if value.get("browser_mode") == "internal":
        internal_host = value["internal_host"]
        if (not isinstance(internal_host, str) or not internal_host
                or internal_host != internal_host.lower()
                or internal_host not in ALLOWLIST
                or type(value["internal_port"]) is not int
                or not 1 <= value["internal_port"] <= 65535):
            return None
    return value


def approved_target(host: str, port: int, tid: str | None) -> bool:
    """True iff a live, thread-matching grant covers (host, port) for the
    thread that owns the connecting sandbox. Direct key lookup (the
    projection is keyed ``tid:host:port``), but the ENTRY's own fields are
    the authority — the key is never trusted on its own. Fail-closed on
    every parse problem."""
    if not tid:
        return False
    entry = _read_small_json("approved-hosts.json").get(f"{tid}:{host}:{port}")
    if not isinstance(entry, dict):
        return False
    try:
        return (str(entry["host"]).lower() == host
                and int(entry["port"]) == port
                and str(entry["origin_tid"]) == str(tid)
                and _grant_live(entry.get("expires_at")))
    except Exception:
        return False


def vet_resolved(host: str, port: int, *, global_only: bool = True) -> tuple[str, ...] | None:
    """Resolve once, enforce permanent denial, and retain vetted dial candidates."""
    try:
        return resolve_targets(host, port, public_only=global_only)
    except OSError:
        return None


def target_policy(host: str, port: int, client_ip: str,
                  *, browser_listener: bool = False) -> tuple[tuple[str, ...] | None, str | None]:
    """Return vetted dial candidates and no error, or a stable denial reason."""
    kind = source_kind(client_ip)
    if kind is None:
        return None, "unknown_proxy_source"
    if kind == "browser" or browser_listener and kind != "sandbox":
        return None, "browser_attribution_missing"
    record = client_record(client_ip, kind)
    if kind == "sandbox" and record is None:
        record = client_record(client_ip, "hermes")
    # Native model access belongs to the host relay. Requiring positive
    # ordinary attribution also closes this route when the map is absent,
    # malformed or unreadable. Hermes may reach only the host-configured search
    # authority, which SandboxManager proves distinct from the local model.
    # The allowlist and permanent control-service denial still apply below.
    native_search = (record is not None and record["kind"] == "hermes"
                     and f"{host}:{port}" == NATIVE_SEARCH_TARGET)
    if (host == "host.docker.internal" and (record is None or record["kind"] != "sandbox")
            and not native_search):
        return None, "host_requires_ordinary_attribution"
    if browser_listener:
        if record is None or record.get("browser_armed") is not True:
            return None, "browser_attribution_missing"
    if host not in ALLOWLIST:
        if not approved_target(host, port, record["thread_id"] if record else None):
            return None, "host_not_approved"
    try:
        address = vet_resolved(host, port, global_only=host not in ALLOWLIST)
    except ControlApiDenied:
        return None, "assist_control_api"
    except (OSError, ValueError):
        return None, "destination_unavailable"
    if address is None:
        return None, ("destination_unavailable" if host in ALLOWLIST
                      else "approved_address_not_public")
    return address, None


def pipe(a: socket.socket, b: socket.socket) -> None:
    """Bidirectional byte pump with idle timeout."""
    try:
        while True:
            r, _, _ = select.select([a, b], [], [], PIPE_TIMEOUT)
            if not r:
                return
            for s in r:
                try:
                    data = s.recv(8192)
                except OSError:
                    return
                if not data:
                    return
                other = b if s is a else a
                try:
                    other.sendall(data)
                except OSError:
                    return
    except Exception as e:
        log(f"pipe error: {e}")


def read_request_head(client: socket.socket) -> tuple[str, bytes]:
    """Read until \\r\\n\\r\\n; return (head, leftover_body_bytes)."""
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = client.recv(4096)
        if not chunk:
            return "", b""
        buf += chunk
        if len(buf) > 65536:
            raise ValueError("request head exceeds 64KB")
    head, _, rest = buf.partition(b"\r\n\r\n")
    return head.decode("latin-1"), rest


def handle(client: socket.socket, addr, browser_listener: bool = False) -> None:
    upstream = None
    try:
        client.settimeout(30)
        try:
            head, body = read_request_head(client)
        except ValueError as e:
            deny(client, "<oversize>", str(e))
            return
        if not head:
            return
        request_line, _, header_block = head.partition("\r\n")
        correlation = request_correlation(header_block)
        parts = request_line.split(" ")
        if len(parts) != 3:
            deny(client, "<malformed>", "bad_request")
            return
        method, target, _ = parts
        # Native Chromium shares the turn container with terminal tools. Exempt
        # only a valid host-owned Hermes row from the connection throttle.
        native_client = client_record(addr[0], "hermes") is not None

        if method in {"CONNECT", "POLICY"}:
            if method == "POLICY" and not browser_listener:
                deny(client, "<policy>", "bad_request")
                return
            host, _, port_str = target.partition(":")
            host = host.lower()  # DNS hostnames are case-insensitive (RFC 4343)
            if (len(host) > 253 or not re.fullmatch(r"[a-z0-9.-]+", host)
                    or method == "POLICY" and not port_str):
                deny(client, "<malformed>", "bad_request")
                return
            try:
                port = int(port_str) if port_str else 443
            except ValueError:
                deny(client, host, "bad_port")
                return
            if not 1 <= port <= 65535:
                deny(client, host, "bad_port")
                return
            dial_addresses, rejection = target_policy(
                host, port, addr[0], browser_listener=browser_listener)
            if method == "POLICY":
                reason = rejection or "allowed"
                status = b"403 Forbidden" if rejection else b"200 OK"
                client.sendall(
                    b"HTTP/1.1 " + status + b"\r\n"
                    + f"X-Assist-Egress-Result: {reason}\r\n".encode()
                    + b"Content-Length: 0\r\nConnection: close\r\n\r\n")
                return
            if rejection:
                deny(client, host, rejection)
                return
            try:
                upstream = connect_upstream(host, port, dial_addresses,
                                            browser_burst=browser_listener, native_client=native_client)
            except HostThrottleBusy as e:
                throttle(client, addr[0], host, e.retry_after_s, correlation)
                return
            except OSError as e:
                deny(client, host, f"upstream connect failed: {e}")
                return
            if host not in ALLOWLIST:
                log(f"ALLOW-APPROVED CONNECT {host}:{port} via {dial_addresses}")
            else:
                log(f"ALLOW CONNECT {host}:{port}")
            client.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            client.settimeout(None)
            upstream.settimeout(None)
            pipe(client, upstream)
            return

        # HTTP via proxy: request line is "METHOD http://host[:port]/path HTTP/1.1".
        # We do NOT accept https:// here — an HTTPS absolute-URI on a
        # non-CONNECT method would mean the client expects us to do
        # the TLS handshake to upstream, which we don't (CONNECT is the
        # right verb for that).  Refuse instead of silently sending
        # plaintext HTTP to port 443 and confusing everyone.
        if not target.startswith("http://"):
            deny(client, "<malformed>", "bad_request")
            return
        u = urlparse(target)
        host = (u.hostname or "").lower()
        try:
            port = u.port or 80
        except ValueError:
            deny(client, host, "bad_port")
            return
        if not host or not 1 <= port <= 65535 or u.username or u.password:
            deny(client, host or "<malformed>", "bad_request")
            return
        dial_addresses, rejection = target_policy(
            host, port, addr[0], browser_listener=browser_listener)
        if rejection:
            deny(client, host, rejection)
            return
        path = u.path or "/"
        if u.query:
            path += "?" + u.query
        kept_headers = []
        for line in header_block.split("\r\n"):
            if not line:
                continue
            name = line.split(":", 1)[0].strip().lower()
            if name in ("proxy-connection", "proxy-authorization", "connection"):
                continue
            kept_headers.append(line)
        new_request = f"{method} {path} HTTP/1.1\r\n"
        if not any(h.split(":", 1)[0].strip().lower() == "host" for h in kept_headers):
            new_request += f"Host: {u.netloc}\r\n"
        new_request += "Connection: close\r\n"
        for h in kept_headers:
            new_request += h + "\r\n"
        new_request += "\r\n"
        try:
            upstream = connect_upstream(host, port, dial_addresses,
                                            browser_burst=browser_listener, native_client=native_client)
        except HostThrottleBusy as e:
            throttle(client, addr[0], host, e.retry_after_s, correlation)
            return
        except OSError as e:
            deny(client, host, f"upstream connect failed: {e}")
            return
        if dial_addresses:
            log(f"ALLOW {method} {host}:{port} via {dial_addresses}")
        else:
            log(f"ALLOW {method} {host}:{port}")
        upstream.sendall(new_request.encode("latin-1") + body)
        client.settimeout(None)
        upstream.settimeout(None)
        pipe(client, upstream)
    except Exception as e:
        log(f"handler error from {addr}: {e}")
    finally:
        try:
            client.close()
        except OSError:
            pass
        if upstream is not None:
            try:
                upstream.close()
            except OSError:
                pass


def main() -> int:
    if not ALLOWLIST:
        log("ERROR: empty allowlist (EGRESS_ALLOWLIST env unset or empty).  "
            "Refusing to start fail-open.")
        return 2
    if SANDBOX_CIDR is None or (BROWSER_CIDR is not None
                                and SANDBOX_CIDR.overlaps(BROWSER_CIDR)):
        log("ERROR: invalid proxy ingress networks")
        return 2
    log(f"allowlist ({len(ALLOWLIST)} entries): {sorted(ALLOWLIST)}")
    if BROWSER_LISTEN_PORT == LISTEN_PORT or not 1 <= BROWSER_LISTEN_PORT <= 65535:
        log("ERROR: invalid browser proxy port")
        return 2
    listeners = []
    for port in (LISTEN_PORT, BROWSER_LISTEN_PORT):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", port))
        srv.listen(64)
        listeners.append(srv)
        log(f"listening on 0.0.0.0:{port}")
    while True:
        ready, _, _ = select.select(listeners, [], [])
        for srv in ready:
            client, addr = srv.accept()
            threading.Thread(target=handle,
                             args=(client, addr, srv is listeners[1]),
                             daemon=True).start()


if __name__ == "__main__":
    sys.exit(main() or 0)
