"""A retained Hermes generation's private provider and parking boundary.

Native hooks coordinate safe points. Only this host relay grants provider
access; a hook failure cannot grant a request while the generation is parked.
"""
from __future__ import annotations

import http.client
import base64
from contextlib import contextmanager
import ipaddress
import inspect
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import socket
import socketserver
import ssl
import stat
import subprocess
import sys
import threading
import time
import uuid
from urllib.parse import unquote, urlencode, urlsplit

from assist.control_api import ControlApiDenied, resolve_targets


_MAX_BODY = 2 * 1024 * 1024
_ROUTING_SECONDS = 4.0
_ROUTING_CONNECT_SECONDS = 0.5


def _routing_addresses(host, port, timeout):
    """Resolve configured hostnames in a bounded, reaped child, never a stuck thread."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        script = ("import json,socket,sys; print(json.dumps([[int(v[0]),v[4]] for v in "
                  "socket.getaddrinfo(sys.argv[1],int(sys.argv[2]),type=socket.SOCK_STREAM)][:8]))")
        try:
            result = subprocess.run([sys.executable, "-I", "-c", script, host, str(port)],
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    timeout=timeout, check=True)
        except subprocess.TimeoutExpired as error:
            raise HermesRelayError("Routing service name resolution timed out") from error
        except (OSError, subprocess.CalledProcessError) as error:
            raise HermesRelayError("Routing service name resolution failed") from error
        return [(family, tuple(endpoint)) for family, endpoint in json.loads(result.stdout)]
    if address.version == 4:
        return [(socket.AF_INET, (host, port))]
    return [(socket.AF_INET6, (host, port, 0, 0))]


class HermesRelayError(RuntimeError):
    pass


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, *args):
        self.slots = threading.BoundedSemaphore(32)
        super().__init__(*args)

    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()


class HermesProviderRelay:
    """Fence native provider traffic and explicitly bound host-tool requests."""

    def __init__(self, directory: Path, upstream_url: str, api_key: str,
                 model: str, context_length: int, admitted, *, egress_tools=(), steering=None,
                 extraction_allowed=None, container_mounts=()):
        endpoint = urlsplit(upstream_url)
        if (endpoint.scheme not in {"http", "https"}
                or endpoint.hostname not in {"127.0.0.1", "::1", "localhost"}
                or endpoint.username or endpoint.password or endpoint.query
                or endpoint.fragment or endpoint.path.rstrip("/") != "/v1"):
            raise HermesRelayError("Hermes requires the configured local model endpoint")
        self.endpoint, self.api_key, self.model = endpoint, api_key, model
        self.context_length, self.admitted = context_length, admitted
        self.slice_expired = lambda: False
        self.egress_tools = {tool.__name__: tool for tool in egress_tools}
        self.steering = steering
        self.extraction_allowed = extraction_allowed
        self.container_mounts = tuple(os.path.realpath(path) for path in container_mounts)
        self.condition = threading.Condition()
        self.operations: dict[str, str] = {}
        self.connections: dict[http.client.HTTPConnection, socket.socket | None] = {}
        self.pausing = self.parked = self.stopped = False
        self.changed = threading.Event()
        self.result: dict | None = None
        self.started = False
        self.socket_path = directory / "provider.sock"
        handler = type("HermesProviderHandler", (_Handler,), {"relay": self})
        self.server = _Server(str(self.socket_path), handler)
        os.chmod(self.socket_path, 0o600)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       name="hermes-provider-relay", daemon=True)

    def start(self):
        self.thread.start()
        self.started = True

    def boundary(self, value: dict):
        operation, kind = value.get("operation"), value.get("kind")
        if not isinstance(operation, str) or not operation or len(operation) > 256:
            raise HermesRelayError("Invalid native operation")
        if kind not in {"model", "auxiliary", "tool"}:
            raise HermesRelayError("Invalid native operation kind")
        with self.condition:
            # An active model/tool may need nested auxiliary calls to finish.
            # New outer operations wait, so that finite active set can drain.
            while self.pausing and not self.stopped and not (
                    kind == "auxiliary" and any(
                        active != "auxiliary" for active in self.operations.values())):
                self.condition.wait()
            if self.stopped:
                raise HermesRelayError("Hermes generation has stopped")
            if operation in self.operations:
                raise HermesRelayError("Duplicate native operation")
            # Joined delegation waits for children; counting that wait would
            # prevent those children from parking before the parent returns.
            if not (kind == "tool" and value.get("tool") == "delegate_task"):
                self.operations[operation] = kind
            self.changed.set()

    def settle(self, operation):
        with self.condition:
            self.operations.pop(operation, None)
            self.changed.set()
            self.condition.notify_all()

    def steer(self, value):
        """Exchange journal tickets without granting a native model request."""
        consumed = value.get("consumed", [])
        if (not isinstance(consumed, list) or len(consumed) > 256
                or any(not isinstance(item, str) or not item or len(item) > 256
                       for item in consumed)):
            raise HermesRelayError("Invalid native steering receipt")
        with self.condition:
            if self.stopped or self.result is not None:
                raise HermesRelayError("Native steering has ended")
        if not self.admitted():
            raise HermesRelayError("Native steering does not own admission")
        # Journal I/O must not hold the relay lock needed by cancellation and
        # parking. The callback rechecks the durable logical owner itself.
        tickets = self.steering(consumed, peek=bool(value.get("peek", True))) if self.steering is not None else []
        return {"messages": tickets if value.get("peek", True) else []}

    def request_pause(self) -> bool:
        """Close cooperative admission; report when native calls have drained."""
        with self.condition:
            self.pausing = True
            return not self.operations and not self.connections

    def confirm_parked(self):
        with self.condition:
            if not self.pausing or self.operations or self.connections:
                raise HermesRelayError("Hermes generation is not quiescent")
            self.parked = True

    def resume(self):
        with self.condition:
            if self.stopped or not self.parked:
                raise HermesRelayError("Hermes generation cannot resume")
            self.pausing = self.parked = False
            self.condition.notify_all()

    def stop_admission(self):
        with self.condition:
            self.stopped = True
            sockets = tuple(self.connections.values())
            self.condition.notify_all()
            self.changed.set()
        for transport in sockets:
            if transport is not None:
                try:
                    transport.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            # The forwarding thread owns close; shutdown wakes its active read.

    def close(self, *, drain_egress=True):
        """Close provider transport; lifecycle closure also drains host writes.

        Native middleware entries may never settle after worker termination.
        Only host-owned egress operations can delay lifecycle closure; model
        revocation excludes those writes and retains their cleanup owner.
        """
        self.stop_admission()
        if self.started:
            self.server.shutdown()
        self.server.server_close()
        if self.started:
            self.thread.join(timeout=5)
        with self.condition:
            if not self.condition.wait_for(lambda: not self.connections, timeout=5):
                raise HermesRelayError("Hermes provider drain is unconfirmed")
            if drain_egress and not self.condition.wait_for(
                    lambda: "egress" not in self.operations.values(), timeout=5):
                raise HermesRelayError("Hermes egress drain is unconfirmed")
        self.socket_path.unlink(missing_ok=True)

    def forward(self, handler, body: bytes):
        value = json.loads(body)
        if not isinstance(value, dict) or value.get("model") != self.model:
            raise HermesRelayError("Native request selected an unavailable model")
        endpoint = self.endpoint
        connection_type = (http.client.HTTPSConnection if endpoint.scheme == "https"
                           else http.client.HTTPConnection)
        connection = connection_type(endpoint.hostname, endpoint.port, timeout=5)
        with self.condition:
            if (self.stopped or self.parked or not self.admitted()
                    or self.pausing and not self.operations):
                raise HermesRelayError("Hermes does not own model admission")
            self.connections[connection] = None
            try:
                # Connect/send is bounded. Cancellation cannot close an unstarted
                # connection and then let this thread reopen it afterward.
                connection.request("POST", "/v1/chat/completions", body=body, headers={
                    "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
                # HTTPConnection detaches its socket for a Connection: close
                # response. Retain the transport until its reader exits.
                self.connections[connection] = connection.sock
            except BaseException:
                self.connections.pop(connection, None)
                connection.close()
                raise
        try:
            # Native RPC deadlines and the owning Run bound execution. An extra
            # relay idle deadline would truncate valid native local-model waits.
            connection.sock.settimeout(None)
            response = connection.getresponse()
            streaming = (value.get("stream") is True and 200 <= response.status < 300
                         and response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
                         == "text/event-stream")
            handler.provider_response_started = True
            handler.send_response(response.status)
            handler.send_header("Content-Type", response.getheader("Content-Type", "application/json"))
            handler.send_header("Connection", "close")
            handler.end_headers()
            transferred = 0
            while chunk := response.read1(65536):
                transferred += len(chunk)
                # Streaming output is incremental; native deadlines and Run
                # cancellation bound it instead of a cumulative JSON-body cap.
                if not streaming and transferred > _MAX_BODY:
                    raise HermesRelayError("Native provider response exceeds its bound")
                handler.wfile.write(chunk)
                handler.wfile.flush()
        finally:
            connection.close()
            with self.condition:
                self.connections.pop(connection, None)
                self.changed.set()
                self.condition.notify_all()

    @contextmanager
    def routing(self):
        """Own one native routing call's sockets and whole-call deadline."""
        deadline = time.monotonic() + _ROUTING_SECONDS
        active = {}
        active_lock = threading.Lock()
        expired = threading.Event()

        def interrupt():
            expired.set()
            with active_lock:
                transports = tuple(active.values())
            for transport in transports:
                if transport is not None:
                    try:
                        transport.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass

        def remaining():
            # Recheck each request against the current in-memory queue slice.
            # Transport shutdown also revokes I/O, without a journal read.
            if self.stopped or self.slice_expired():
                raise HermesRelayError("Native routing was stopped")
            left = deadline - time.monotonic()
            if expired.is_set() or left <= 0:
                raise HermesRelayError("Native routing exceeded its deadline")
            return left

        def get(url, params):
            remaining()
            parsed = urlsplit(url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                raise HermesRelayError("Configured routing service URL is invalid")
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            endpoints = _routing_addresses(parsed.hostname, port,
                                           min(_ROUTING_CONNECT_SECONDS, remaining()))
            target = parsed.path or "/"
            query = "&".join(part for part in (parsed.query, urlencode(params)) if part)
            if query:
                target += "?" + query
            headers = {"Connection": "close", "User-Agent": "Assist/native-routing"}
            if parsed.username is not None:
                credential = unquote(parsed.username) + ":" + unquote(parsed.password or "")
                headers["Authorization"] = "Basic " + base64.b64encode(credential.encode()).decode()
            for family, endpoint in endpoints:
                remaining()
                connection = http.client.HTTPConnection(parsed.hostname, port)
                transport = socket.socket(family, socket.SOCK_STREAM)
                connection.sock = transport
                connected = False
                response = None
                with self.condition:
                    self.connections[connection] = transport
                with active_lock:
                    active[connection] = transport
                try:
                    transport.settimeout(min(_ROUTING_CONNECT_SECONDS, remaining()))
                    transport.connect(endpoint)
                    connected = True
                    transport.settimeout(remaining())
                    if parsed.scheme == "https":
                        context = ssl.create_default_context()
                        transport = context.wrap_socket(transport, server_hostname=parsed.hostname,
                                                        do_handshake_on_connect=False)
                        connection.sock = transport
                        with self.condition:
                            self.connections[connection] = transport
                        with active_lock:
                            active[connection] = transport
                        remaining()
                        transport.do_handshake()
                    remaining()
                    connection.request("GET", target, headers=headers)
                    response = connection.getresponse()
                    if not 200 <= response.status < 300:
                        raise HermesRelayError(f"Routing service returned HTTP {response.status}")
                    body = response.read(_MAX_BODY + 1)
                    remaining()
                    if len(body) > _MAX_BODY:
                        raise HermesRelayError("Routing service response exceeds the host-tool limit")
                    # read(amt) permits early EOF without raising IncompleteRead.
                    if response.length not in (None, 0):
                        raise HermesRelayError("Routing service response ended before its declared length")
                    try:
                        return json.loads(body)
                    except (ValueError, UnicodeError) as error:
                        raise HermesRelayError("Routing service returned invalid JSON") from error
                except (OSError, http.client.HTTPException) as error:
                    remaining()
                    if connected:
                        raise HermesRelayError("Routing service request failed") from error
                finally:
                    if response is not None:
                        response.close()
                    connection.close()
                    with active_lock:
                        active.pop(connection, None)
                    with self.condition:
                        self.connections.pop(connection, None)
                        self.condition.notify_all()
            raise HermesRelayError("Routing service connection failed")

        timer = threading.Timer(max(0, deadline - time.monotonic()), interrupt)
        timer.daemon = True
        timer.start()
        try:
            yield get
        finally:
            timer.cancel()
            timer.join()

    def egress(self, value):
        """Invoke only registered host tools under the current admission fence."""
        name, arguments = value.get("name"), value.get("arguments")
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise HermesRelayError("Invalid egress request")
        tool = self.egress_tools.get(name)
        if tool is None:
            raise HermesRelayError("Egress tool is unavailable")
        try:
            inspect.signature(tool).bind(**arguments)
        except TypeError as error:
            raise HermesRelayError("Invalid egress arguments") from error
        with self.condition:
            if (self.stopped or self.parked or not self.admitted()
                    or self.pausing and not self.operations):
                raise HermesRelayError("Native egress request is no longer admitted")
            operation = uuid.uuid4().hex
            self.operations[operation] = "egress"
        try:
            # Track host work independently of native middleware. Store I/O
            # must not hold the lock needed to revoke provider admission.
            return {"result": tool(**arguments)}
        finally:
            self.settle(operation)

    def tavily(self, handler, operation, body):
        """Forward the two native web operations with a host-only credential."""
        with self.condition:
            if (self.stopped or self.parked or not self.admitted()
                    or self.pausing and not self.operations):
                raise HermesRelayError("Native web request is no longer admitted")
            ticket = uuid.uuid4().hex
            self.operations[ticket] = "egress"
        try:
            self._tavily(handler, operation, body)
        finally:
            self.settle(ticket)

    def _tavily(self, handler, operation, body):
        try:
            value = json.loads(body)
        except ValueError as error:
            raise HermesRelayError("Invalid Tavily request") from error
        if not isinstance(value, dict):
            raise HermesRelayError("Invalid Tavily request")
        if operation == "search":
            if (set(value) != {"query", "max_results", "include_raw_content", "include_images"}
                    or not isinstance(value["query"], str) or not 0 < len(value["query"]) <= 10000
                    or type(value["max_results"]) is not int or not 1 <= value["max_results"] <= 20
                    or value["include_raw_content"] is not False or value["include_images"] is not False):
                raise HermesRelayError("Invalid native search arguments")
        elif operation == "extract":
            urls = value.get("urls")
            if (set(value) != {"urls", "include_images"} or value["include_images"] is not False
                    or not isinstance(urls, list) or not 1 <= len(urls) <= 20):
                raise HermesRelayError("Invalid native extraction arguments")
            for url in urls:
                if not isinstance(url, str) or len(url) > 16384:
                    raise HermesRelayError("Invalid extraction URL")
                try:
                    parsed = urlsplit(url)
                    port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
                except ValueError as error:
                    raise HermesRelayError("Invalid extraction URL") from error
                if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                        or parsed.username is not None or parsed.password is not None
                        or not 1 <= port <= 65535):
                    raise HermesRelayError("Invalid extraction URL")
                if (self.extraction_allowed is None
                        or not self.extraction_allowed(parsed.hostname.lower(), port)):
                    raise HermesRelayError("Extraction destination is not approved for this thread")
                try:
                    resolve_targets(parsed.hostname, port, public_only=True)
                except ControlApiDenied as error:
                    raise HermesRelayError("Extraction cannot access Assist control APIs; no Tavily request was sent") from error
                except (OSError, ValueError) as error:
                    raise HermesRelayError("Extraction destination could not be validated; no Tavily request was sent") from error
        else:
            raise HermesRelayError("Tavily operation is unavailable")

        # Never use the legacy worker credential, or place this value in a
        # generation mount, request file, native config or worker environment.
        key_path = os.environ.get("TAVILY_API_KEY_FILE")
        if not key_path:
            raise HermesRelayError("Host Tavily key is not configured")
        resolved_key = os.path.realpath(key_path)
        if any(os.path.commonpath((resolved_key, mount)) == mount
               for mount in self.container_mounts + (str(self.socket_path.parent),)):
            raise HermesRelayError("Host Tavily key must be outside container mounts")
        try:
            descriptor = os.open(key_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError as error:
            raise HermesRelayError("Host Tavily key file is unavailable") from error
        with os.fdopen(descriptor, "rb") as stream:
            info = os.fstat(stream.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or info.st_mode & 0o077):
                raise HermesRelayError("Host Tavily key file is unavailable")
            key = stream.read(4097).strip()
        if not key or len(key) > 4096 or any(byte < 33 or byte > 126 for byte in key):
            raise HermesRelayError("Host Tavily key file is invalid")
        connection = http.client.HTTPSConnection("api.tavily.com", timeout=5)
        # Register before connect so parking waits. Cancellation may happen
        # during connect; recheck after it, before sending the host credential.
        with self.condition:
            if (self.stopped or self.parked or not self.admitted()
                    or self.pausing and not self.operations):
                raise HermesRelayError("Native web request is no longer admitted")
            self.connections[connection] = None
        try:
            connection.connect()
            with self.condition:
                if self.stopped or self.parked or not self.admitted():
                    raise HermesRelayError("Native web request is no longer admitted")
                connection.request("POST", "/" + operation, body=body, headers={
                    "Content-Type": "application/json", "Authorization": "Bearer " + key.decode("ascii")})
                self.connections[connection] = connection.sock
            connection.sock.settimeout(60)
            response = connection.getresponse()
            payload = response.read(_MAX_BODY + 1)
            if len(payload) > _MAX_BODY or key in payload:
                raise HermesRelayError("Tavily response is unavailable")
            if 300 <= response.status < 400:
                raise HermesRelayError("Tavily redirected; request was not followed")
            # Decode before the second secret check so JSON escaping cannot
            # reflect the host credential into native tool results.
            try:
                decoded = json.loads(payload)
            except ValueError as error:
                raise HermesRelayError("Tavily returned an invalid response") from error
            if (not isinstance(decoded, dict)
                    or key.decode("ascii") in json.dumps(decoded, ensure_ascii=False)
                    or response.status < 300 and not isinstance(decoded.get("results"), list)):
                raise HermesRelayError("Tavily response is invalid")
            # Return JSON only; upstream headers cannot expose host credentials.
            handler.send_response(response.status)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(payload)))
            handler.end_headers()
            handler.wfile.write(payload)
        finally:
            connection.close()
            with self.condition:
                self.connections.pop(connection, None)
                self.changed.set()
                self.condition.notify_all()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        if self.path != "/v1/models":
            self.send_error(404)
            return
        self._json({"data": [{"id": self.relay.model, "object": "model",
                              "context_length": self.relay.context_length}]})

    def _json(self, value):
        body = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        self.connection.settimeout(5)
        try:
            size = int(self.headers.get("Content-Length", "-1"))
            if not 0 <= size <= _MAX_BODY or self.headers.get("Transfer-Encoding"):
                raise HermesRelayError("Invalid request size")
            body = self.rfile.read(size)
            if len(body) != size:
                raise HermesRelayError("Incomplete native request")
            if self.path == "/v1/chat/completions":
                self.relay.forward(self, body)
                return
            if self.path in {"/tavily/search", "/tavily/extract"}:
                self.relay.tavily(self, self.path.rsplit("/", 1)[1], body)
                return
            value = json.loads(body)
            if not isinstance(value, dict):
                raise HermesRelayError("Invalid native control request")
            if self.path == "/boundary":
                self.relay.boundary(value)
            elif self.path == "/egress":
                self._json(self.relay.egress(value))
                return
            elif self.path == "/steering":
                self._json(self.relay.steer(value))
                return
            elif self.path == "/settled":
                self.relay.settle(value.get("operation"))
            elif self.path == "/result":
                if not isinstance(value.get("reply"), str) or type(value.get("failed")) is not bool:
                    raise HermesRelayError("Invalid native result")
                with self.relay.condition:
                    if self.relay.result is not None or self.relay.stopped:
                        raise HermesRelayError("Native result is no longer admitted")
                    self.relay.result = value
                    self.relay.changed.set()
            else:
                self.send_error(404)
                return
            self._json({"accepted": True})
        except (RuntimeError, ValueError, OSError, http.client.HTTPException) as error:
            if getattr(self, "provider_response_started", False):
                self.close_connection = True
                return  # Headers are committed; never append another HTTP response.
            if isinstance(error, HermesRelayError):
                self.send_error(409, str(error))
            elif self.path in {"/tavily/search", "/tavily/extract"}:
                self.send_error(502, "No complete Tavily response was received; request completion is unknown")
            else:
                self.send_error(409, "Hermes request was not admitted")
