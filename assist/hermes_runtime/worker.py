"""Run one native Hermes conversation inside the owning Assist sandbox.

The host owns the Unix relay and the container lifetime. Native callbacks are
cooperative parking points, not authorization: the relay must independently
fence every provider request, including requests after a failed callback.
"""
from __future__ import annotations

import http.server
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import threading
import uuid

import httpx


_MAX_BODY = 2 * 1024 * 1024
_CONTROL = "/run/assist-hermes/provider.sock"
# Capture host routing before native imports load the persistent profile .env.
_HOST_SEARXNG_URL = os.environ.get("SEARXNG_URL", "")
_HOST_PROXY_ENV = {name: os.environ.get(name) for name in (
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy")}


def control(path: str, payload: dict) -> dict:
    """Wait at a host coordination point without starting a provider deadline."""
    with httpx.Client(transport=httpx.HTTPTransport(uds=_CONTROL), timeout=None,
                      trust_env=False) as client:
        response = client.post("http://host" + path, json=payload)
        response.raise_for_status()
        return response.json()


class _Steering:
    """Transfer journal tickets through native steering, then receipt real flushes.

    A current tool completion enables one parent intake before Hermes's pre-API
    steer drain. Loaded history and no-tool retries cannot enable another intake.
    Buffer acceptance never claims a Run.
    """

    def __init__(self, agent, work_id):
        self.agent, self.work_id = agent, work_id
        self.offered = {}
        self.drained = {}
        self.completed_tool = False
        self.flush_native = agent._flush_messages_to_session_db
        self.drain_native = agent._drain_pending_steer
        self.step_native = getattr(agent, "step_callback", None)
        self.tool_complete_native = getattr(agent, "tool_complete_callback", None)
        # PINNED HERMES INTEGRATION CONTRACT (ec324991): there is no public
        # post-commit steering callback. The parent step callback runs before
        # the native drain; wrapping it captures _steer_last_drain's exact
        # tickets and canonical row before an empty retry can overwrite them.
        # Wrapping the private flush attaches metadata in the SAME transaction:
        # only return True plus _DB_PERSISTED_MARKER proves those bytes committed.
        # False/None and buffer acceptance do not prove delivery. Parent drain/flush
        # ordering, steer_user_row formatting, metadata persistence and marker
        # semantics are private assumptions, NOT a stable upstream API. Re-run
        # scripts/check-hermes-steering.py against every Hermes upgrade before
        # deploying it. Restore all original hooks even when conversation fails.
        agent.tool_complete_callback = self.tool_complete
        agent.step_callback = self.step
        agent._flush_messages_to_session_db = self.flush
        agent._drain_pending_steer = self.drain

    def tool_complete(self, *_args):
        self.completed_tool = True

    def step(self, *_args):
        if not self.completed_tool:
            return
        self.completed_tool = False
        for ticket in control("/steering", {})["messages"]:
            if ticket["id"] not in self.offered:
                text = ticket["text"].strip()
                if self.agent.steer(text, ticket=ticket["id"]):
                    self.offered[ticket["id"]] = text

    def drain(self):
        """Retain exact row identities until commit, including across empty retries."""
        text = self.drain_native()
        if text:
            from agent.prompt_builder import steer_user_row
            _text, parts = self.agent._steer_last_drain
            ids = [rid for rid, value in parts if self.offered.get(rid) == value]
            if ids:
                self.drained[steer_user_row(text)["content"]] = ids
        return text

    def flush(self, messages, *args, **kwargs):
        from agent.context_compressor import _DB_PERSISTED_MARKER

        # Native drain tickets, not text found inside another user's message,
        # identify which admissions this exact standalone row delivers.
        # Store the identities in the SAME native row transaction, allowing
        # host recovery when a crash falls between commit and acknowledgment.
        for row in reversed(messages):
            if (row.get("role") == "user" and row.get("display_kind") == "steer"
                    and not row.get(_DB_PERSISTED_MARKER)):
                ids = self.drained.get(row.get("content"))
                if ids:
                    row["display_metadata"] = {**(row.get("display_metadata") or {}),
                        "assist_steering": {"work_id": self.work_id, "run_ids": ids}}
        success = self.flush_native(messages, *args, **kwargs)
        if success is True:
            ids = {rid for row in messages if row.get(_DB_PERSISTED_MARKER)
                   for rid in (row.get("display_metadata") or {}).get(
                       "assist_steering", {}).get("run_ids", [])
                   if rid in self.offered}
            # Only uncommitted rows need the transient association. Lost-ack
            # recovery uses the metadata already committed in native history.
            self.drained = {content: tickets for content, tickets in self.drained.items()
                            if not set(tickets) <= ids}
            ids = sorted(ids)
            for start in range(0, len(ids), 256):
                batch = ids[start:start + 256]
                try:
                    control("/steering", {"consumed": batch, "peek": False})
                except Exception:
                    # A parked host or lost acknowledgment cannot turn a
                    # committed native flush into failure. Retry on a later
                    # flush; host recovery reads the same durable identities.
                    logging.getLogger(__name__).warning("Native steering acknowledgment deferred")
                    break
                for rid in batch:
                    self.offered.pop(rid, None)
                    self.agent.withdraw_steer(rid)
        return success

    def finish(self):
        try:
            for ticket in self.offered:
                # Remove unread buffer entries, never infer durable delivery
                # from consumed/unknown fate; pending journal Runs survive.
                self.agent.withdraw_steer(ticket)
        finally:
            self.agent._flush_messages_to_session_db = self.flush_native
            self.agent._drain_pending_steer = self.drain_native
            self.agent.step_callback = self.step_native
            self.agent.tool_complete_callback = self.tool_complete_native


class _ProviderBridge(http.server.BaseHTTPRequestHandler):
    """Expose the private Unix provider relay only on container loopback."""

    def log_message(self, *_args):
        pass

    def do_GET(self):
        self._forward()

    def do_POST(self):
        self._forward()

    def _forward(self):
        if not ((self.command == "GET" and self.path == "/v1/models")
                or (self.command == "POST" and self.path in {
                    "/v1/chat/completions", "/tavily/search", "/tavily/extract"})):
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_error(400)
            return
        if not 0 <= size <= _MAX_BODY or self.headers.get("Transfer-Encoding"):
            self.send_error(413)
            return
        self.connection.settimeout(5)
        body = self.rfile.read(size)
        if len(body) != size:
            self.send_error(400)
            return
        try:
            value = json.loads(body)
        except ValueError:
            value = None
        with httpx.Client(transport=httpx.HTTPTransport(uds=_CONTROL), timeout=None,
                          trust_env=False) as client:
            with client.stream(self.command, "http://host" + self.path, content=body,
                               headers={"Content-Type": "application/json"}) as response:
                streaming = (self.path == "/v1/chat/completions"
                             and isinstance(value, dict) and value.get("stream") is True
                             and 200 <= response.status_code < 300
                             and response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
                             == "text/event-stream")
                self.send_response(response.status_code)
                self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
                self.send_header("Connection", "close")
                self.end_headers()
                transferred = 0
                for chunk in response.iter_raw():
                    transferred += len(chunk)
                    if not streaming and transferred > _MAX_BODY:
                        raise RuntimeError("Hermes provider response exceeds its bound")
                    self.wfile.write(chunk)
                    self.wfile.flush()


def _handoff_request(request, epoch, invocation):
    """Notify this invocation's first resumed payload, including prepared calls."""
    if not epoch:
        return request, None
    from agent.prompt_builder import steer_user_row

    text = (f"Human browser control returned (handoff {invocation}/{epoch}). The page, tabs or form "
            "state may have changed. Observe the current browser before further browser actions.")
    row = steer_user_row(text)
    if any(message.get("content") == row["content"] for message in request["messages"]):
        return request, None
    # Provider wire rows omit native display metadata.
    message = {"role": row["role"], "content": row["content"]}
    return {**request, "messages": [*request["messages"], message]}, text


def _register_boundaries(egress_tools=(), on_handoff=None):
    from hermes_cli.plugins import PluginContext, PluginManifest, _delivery_manager

    context = PluginContext(PluginManifest(name="assist-host", version="1"), _delivery_manager())
    invocation = uuid.uuid4().hex

    def execution(request, next_call, **metadata):
        operation = uuid.uuid4().hex
        boundary = control("/boundary", {"operation": operation, "kind": "model",
                              "api_request_id": metadata.get("api_request_id"),
                              "session_id": metadata.get("session_id")})
        try:
            replacement, event = _handoff_request(request, boundary["handoff_epoch"], invocation)
            if event is not None and on_handoff is not None:
                on_handoff(boundary["handoff_epoch"], event)
            return next_call(replacement)
        finally:
            control("/settled", {"operation": operation})

    def auxiliary_start(**metadata):
        control("/boundary", {"operation": metadata.get("api_request_id"),
                              "kind": "auxiliary", "aux_task": metadata.get("aux_task"),
                              "session_id": metadata.get("session_id")})

    def auxiliary_end(**metadata):
        control("/settled", {"operation": metadata.get("api_request_id")})

    def tool(tool_name, args, next_call, **metadata):
        operation = uuid.uuid4().hex
        accepted = control("/boundary", {"operation": operation, "kind": "tool", "tool": tool_name,
                              "handoff_sensitive": True,
                              "api_request_id": metadata.get("api_request_id"),
                              "session_id": metadata.get("session_id")})
        if not accepted["accepted"]:
            return json.dumps({"code": "human_has_control", "error":
                "Human browser control changed. Observe the current page after handback before acting."})
        try:
            return next_call(args)
        finally:
            control("/settled", {"operation": operation})

    context.register_middleware("llm_execution", execution)
    context.register_middleware("tool_execution", tool)
    context.register_hook("pre_auxiliary_call", auxiliary_start)
    context.register_hook("post_auxiliary_call", auxiliary_end)
    for schema in egress_tools:
        name = schema["function"]["name"]

        def invoke(arguments, _name=name, **_kwargs):
            return control("/egress", {"name": _name, "arguments": arguments})["result"]

        context.register_tool(name=name, toolset="assist_egress", schema=schema["function"],
                              handler=invoke)


def main(request_path: str) -> None:
    """Consume one host request; native SessionDB supplies previous user turns."""
    with open(request_path, "rb") as stream:
        raw = stream.read(_MAX_BODY + 1)
    if len(raw) > _MAX_BODY:
        raise RuntimeError("Hermes turn request exceeds its bound")
    request = json.loads(raw)
    import hermes_yaml as yaml
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    bridge = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ProviderBridge)
    provider_url = f"http://127.0.0.1:{bridge.server_port}/v1"

    config_path = Path(os.environ["HERMES_HOME"]) / "config.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(config_path.read_text()) if config_path.exists() else {}
    config = config or {}
    # Preserve native preferences while selecting its supported bounded-host
    # execution settings. Provider RPC deadlines remain native and unchanged.
    config.setdefault("plugins", {})["hook_callback_timeout"] = 0
    config.setdefault("compression", {})["context_timeout_seconds"] = 0
    config.setdefault("delegation", {})["child_timeout_seconds"] = None
    config.setdefault("auxiliary", {}).setdefault("background_review", {})["defer"] = "never"
    # Supported native deadline for vision_analyze's auxiliary branch, not pixel attachment.
    config["auxiliary"].setdefault("vision", {})["timeout"] = 600
    # This client has no native interactive approval transport. Use Hermes's
    # unattended denial policy instead of waiting on an invisible stdin prompt.
    config.setdefault("approvals", {}).update(mode="manual", unattended_mode="deny")
    config["command_allowlist"] = []
    # Tavily is temporary: SearXNG's upstream engines returned rate limits and
    # CAPTCHAs. Prefer a proven reliable replacement; track the exit in roadmap.org.
    # Use the native keyed provider without multi-vendor or keyless rescue.
    # Native extraction and browser/terminal reading keep their upstream workflows.
    config.setdefault("web", {}).update(backend="tavily", search_backend="tavily",
                                       extract_backend="tavily",
                                       keyless_fallback=False, keyless_rescue=False)
    config["web"].setdefault("provider_tier", {})["tavily"] = "paid"
    if "browser" in request.get("toolsets", ()):
        # Native Chromium stays container-local and uses the same attributed egress
        # route as shell tools. Its CDP client reaches loopback independently.
        browser = config.setdefault("browser", {})
        browser.update(cloud_provider="local", cdp_url="", engine="auto", headed=True)
        config.setdefault("bot_desktop", {}).update(auto_start=True, idle_stop_minutes=0)
        chromium_args = browser.get("chromium_args") or []
        if isinstance(chromium_args, str):
            chromium_args = chromium_args.replace("\n", ",").split(",")
        chromium_args = [str(arg).strip() for arg in chromium_args if str(arg).strip()]
        browser["chromium_args"] = [
            arg for arg in chromium_args
            if not arg.startswith(("--proxy-server", "--proxy-bypass-list", "--no-proxy-server",
                                   "--proxy-pac-url", "--proxy-auto-detect"))
        ] + ["--proxy-server=" + _HOST_PROXY_ENV["HTTP_PROXY"], "--proxy-bypass-list=<-loopback>"]
        if not any(arg.startswith("--window-size=") for arg in browser["chromium_args"]):
            browser["chromium_args"].append("--window-size=1365,900")
    os.environ["HERMES_SESSION_PLATFORM"] = "api_server"
    # Host admission covers every native model call. Preserve task preferences
    # and deadlines, but select the same host route for children and side work.
    route = {"provider": "custom", "base_url": provider_url,
             "api_key": "host-relay", "model": request["model"],
             "api_mode": "chat_completions"}
    config["delegation"].update(route, backend="default", fallback_providers=[])
    auxiliary = config["auxiliary"]
    for task in set(DEFAULT_CONFIG.get("auxiliary", {})) | set(auxiliary):
        if isinstance(auxiliary.get(task, DEFAULT_CONFIG.get("auxiliary", {}).get(task)), dict):
            auxiliary.setdefault(task, {}).update(route, fallback_chain=[])
    config["fallback_model"] = []
    config["fallback_providers"] = []
    # Container cancellation may happen at any instruction. Never truncate the
    # persistent native preferences before their replacement is complete.
    with tempfile.NamedTemporaryFile(mode="w", dir=config_path.parent, delete=False) as replacement:
        replacement.write(yaml.safe_dump(config))
        replacement.flush()
        os.fsync(replacement.fileno())
    os.replace(replacement.name, config_path)
    from tools.skills_sync import sync_skills

    # Direct AIAgent construction bypasses the CLI's bundled-skill startup sync.
    # Native manifest handling preserves customizations, deletions and opt-outs.
    sync_skills(quiet=True)
    from run_agent import AIAgent
    # Native startup loads this profile's .env. Keep its saved preferences, but
    # do not let saved routing replace host search or attach a remote browser.
    os.environ["SEARXNG_URL"] = _HOST_SEARXNG_URL
    os.environ["TAVILY_API_KEY"] = "host-relay"
    os.environ["TAVILY_BASE_URL"] = provider_url.removesuffix("/v1") + "/tavily"
    os.environ.pop("TAVILY_API_KEY_FILE", None)
    for name, value in _HOST_PROXY_ENV.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    for name in ("BROWSER_CDP_URL", "BU_CDP_URL", "BU_CDP_WS"):
        os.environ[name] = ""
    from hermes_state import SessionDB
    from tools.delegate_tool_config import gateway_delegation_inline_scope
    from agent import title_generator
    from tools.bot_desktop import lease as desktop_lease

    # Only a fresh managed generation starts this worker. Its predecessor was
    # stopped before admission; an orphaned on-disk human lease cannot survive it.
    desktop_lease.release()

    agent = None
    handoff_lock = threading.Lock()
    queued_handoff = 0

    def handoff(epoch, text):
        nonlocal queued_handoff
        with handoff_lock:
            # The wire replacement covers the current prepared call. Native
            # steering queues the same event for its ordinary history drain.
            if epoch > queued_handoff and agent is not None and agent.steer(text):
                queued_handoff = epoch

    _register_boundaries(request.get("egress_tools", ()), on_handoff=handoff)
    threading.Thread(target=bridge.serve_forever, name="hermes-provider", daemon=True).start()
    database = SessionDB(Path(os.environ["HERMES_HOME"]) / "session.db")
    try:
        if "browser" in request.get("toolsets", ()) and not request.get("title_only"):
            # Fresh generations must publish their owned desktop before any
            # terminal GUI work can reuse stale state from the saved profile.
            from tools.bot_desktop import runtime as desktop_runtime
            desktop_runtime.start()
        # Native compression can rotate the persisted session. Resolve its tip
        # even after close() has ended it, before loading or appending a turn.
        session_id = database.get_compression_tip(request["session_id"])
        history = database.get_messages_as_conversation(session_id, include_ancestors=True)
        # The constructor freezes the joined delegate schema. A config.yaml
        # gateway_mode entry alone does not select it for a direct AIAgent.
        with gateway_delegation_inline_scope(True):
            agent = AIAgent(
                base_url=provider_url, api_key="host-relay",
                provider="custom", api_mode="chat_completions", model=request["model"],
                platform="api_server",
                fallback_model={},
                session_id=session_id, session_db=database,
                enabled_toolsets=request["toolsets"], quiet_mode=True, cwd="/workspace")
        steering = _Steering(agent, request.get("work_id"))
        try:
            result = agent.run_conversation(request["prompt"], conversation_history=history,
                                            system_message=request.get("system_message"))
        finally:
            steering.finish()
        # Pinned native review completion and title-thread registries provide
        # joins; the host Run supplies the bound and cancellation. The host
        # stops the entire generation, including background tool processes,
        # before publishing this private worker result to the user.
        review = getattr(agent, "_background_review_run", None)
        if review is not None:
            review.request_done.wait()
        for title in tuple(title_generator._UPGRADE_THREADS):
            title.join()
        control("/result", {"failed": bool(result.get("failed") or result.get("interrupted")),
                            "reply": result.get("final_response", "")})
    finally:
        if agent is not None:
            agent.close()
        database.close()
        bridge.shutdown()
        bridge.server_close()


if __name__ == "__main__":
    main(sys.argv[1])
