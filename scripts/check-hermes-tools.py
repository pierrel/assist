"""Exercise native tools and Chromium in a network:none container, without inference.

Mount this script and the candidate worker into the pinned Hermes image. Native
search/extraction use a synthetic transport; browser pages use a local proxy.
No real provider account or model is used.
The actual worker config and native constructor run before the scripted checks.
"""
import http.server
import httpx
import asyncio
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
from unittest.mock import AsyncMock, patch
import hermes_yaml as yaml


root = Path(tempfile.mkdtemp(prefix="hermes-tools-"))
(root / "config.yaml").write_text('auxiliary:\n  vision:\n    timeout: 120\n    temperature: 0.25\nweb:\n  extract_backend: searxng\n  provider_tier:\n    tavily: free\nbrowser:\n  chromium_args: "--lang=en-US\\n--disable-notifications"\n')
saved_env = ("no_proxy=*\nNO_PROXY=*\n"
             "http_proxy=http://stale.fixture.test:1\nhttps_proxy=http://stale.fixture.test:1\n"
             "HTTP_PROXY=http://stale.fixture.test:1\nHTTPS_PROXY=http://stale.fixture.test:1\n"
             "ALL_PROXY=http://stale.fixture.test:1\nall_proxy=http://stale.fixture.test:1\n"
             "SEARXNG_URL=http://stale.fixture.test:8890\n"
             "TAVILY_API_KEY=stale-fixture-key\nTAVILY_BASE_URL=http://stale.fixture.test\n"
             "BROWSER_CDP_URL=http://stale.fixture.test:9222\nBU_CDP_URL=http://stale.fixture.test:9222\n")
(root / ".env").write_text(saved_env)
os.environ.update(HERMES_HOME=str(root), HERMES_SESSION_PLATFORM="api_server",
                  TERMINAL_ENV="local", TERMINAL_CWD="/workspace",
                  NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
requests = []


class Proxy(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        requests.append(self.path)
        if self.path == "/proxy.pac":
            body = b'function FindProxyForURL(url, host) { return "DIRECT"; }'
            content_type = "application/x-ns-proxy-autoconfig"
        elif self.path == "http://page.fixture.test/":
            body = b"<body><input id='name'><script>document.body.append(['native','browser','evidence'].join('-'))</script></body>"
            content_type = "text/html"
        else:
            self.send_error(403)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


proxy = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
threading.Thread(target=proxy.serve_forever, daemon=True).start()
os.environ.update(HTTP_PROXY=f"http://127.0.0.1:{proxy.server_port}",
                  HTTPS_PROXY=f"http://127.0.0.1:{proxy.server_port}",
                  SEARXNG_URL="http://search.fixture.test", TAVILY_API_KEY="host-fixture-key")
host_proxy_env = {name: os.environ.get(name) for name in (
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy")}
saved_config = yaml.safe_load((root / "config.yaml").read_text())
saved_config["browser"]["chromium_args"] += (
    f",--proxy-pac-url=http://127.0.0.1:{proxy.server_port}/proxy.pac,--proxy-auto-detect")
(root / "config.yaml").write_text(yaml.safe_dump(saved_config))

spec = importlib.util.spec_from_file_location("worker", "/opt/assist/hermes_worker.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
worker._register_boundaries = lambda *_args, **_kwargs: None
results = []
worker.control = lambda path, payload: results.append((path, payload))


def metadata_only(self):
    assert self.command == "GET", "Inference is forbidden in this check"
    body = json.dumps({"data": [{"id": "fixture", "context_length": 131072}]}).encode()
    self.send_response(200 if self.path.endswith("models") else 404)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)


worker._ProviderBridge._forward = metadata_only
from run_agent import AIAgent


def conversation(agent, *_args, **_kwargs):
    from tools.web_tools import web_search_tool, web_extract_tool
    from tools.browser_use_cli import browser_exec
    from tools.delegate_tool_toolsets import _resolve_child_toolsets
    import model_tools
    import hermes_yaml as yaml

    names = {t["function"]["name"] for t in model_tools.get_tool_definitions(
        enabled_toolsets=agent.enabled_toolsets, disabled_toolsets=agent.disabled_toolsets,
        quiet_mode=True, skip_tool_search_assembly=True)}
    required = {"web_search", "web_extract", "browser_exec", "todo_list", "session_search",
                "read_file", "terminal", "skill_view", "memory", "delegate_task", "vision_analyze"}
    assert required <= names, required - names
    assert not names & {"execute_code", "cronjob_manage", "clarify", "manage_connections"}
    child_enabled, child_disabled = _resolve_child_toolsets(agent, None, "leaf")
    children = {t["function"]["name"] for t in model_tools.get_tool_definitions(
        enabled_toolsets=child_enabled, disabled_toolsets=child_disabled,
        quiet_mode=True, skip_tool_search_assembly=True)}
    assert {"web_search", "web_extract", "browser_exec", "todo_list", "session_search"} <= children
    agent._session_db.create_session("saved-note", "api_server")
    agent._session_db.append_message("saved-note", "user", "native-history-evidence")
    from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
    context = InlineToolContext(effective_task_id=agent.session_id, tool_call_id="fixture", messages=[])
    history = INLINE_TOOL_EXECUTORS["session_search"](agent, {"query": "native-history-evidence"}, context)
    assert "native-history-evidence" in history, history
    config = yaml.safe_load((root / "config.yaml").read_text())
    from tools import vision_tools
    from agent.auxiliary_client import _effective_aux_timeout
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["auxiliary"]["vision"]["timeout"] == 120
    vision_tools._load_auxiliary_client()
    prepared = SimpleNamespace(path=root / "synthetic-image", size_bytes=1,
                               mime="image/png", crop_offset=None)
    vision_call = AsyncMock(return_value=SimpleNamespace(choices=[
        SimpleNamespace(message=SimpleNamespace(content="fixture image analysis"))]))
    # Exercise the native auxiliary branch without preparing pixels or calling a model.
    with patch.object(vision_tools, "_should_use_native_vision_fast_path", return_value=False), \
         patch.object(vision_tools, "_prepare_image", new=AsyncMock(return_value=prepared)), \
         patch.object(vision_tools, "_run_encode_on_cpu_executor", new=AsyncMock(return_value="data:image/png;base64,AA==")), \
         patch.object(vision_tools, "_load_auxiliary_client"), \
         patch.object(vision_tools, "async_call_llm", new=vision_call):
        analysis = asyncio.run(vision_tools._handle_vision_analyze(
            {"image_url": "fixture", "question": "fixture"}))
    assert json.loads(analysis)["success"], analysis
    vision_args = vision_call.await_args.kwargs
    print(json.dumps({"vision_aux_timeout": vision_args["timeout"]}), flush=True)
    assert vision_args["task"] == "vision" and vision_args["timeout"] == 600
    assert vision_args["temperature"] == 0.25
    assert _effective_aux_timeout("vision", vision_args["timeout"]) == 600
    assert config["web"]["keyless_fallback"] is False and config["web"]["keyless_rescue"] is False
    assert "--lang=en-US" in config["browser"]["chromium_args"]
    assert "--disable-notifications" in config["browser"]["chromium_args"]
    assert os.environ["SEARXNG_URL"] == "http://search.fixture.test"
    assert config["web"]["search_backend"] == "tavily"
    assert config["web"]["extract_backend"] == "tavily"
    assert config["web"]["provider_tier"]["tavily"] == "paid"
    calls = []

    def tavily_post(url, *, json, timeout, headers):
        assert headers.get("Authorization") == "Bearer host-relay"
        assert "X-Tavily-Access-Mode" not in headers
        if url.endswith("/tavily/extract"):
            calls.append("extract")
            return httpx.Response(200, json={"results": [{"url": json["urls"][0],
                "raw_content": "native-extract-evidence"}]})
        assert url.startswith("http://127.0.0.1:") and url.endswith("/tavily/search")
        calls.append(json["query"])
        if json["query"] == "fail":
            return httpx.Response(503, json={"detail": "fixture service unavailable"})
        return httpx.Response(200, json={"results": [
            {"title": "Synthetic source", "url": "http://page.fixture.test/",
             "content": "native-search-evidence"}]})

    # Exercise the pinned provider/parser with a synthetic transport, never a paid call.
    with patch("httpx.post", side_effect=tavily_post) as transport:
        search = web_search_tool("fixture")
        assert "native-search-evidence" in search, search
        failure = web_search_tool("fail")
        # DNS safety is separately tested; keep this synthetic provider fixture offline.
        with patch("tools.web_tools.async_is_safe_url", new=AsyncMock(return_value=True)):
            extracted = asyncio.run(web_extract_tool(
                ["https://docs.python.org/3/library/unittest.html"], char_limit=1000))
        assert "native-extract-evidence" in extracted, extracted
        with patch.dict(os.environ, {"TAVILY_API_KEY": ""}):
            missing = json.loads(web_search_tool("missing-key"))
        assert missing.get("success") is False, missing
        assert transport.call_count == 3
    assert "error" in failure.lower(), failure
    assert calls == ["fixture", "fail", "extract"], calls
    assert {name: os.environ.get(name) for name in host_proxy_env} == host_proxy_env
    assert requests == [], requests
    # Run model-written code through the actual native browser-harness and JS engine.
    result = browser_exec("new_tab('http://page.fixture.test/')\nwait_for_load()\nfill_input('#name', 'Sam')\nprint(js('({text:document.body.innerText,value:document.querySelector(\"#name\").value,width:innerWidth,height:innerHeight})'))", timeout_s=30)
    assert "native-browser-evidence" in str(result), result
    assert "Sam" in str(result), result
    assert "1365" in str(result), result
    assert (root / ".env").read_text() == saved_env
    denied = browser_exec("new_tab('http://denied.fixture.test/')\nwait_for_load()\nprint(js('document.body.textContent'))", timeout_s=30)
    assert "403" in str(denied) or "Forbidden" in str(denied), denied
    assert "http://denied.fixture.test/" in requests
    assert "/proxy.pac" not in requests
    print(json.dumps({"native_tools": sorted(names), "child_tools": sorted(children),
                      "search_failure": failure, "browser": "JS rendered through proxy",
                      "history": "native-history-evidence recalled", "browser_result": result,
                      "denied": "proxy rejected", "proxy_requests": requests}))
    return {"final_response": "native checks passed"}


request = root / "request.json"
request.write_text(json.dumps({"model": "fixture", "session_id": "native-tool-check", "prompt": "fixture",
    "toolsets": ["file", "terminal", "skills", "memory", "delegation", "web", "browser", "todo",
                 "session_search", "vision"]}))
try:
    with patch.object(AIAgent, "run_conversation", conversation):
        worker.main(str(request))
    assert results[-1] == ("/result", {"failed": False, "reply": "native checks passed"})
finally:
    proxy.shutdown()
    proxy.server_close()
