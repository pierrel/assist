"""Native Tavily/vision → worker bridge → private host relay, without paid APIs or inference.

The host holds a synthetic canary outside every container mount. A network:none
container runs the unmodified pinned providers. Only the host's fixed upstream
connection is replaced with a local HTTP fixture. Run with the project Python.
"""
import argparse
import asyncio
import base64
import http.server
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import zlib
from unittest.mock import AsyncMock, patch


def native():
    import httpx
    import io
    from PIL import Image

    home = Path(tempfile.mkdtemp(prefix="native-host-tools-"))
    pixels = io.BytesIO()
    Image.new("RGB", (20, 20), (0, 197, 83)).save(pixels, format="PNG")

    class ImageProxy(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path != "http://image.fixture.test/sample.png":
                self.send_error(403)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(pixels.getvalue())))
            self.end_headers()
            self.wfile.write(pixels.getvalue())

    proxy = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ImageProxy)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    os.environ.update(HERMES_HOME=str(home), TERMINAL_ENV="local", TERMINAL_CWD="/workspace",
                      TAVILY_API_KEY="host-relay", HTTP_PROXY=f"http://127.0.0.1:{proxy.server_port}",
                      HTTPS_PROXY=f"http://127.0.0.1:{proxy.server_port}",
                      NO_PROXY="127.0.0.1,localhost")
    # Saved routing must not regain the provider credential or direct endpoint.
    (home / ".env").write_text("TAVILY_API_KEY=stale-dummy\nTAVILY_BASE_URL=http://invalid.fixture\n")
    spec = importlib.util.spec_from_file_location("worker", "/opt/assist/hermes_worker.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    from run_agent import AIAgent

    def conversation(agent, *_args, **_kwargs):
        import model_tools
        from tools.web_tools import web_search_tool, web_extract_tool
        from tools.vision_tools import _handle_vision_analyze

        names = {entry["function"]["name"] for entry in model_tools.get_tool_definitions(
            enabled_toolsets=agent.enabled_toolsets, disabled_toolsets=agent.disabled_toolsets,
            quiet_mode=True, skip_tool_search_assembly=True)}
        assert {"web_search", "web_extract", "vision_analyze"} <= names, names
        assert os.environ["TAVILY_API_KEY"] == "host-relay"
        assert "TAVILY_API_KEY_FILE" not in os.environ
        assert "native-search-evidence" in web_search_tool("synthetic fixture")
        with patch("tools.web_tools.async_is_safe_url", new=AsyncMock(return_value=True)):
            extracted = asyncio.run(web_extract_tool(["https://docs.python.org/3/"], char_limit=1000))
        assert "native-extract-evidence" in extracted, extracted
        with patch("tools.web_tools.async_is_safe_url", new=AsyncMock(return_value=True)):
            blocked = asyncio.run(web_extract_tool(["https://unapproved.example.org/"], char_limit=1000))
        assert "not approved" in blocked, blocked
        image = home / "sample.png"
        Image.new("RGB", (20, 20), (0, 197, 83)).save(image)
        result = asyncio.run(_handle_vision_analyze({"image_url": str(image),
                                                    "question": "What color is the square?"}))
        assert "green square" in str(result), result
        result = asyncio.run(_handle_vision_analyze({"image_url": "http://image.fixture.test/sample.png",
                                                    "question": "What color is the square?"}))
        assert "green square" in str(result), result
        blocked_image = asyncio.run(_handle_vision_analyze({
            "image_url": "http://denied.fixture.test/sample.png", "question": "Describe this image."}))
        assert json.loads(blocked_image)["success"] is False and "403" in blocked_image, blocked_image
        # Check only synthetic, container-owned files. Never scan a real profile.
        for file in home.rglob("*"):
            if file.is_file():
                assert b"HOST-ONLY-CANARY-" not in file.read_bytes(), str(file)
        assert "HOST-ONLY-CANARY-" not in json.dumps(dict(os.environ))
        assert "HOST-ONLY-CANARY-" not in Path("/proc/self/cmdline").read_text()
        print(json.dumps({"native_search": "passed", "native_extract": "passed",
                          "unapproved_extract": "denied", "vision_file_and_url_pixels": "routed",
                          "denied_image_url": "403",
                          "canary_in_container": False}), flush=True)
        return {"final_response": "host tools passed"}

    request = home / "request.json"
    request.write_text(json.dumps({"model": "fixture", "session_id": "host-tool-proof",
                                  "prompt": "fixture", "toolsets": ["web", "vision"]}))
    try:
        with patch.object(AIAgent, "run_conversation", conversation):
            worker.main(str(request))
    finally:
        proxy.shutdown()
        proxy.server_close()


def host(image):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from assist import hermes_provider_relay as module
    calls = []
    canary = "HOST-ONLY-CANARY-" + os.urandom(16).hex()

    class Upstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            value = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(self.path)
            if self.path in {"/search", "/extract"}:
                assert self.headers["Authorization"] == "Bearer " + canary
                body = ({"results": [{"title": "Fixture", "url": "https://docs.python.org/3/",
                                      "content": "native-search-evidence"}]} if self.path == "/search"
                        else {"results": [{"url": value["urls"][0], "raw_content": "native-extract-evidence"}]})
            else:
                assert self.path == "/v1/chat/completions"
                images = [part["image_url"]["url"] for message in value["messages"]
                          if isinstance(message.get("content"), list) for part in message["content"]
                          if part.get("type") == "image_url"]
                assert images, "actual native vision must deliver image bytes"
                pixels = base64.b64decode(images[0].split(",", 1)[1])
                assert pixels.startswith(b"\x89PNG\r\n\x1a\n")
                offset, compressed = 8, b""
                while offset < len(pixels):
                    size = int.from_bytes(pixels[offset:offset + 4])
                    if pixels[offset + 4:offset + 8] == b"IDAT":
                        compressed += pixels[offset + 8:offset + 8 + size]
                    offset += size + 12
                raster = zlib.decompress(compressed)
                assert len(raster) == 20 * (20 * 3 + 1)
                assert raster[1:4] == bytes((0, 197, 83))
                body = {"id": "fixture", "object": "chat.completion", "model": "fixture",
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": "A green square."}}]}
            raw = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    connection = module.http.client.HTTPConnection

    def fake_tavily(hostname, port=None, timeout=None):
        assert hostname == "api.tavily.com" and port is None
        return connection("127.0.0.1", upstream.server_port, timeout=timeout)

    with tempfile.TemporaryDirectory(prefix="host-tools-proof-") as temporary:
        root = Path(temporary)
        control = root / "control"
        control.mkdir(mode=0o700)
        key = root / "host-key"
        key.write_text(canary)
        key.chmod(0o600)
        relay = module.HermesProviderRelay(
            control, f"http://127.0.0.1:{upstream.server_port}/v1", "fixture-model-key",
            "fixture", 131072, lambda: True,
            extraction_allowed=lambda hostname, port: hostname == "docs.python.org" and port == 443)
        relay.start()
        name = "assist-host-tools-proof-" + os.urandom(6).hex()
        try:
            with patch.dict(os.environ, {"TAVILY_API_KEY_FILE": str(key)}), \
                    patch.object(module.http.client, "HTTPSConnection", fake_tavily), \
                    patch.object(module, "resolve_targets", return_value=("93.184.216.34",)):
                command = ["docker", "run", "--rm", "--name", name, "--network", "none", "--user",
                           f"{os.getuid()}:{os.getgid()}", "-v", f"{control}:/run/assist-hermes",
                           "-v", f"{Path(__file__).resolve()}:/proof.py:ro",
                           "-v", f"{Path(__file__).resolve().parents[1] / 'assist/hermes_runtime/worker.py'}:/opt/assist/hermes_worker.py:ro",
                           "--entrypoint", "/opt/hermes/.venv/bin/python", image, "/proof.py", "--native"]
                subprocess.run(command, check=True, timeout=100)
            assert calls.count("/search") == 1 and calls.count("/extract") == 1, calls
            assert calls.count("/v1/chat/completions") == 2, calls
            print(json.dumps({"host_injected_canary": True, "native_operations": calls}), flush=True)
        finally:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10)
            relay.close()
            upstream.shutdown()
            upstream.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--image", default=os.getenv("ASSIST_HERMES_TEST_IMAGE", "assist-hermes-runtime"))
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_args: sys.exit(124))
    native() if args.native else host(args.image)
