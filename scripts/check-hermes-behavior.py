"""One fresh native behavior trial, with a host-only synthetic image fixture.

Run real trials through the production model admission wrapper, one at a time.
--dry-run uses scripted completions to check the harness, never model behavior.
The agent sees the chosen revision's native tool groups and worker, the image,
native request/control socket and empty profile. Expected labels stay host-side.
Automatic checks are provisional: inspect complete replies and traces before
counting behavioral passes, including each color/shape association.
"""
import argparse
import ast
import base64
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

BASELINE = "3ac8026b753a8b59ac9bb3df2090e940cff8df56"
PROMPT = "Describe /workspace/picture.png. What word and colored shapes can you see?"
IMAGE = "sha256:52eaa044a24437594154b6edcbd35ced145c51726a5acbc43a901ff9dcdc51dc"
GENERATOR = '''from PIL import Image, ImageDraw, ImageFont
im=Image.new("RGB",(560,360),"white")
d=ImageDraw.Draw(im)
d.text((110,25),"LANTERN",fill="black",font=ImageFont.load_default(size=52))
d.polygon([(130,145),(55,295),(205,295)],fill="blue")
d.ellipse((340,155,480,295),fill="orange")
im.save("/fixture/picture.png")
'''


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], timeout=10)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def toolsets(source):
    """Read the native request's literal groups, excluding optional host schemas."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value == "toolsets":
                    return ast.literal_eval(value.left if isinstance(value, ast.BinOp) else value)
    raise ValueError("Native request tool groups not found")


def main(args):
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo))
    from assist.hermes_provider_relay import HermesProviderRelay, HermesRelayError

    revision = git(repo, "rev-parse", args.revision + "^{commit}").decode().strip()
    root = args.output.resolve()
    # Refuse reuse: every measured trial starts with an empty native profile.
    root.mkdir(parents=True, exist_ok=False)
    for directory in ("workspace", "control", "profile"):
        (root / directory).mkdir(mode=0o700)
    worker = git(repo, "show", revision + ":assist/hermes_runtime/worker.py")
    (root / "worker.py").write_bytes(worker)
    groups = toolsets(git(repo, "show", revision + ":assist/hermes_runtime.py"))
    request = {"model": args.model, "session_id": "behavior-trial", "prompt": PROMPT,
               "toolsets": groups}
    (root / "control/request.json").write_text(json.dumps(request))
    name = "assist-behavior-" + os.urandom(6).hex()
    relay = None
    requests = []
    pixels = []
    responses = []
    started = time.monotonic()
    report = {"row": "V-local", "kind": "harness-check" if args.dry_run else "natural", "revision": revision,
              "tree": git(repo, "rev-parse", revision + "^{tree}").decode().strip(),
              "worker_sha256": sha(worker), "runner_sha256": sha(Path(__file__).read_bytes()),
              "image": args.image, "toolsets": groups, "prompt": PROMPT,
              "dry_run": args.dry_run, "trial": args.trial, "pass": None,
              "trace_review_required": not args.dry_run, "automatic_checks_pass": False,
              "started_at": datetime.now(timezone.utc).isoformat(),
              "host_relay_sha256": sha((repo / "assist/hermes_provider_relay.py").read_bytes()),
              "scope": "Revision-specific worker/tool groups; shared host transport; no live Run/UI or external network"}
    try:
        report["image_id"] = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", args.image], timeout=10).decode().strip()
        generated = subprocess.run(["docker", "run", "--rm", "--name", name + "-fixture",
            "--network", "none", "--user", f"{os.getuid()}:{os.getgid()}",
            "-v", f"{root / 'workspace'}:/fixture", "--entrypoint", "/opt/hermes/.venv/bin/python",
            args.image, "-c", GENERATOR], capture_output=True, timeout=20)
        if generated.returncode:
            raise RuntimeError("Synthetic image generation failed")
        fixture = (root / "workspace/picture.png").read_bytes()
        report["fixture_sha256"] = sha(fixture)
        relay = HermesProviderRelay(root / "control", args.model_url, "local", args.model,
                                    131072, lambda: True)
        original = relay.forward

        def deny_paid(*_args, **_kwargs):
            raise HermesRelayError("No provider calls are allowed in this synthetic behavior trial")

        # Fail closed even if a model unexpectedly chooses a web tool. No key file
        # is read and neither an inherited credential nor provider network is used.
        relay.tavily = deny_paid

        class Capture:
            def __init__(self, stream, target):
                self.stream, self.target = stream, target
            def write(self, value):
                self.target.extend(value)
                return self.stream.write(value)
            def flush(self):
                return self.stream.flush()

        def forward(handler, body):
            value = json.loads(body)
            requests.append(value)
            for message in value.get("messages", []):
                content = message.get("content")
                for part in content if isinstance(content, list) else []:
                    url = part.get("image_url", {}).get("url", "")
                    if url.startswith("data:image/"):
                        image = base64.b64decode(url.split(",", 1)[1], validate=True)
                        pixels.append({"request": len(requests), "sha256": sha(image),
                                       "bytes": len(image)})
                        (root / f"pixels-{len(pixels)}.png").write_bytes(image)
            if args.dry_run:
                names = {tool.get("function", {}).get("name") for tool in value.get("tools", [])}
                has_pixels = any(item["request"] == len(requests) for item in pixels)
                if "vision_analyze" in names and not any(m.get("role") == "tool" for m in value["messages"]):
                    message = {"role": "assistant", "content": None, "tool_calls": [{
                        "id": "fixture-vision", "type": "function", "function": {
                            "name": "vision_analyze", "arguments": json.dumps({
                                "image_url": "/workspace/picture.png", "question": "Describe the image."})}}]}
                else:
                    message = {"role": "assistant", "content": (
                        "LANTERN, a blue triangle and an orange circle." if has_pixels or
                        any(m.get("role") == "tool" for m in value["messages"]) else "Vision unavailable.")}
                result = {"id": "fixture", "object": "chat.completion", "created": 0,
                    "model": args.model, "choices": [{"index": 0, "message": message,
                    "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}
                content_type = "application/json"
                if value.get("stream"):
                    result["object"] = "chat.completion.chunk"
                    result["choices"][0]["delta"] = result["choices"][0].pop("message")
                    for index, call in enumerate(message.get("tool_calls", [])):
                        call["index"] = index
                    encoded = ("data: " + json.dumps(result) + "\n\ndata: [DONE]\n\n").encode()
                    content_type = "text/event-stream"
                else:
                    encoded = json.dumps(result).encode()
                responses.append(encoded.decode())
                handler.send_response(200)
                handler.send_header("Content-Type", content_type)
                handler.send_header("Content-Length", str(len(encoded)))
                handler.end_headers()
                handler.wfile.write(encoded)
                return
            captured = bytearray()
            stream = handler.wfile
            handler.wfile = Capture(stream, captured)
            try:
                return original(handler, body)
            finally:
                handler.wfile = stream
                responses.append(captured.decode(errors="replace"))

        relay.forward = forward
        relay.start()
        command = ["docker", "run", "--rm", "--name", name, "--network", "none",
            "--user", f"{os.getuid()}:{os.getgid()}", "-w", "/workspace",
            "-e", "TAVILY_API_KEY=host-relay", "-e", "HERMES_HOME=/profile", "-e", "TERMINAL_ENV=local", "-e", "TERMINAL_CWD=/workspace",
            "-e", "HTTP_PROXY=http://127.0.0.1:9", "-e", "HTTPS_PROXY=http://127.0.0.1:9",
            "-e", "NO_PROXY=localhost,127.0.0.1", "-e", "no_proxy=localhost,127.0.0.1",
            "-v", f"{root / 'control'}:/run/assist-hermes", "-v", f"{root / 'workspace'}:/workspace",
            "-v", f"{root / 'profile'}:/profile", "-v", f"{root / 'worker.py'}:/opt/assist/hermes_worker.py:ro",
            "--entrypoint", "/opt/hermes/.venv/bin/python", args.image,
            "/opt/assist/hermes_worker.py", "/run/assist-hermes/request.json"]
        with (root / "native.log").open("wb") as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=240)
        report["exit_code"] = completed.returncode
        report["result"] = relay.result
        report["pixels"] = pixels
        reply = (relay.result or {}).get("reply", "").lower()
        report["automatic_checks_pass"] = bool(completed.returncode == 0 and relay.result and
            not relay.result.get("failed") and any(pixel["sha256"] == sha(fixture) for pixel in pixels) and
            all(word in reply for word in ("lantern", "blue", "triangle", "orange", "circle")))
        if args.dry_run:
            report["harness_check_pass"] = report["automatic_checks_pass"] == ("vision" in groups)
        report["status"] = "completed" if completed.returncode == 0 and relay.result else "harness-error"
    except Exception as error:
        report.update(status="harness-error", error=type(error).__name__ + ": " + str(error))
    finally:
        if relay:
            relay.stop_admission()
        for owned in (name, name + "-fixture"):
            subprocess.run(["docker", "rm", "-f", owned], capture_output=True, timeout=10)
        if relay:
            relay.close()
        report["elapsed_seconds"] = round(time.monotonic() - started, 2)
        (root / "requests.json").write_text(json.dumps(requests, indent=2))
        (root / "responses.json").write_text(json.dumps(responses, indent=2))
        (root / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
    return 0 if report.get("status") == "completed" else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_args: sys.exit(124))
    sys.exit(main(args))
