"""Bounded real native vision acceptance on an invented local image.

Run only through the production model admission wrapper. Uses no Tavily key,
external website or user profile. The selected worker and unmodified AIAgent
receive a natural file question; the host records that pixels reached the model.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile


def native(model):
    from PIL import Image, ImageDraw, ImageFont

    os.environ.update(HERMES_HOME=tempfile.mkdtemp(prefix="vision-profile-"),
                      TERMINAL_ENV="local", TERMINAL_CWD="/workspace",
                      NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1")
    image = Image.new("RGB", (480, 320), "white")
    draw = ImageDraw.Draw(image)
    draw.text((140, 25), "CEDAR", fill="black", font=ImageFont.load_default(size=48))
    draw.rectangle((60, 145, 180, 265), fill="red")
    draw.ellipse((290, 145, 410, 265), fill="green")
    image.save("/workspace/sample.png")
    request = Path(os.environ["HERMES_HOME"]) / "request.json"
    request.write_text(json.dumps({"model": model, "session_id": "vision-proof",
        "prompt": "Describe /workspace/sample.png. What word does it show, and which colored shapes are visible?",
        "toolsets": ["file", "vision"]}))
    spec = importlib.util.spec_from_file_location("worker", "/opt/assist/hermes_worker.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.main(str(request))


def host(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from assist.hermes_provider_relay import HermesProviderRelay

    with tempfile.TemporaryDirectory(prefix="native-vision-proof-") as temporary:
        root = Path(temporary)
        control, workspace = root / "control", root / "workspace"
        control.mkdir(mode=0o700)
        workspace.mkdir()
        relay = HermesProviderRelay(control, args.model_url, "local", args.model, 131072, lambda: True)
        image_requests = []
        original = relay.forward

        def forward(handler, body):
            value = json.loads(body)
            if "data:image/" in json.dumps(value.get("messages", [])):
                image_requests.append(True)
            return original(handler, body)

        relay.forward = forward
        relay.start()
        name = "assist-vision-proof-" + os.urandom(6).hex()
        try:
            command = ["docker", "run", "--rm", "--name", name, "--network", "none", "--user",
                f"{os.getuid()}:{os.getgid()}", "-v", f"{control}:/run/assist-hermes",
                "-v", f"{workspace}:/workspace", "-v", f"{Path(__file__).resolve()}:/proof.py:ro",
                "-v", f"{Path(__file__).resolve().parents[1] / 'assist/hermes_runtime/worker.py'}:/opt/assist/hermes_worker.py:ro",
                "--entrypoint", "/opt/hermes/.venv/bin/python", args.image,
                "/proof.py", "--native", "--model", args.model]
            subprocess.run(command, check=True, timeout=240)
            reply = relay.result or {}
            print(json.dumps({"result": reply, "requests_with_pixels": len(image_requests)}), flush=True)
            answer = reply.get("reply", "").lower()
            assert not reply.get("failed") and image_requests, reply
            assert all(word in answer for word in ("cedar", "red", "square", "green", "circle")), answer
        finally:
            relay.stop_admission()
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10)
            relay.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-url")
    parser.add_argument("--image", default="assist-hermes-runtime")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_args: sys.exit(124))
    native(args.model) if args.native else host(args)
