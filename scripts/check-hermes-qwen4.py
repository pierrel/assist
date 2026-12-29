"""Actual worker/native parent-child request proof, without inference.

Run in the pinned Hermes image with network:none and no GPU or private mounts.
Mount the candidate worker at /opt/assist/hermes_worker.py and the committed
thinking-control fixture at /fixtures/qwen4-thinking.jinja. Only loopback metadata
and scripted completions exist; the pinned Qwen4 template rejects invalid wire
controls. Each scenario uses a fresh process/profile; no real model is loaded.
"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

MODEL = "AtomicChat_Qwen4-35B-A3B-Uncensored-AD-IQ4_XS"
SCENARIOS = {
    "new": ({}, "high"),
    "existing": ({"agent": {}, "skills": {"disabled": ["pdf"]}}, "high"),
    "low": ({"agent": {"reasoning_effort": "low"}}, "low"),
    "off": ({"agent": {"reasoning_effort": False}}, "off"),
    "none": ({"agent": {"reasoning_effort": "none"}}, "off"),
    "child_low": ({"delegation": {"reasoning_effort": "low"}}, ("high", "low")),
    "override": ({"agent": {"reasoning_effort": "low", "reasoning_overrides": {MODEL: "xhigh"}}}, "xhigh"),
    "arete": ({}, "medium"),
}


def turn(scenario):
    root = Path(tempfile.mkdtemp(prefix="qwen4-native-"))
    os.environ.update(HERMES_HOME=str(root), HERMES_SESSION_PLATFORM="api_server",
                      TERMINAL_CWD="/workspace", HTTP_PROXY="http://127.0.0.1:9",
                      HTTPS_PROXY="http://127.0.0.1:9", NO_PROXY="127.0.0.1,localhost")
    sys.path.insert(0, "/opt/hermes")
    import hermes_yaml as yaml
    from jinja2 import Environment
    from run_agent import AIAgent
    from tools.delegate_tool_config import _resolve_child_runtime

    config, expected = SCENARIOS[scenario]
    model = "NousResearch_Arete-27B" if scenario == "arete" else MODEL
    if scenario != "new":
        (root / "config.yaml").write_text(yaml.safe_dump(config))
    spec = importlib.util.spec_from_file_location("worker", "/opt/assist/hermes_worker.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.control = lambda *_a, **_kw: {}
    worker._register_boundaries = lambda *_a, **_kw: None
    payloads = []

    def forward(self):
        if self.command == "POST" and self.path == "/v1/chat/completions":
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            payloads.append(payload)
            body = {"id": "synthetic", "object": "chat.completion", "created": 0, "model": model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ready"},
                                 "finish_reason": "stop"}]}
        elif self.command == "GET" and self.path.endswith("models"):
            body = {"data": [{"id": model, "context_length": 131072}]}
        else:
            self.send_error(404)
            return
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    worker._ProviderBridge._forward = forward

    def conversation(agent, *_a, **_kw):
        def request(native):
            kwargs = native._build_api_kwargs([{"role": "user", "content": "Say ready."}], [])
            kwargs["stream"] = False
            native.client.chat.completions.create(**kwargs)
        request(agent)
        cfg = yaml.safe_load((root / "config.yaml").read_text())
        runtime = _resolve_child_runtime(agent, cfg["delegation"], agent.api_key,
            model=model, override_provider=None, override_base_url=None, override_api_key=None,
            override_api_mode=None, override_acp_command=None, override_acp_args=None)
        child = AIAgent(**runtime, quiet_mode=True, skip_context_files=True, skip_memory=True,
                        enabled_toolsets=[], side_agent=True, platform="subagent")
        try:
            request(child)
        finally:
            child.close()
        return {"final_response": "ready"}

    path = root / "request.json"
    path.write_text(json.dumps({"model": model, "session_id": "synthetic-qwen4",
                               "prompt": "Say ready.", "toolsets": []}))
    with patch.object(AIAgent, "run_conversation", conversation):
        worker.main(str(path))
    assert len(payloads) == 2, payloads
    print(json.dumps({"scenario": scenario, "captured_parent_child_efforts": [p.get("reasoning_effort") for p in payloads]}), flush=True)
    template = Environment().from_string(Path('/fixtures/qwen4-thinking.jinja').read_text())
    def fail(message):
        raise ValueError(message)
    expected_efforts = expected if isinstance(expected, tuple) else (expected, expected)
    for payload, expected_effort in zip(payloads, expected_efforts):
        effort = payload.get("reasoning_effort")
        if scenario != "arete":
            # Pinned llama.cpp normalizes native none to disabled thinking and
            # removes that unsupported template effort; accepted levels pass on.
            controls = ({"enable_thinking": False} if effort == "none"
                        else {"reasoning_effort": effort})
            rendered = template.render(raise_exception=fail, **controls).strip()
        else:
            rendered = effort
        assert rendered == expected_effort, (scenario, payload, rendered)
    saved = yaml.safe_load((root / "config.yaml").read_text())
    assert saved.get("agent", {}) == config.get("agent", {}), saved.get("agent")
    print(json.dumps({"scenario": scenario, "parent_child_effort": [p.get("reasoning_effort") for p in payloads],
                      "expected": expected, "status": "PASS"}), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        turn(sys.argv[1])
    else:
        for scenario in SCENARIOS:
            subprocess.run([sys.executable, __file__, scenario], check=True, timeout=45)
