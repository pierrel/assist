"""Exercise the real launcher with a recording Docker executable, without Docker."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("gateway,inspect_status", [
    ("172.17.0.1", 0), ("", 0), ("<no value>", 0), ("172.17.0.1", 1)])
def test_private_search_bindings_require_bridge_before_removal(tmp_path, gateway, inspect_status):
    docker = tmp_path / "docker"
    calls = tmp_path / "calls.jsonl"
    docker.write_text(f"#!{sys.executable}\n" + '''import json, os, sys
with open(os.environ["DOCKER_CALLS"], "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
if sys.argv[1:3] == ["network", "inspect"]:
    print(os.environ["TEST_GATEWAY"])
    sys.exit(int(os.environ["INSPECT_STATUS"]))
''')
    docker.chmod(0o755)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "secret").write_text("fixture-secret")
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}",
               DOCKER_CALLS=str(calls), TEST_GATEWAY=gateway,
               INSPECT_STATUS=str(inspect_status),
               SEARXNG_RUNTIME_DIR=str(runtime), SEARXNG_IMAGE="fixture-image",
               SEARXNG_PORT="8890")
    script = Path(__file__).resolve().parents[1] / "scripts" / "searxng.sh"
    result = subprocess.run(["bash", str(script), "up"], env=env,
                            capture_output=True, text=True, timeout=10)
    commands = [json.loads(line) for line in calls.read_text().splitlines()]
    assert commands[0][:3] == ["network", "inspect", "bridge"]
    if inspect_status or not gateway or gateway == "<no value>":
        assert result.returncode != 0
        assert len(commands) == 1  # Existing container was never removed.
        return
    assert result.returncode == 0, result.stderr
    assert commands[1] == ["rm", "-f", "assist-searxng"]
    run = commands[2]
    assert run[0] == "run" and run[-1] == "fixture-image"
    assert [run[i + 1] for i, arg in enumerate(run) if arg == "-p"] == [
        "127.0.0.1:8890:8080", "172.17.0.1:8890:8080"]
