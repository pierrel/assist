"""Exercise the runner's connection fence without making any connection."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize(('url', 'port', 'allowed'), [
    ('https://localhost/v1', 443, True),
    ('http://localhost/v1', 80, True),
    ('http://localhost:8000/v1', 8000, True),
    ('https://localhost/v1', 80, False),
    ('https://localhost:8000/v1', 8001, False),
])
def test_runner_model_port_fence(url, port, allowed):
    script = Path(__file__).parents[1] / 'scripts/run_sms_conversation_eval.py'
    # Fake pytest emits only an audit event. It never opens a network socket or
    # imports the agent; the runner's permanent audit hook stays in the child.
    code = """
import runpy, sys, types
script, port, allowed = sys.argv[1], int(sys.argv[2]), sys.argv[3] == 'True'
def probe(*args, **kwargs):
    try:
        sys.audit('socket.connect', None, ('127.0.0.1', port))
    except PermissionError:
        assert not allowed
    else:
        assert allowed
    return 0
sys.modules['pytest'] = types.SimpleNamespace(main=probe)
sys.argv = [script, '--real']
runpy.run_path(script, run_name='__main__')
"""
    result = subprocess.run([sys.executable, '-c', code, str(script), str(port), str(allowed)],
                            env={'PATH': os.environ.get('PATH', ''), 'ASSIST_MODEL_URL': url},
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'Isolation complete:' in result.stdout
