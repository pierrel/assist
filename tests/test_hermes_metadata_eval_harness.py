"""Fault the eval driver and observe scripted HTTP bytes; no model or worker."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


BOOTSTRAP = r'''
import json, os, runpy, sys
from pathlib import Path
from types import SimpleNamespace
script, root, mode = sys.argv[1:]
root = Path(root)
os.environ['ASSIST_THREADS_DIR'] = str(root / 'threads')
sys.path.insert(0, str(Path(script).parents[1]))
from assist import model_manager
model_manager.current_model_config = lambda: SimpleNamespace(model='synthetic')
from assist.hermes_runtime import HermesRuntimeManager
from manage.web import threads, state
import tempfile
owned = root / 'owned-trial'
owned.mkdir()
original_mkdtemp = tempfile.mkdtemp
tempfile.mkdtemp = lambda *a, **kw: str(owned) if kw.get('prefix') == 'native-metadata-natural-' else original_mkdtemp(*a, **kw)
state.MANAGER.root_dir = str(owned / 'threads')
calls, stops = [], []
def stop(self, tid):
    stops.append(tid)
    if mode == 'teardown':
        raise RuntimeError('Synthetic teardown failure')
    self.turns.pop(tid, None)
HermesRuntimeManager.stop = stop
def fail(rid, tid, **kwargs):
    calls.append(rid)
    threads._runs().claim(tid, rid)
    if mode == 'rename-error' and len(calls) == 1:
        state.hermes_thread_title(tid, 'propose', 'Plan balcony garden', 'llm')
        workspace = Path(threads.MANAGER.thread_default_working_dir(tid))
        workspace.mkdir(parents=True, exist_ok=True)
        (workspace / 'garden-plan.md').write_text('Check the garden soil and pots before buying supplies.')
        threads._runs().transition(tid, rid, 'success', result='The checklist is saved.')
        return
    if mode == 'rename-error':
        state.hermes_thread_title(tid, 'rename', 'Balcony weekend')
    if mode == 'term':
        raise SystemExit(124)
    if mode == 'startup':
        threads._HERMES_RUNTIME.turns[tid] = SimpleNamespace(
            diagnostic=b'Synthetic startup failure', backend=None)
    threads._runs().transition(tid, rid, 'error', error='Synthetic ordinary failure')
threads._execute_run = fail
output = root / 'result.json'
sys.argv = ['eval', '--baseline', '--image', 'sha256:' + 'a' * 64,
            '--trial', '1', '--output', str(output)]
try:
    runpy.run_path(script, run_name='__main__')
except SystemExit as error:
    assert error.code == (124 if mode == 'term' else 1)
except RuntimeError as error:
    assert mode == 'teardown' and str(error) == 'Synthetic teardown failure'
record = json.loads(output.read_text())
assert len(calls) == (2 if mode == "rename-error" else 1)
assert len(stops) == 1
assert not record['natural_pass'] and not record['finished_trial']
assert owned.exists() == (mode == 'teardown')
if mode == 'startup':
    assert len(record['worker_diagnostics']) == 1
if mode == 'teardown':
    assert record['teardown_error'] == 'RuntimeError'
    assert Path(record['retained_temp_state']).is_dir()
if mode == 'error':
    assert record['failure_phase'] == 'ordinary_run'
if mode == 'rename-error':
    assert record['ordinary_status'] == 'success'
    assert record['rename_status'] == 'error'
    assert record['failure_phase'] == 'rename_run'

if mode == 'observer':
    import http.server, io, threading
    from assist.hermes_provider_relay import HermesProviderRelay
    class Upstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            body = b'{"synthetic":"response-sentinel"}'
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    server = http.server.HTTPServer(('127.0.0.1', 0), Upstream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    directory = root / 'relay'
    directory.mkdir()
    relay = HermesProviderRelay(directory, f'http://127.0.0.1:{server.server_port}/v1',
                                'auth-sentinel', 'synthetic', 8192, lambda: True)
    handler = SimpleNamespace(send_response=lambda *a: None,
                              send_header=lambda *a: None,
                              end_headers=lambda: None, wfile=io.BytesIO())
    try:
        relay.boundary({'operation':'one', 'kind':'tool', 'tool':'write_file'})
        relay.forward(handler, json.dumps({'model':'synthetic',
                                         'messages':['request-sentinel']}).encode())
        relay.settle('one')
        assert b'response-sentinel' in handler.wfile.getvalue()
    finally:
        relay.close()
        server.shutdown()
        server.server_close()
    raw = (root / record['timeline']).read_text()
    assert not any(value in raw for value in ['auth-sentinel','request-sentinel','response-sentinel'])
    events = [json.loads(line) for line in raw.splitlines()]
    kinds = [event['kind'] for event in events]
    for kind in ['upstream_send_begin','upstream_sent','upstream_response_headers',
                 'upstream_first_bytes','relay_finished']:
        assert kind in kinds
    assert kinds.index('upstream_sent') < kinds.index('upstream_first_bytes')
    assert all(set(event) <= {'seconds','unix','kind','bytes','tool'} for event in events)
'''


@pytest.mark.parametrize("fault", ["error", "term", "startup", "teardown", "observer", "rename-error"])
def test_natural_driver_preserves_failed_result_and_stops_trial(tmp_path, fault):
    script = Path(__file__).resolve().parents[1] / "scripts/eval-hermes-thread-metadata.py"
    result = subprocess.run(
        [sys.executable, "-c", BOOTSTRAP, str(script), str(tmp_path), fault],
        cwd=script.parent.parent, env=dict(os.environ), capture_output=True,
        text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    saved = json.loads((tmp_path / "result.json").read_text())
    if fault == "term":
        assert "ordinary_status" not in saved
    elif fault == "rename-error":
        assert saved["ordinary_status"] == "success"
        assert saved["rename_status"] == "error"
    else:
        assert saved["ordinary_status"] == "error"
