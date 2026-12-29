"""Check pinned native parent-only location tools after each Hermes upgrade.

Run with the runtime's Python in a network-disabled container. The default
worker is the packaged file; ASSIST_HERMES_WORKER can name a read-only candidate.
Uses real native tool resolution, availability caching and execution middleware.
Host control is synthetic; no provider, routing or model request is made.
"""
import hashlib
import runpy
import signal
import tempfile
import os
signal.alarm(30)
os.environ["HERMES_HOME"] = tempfile.mkdtemp(prefix="hermes-location-compat-")
from types import SimpleNamespace

from agent.delegation_context import delegated_child_context
from hermes_cli.middleware import run_tool_execution_middleware
from tools.delegate_tool_toolsets import _resolve_child_toolsets
from tools.registry import registry
from model_tools import get_tool_definitions

worker = runpy.run_path(os.environ.get('ASSIST_HERMES_WORKER', '/opt/assist/hermes_worker.py'))
values = worker['_register_boundaries'].__globals__
calls = []
values['control'] = lambda path, value: calls.append((path, value)) or {'result': 'host'}
parent = SimpleNamespace(session_id='parent-before-compression')
names = {'get_location', 'travel', 'directions', 'location_public_control'}
schemas = [{'function': {'name': name, 'description': name,
    'parameters': {'type': 'object', 'properties': {}}}} for name in sorted(names)]
worker['_register_boundaries'](schemas, lambda: parent.session_id)

def exposed():
    return {item['function']['name'] for item in get_tool_definitions(
        enabled_toolsets=['assist_egress'], quiet_mode=True, skip_tool_search_assembly=True)
        if item['function']['name'] in names}

assert exposed() == names
for requested in (None, ['assist_egress']):
    with delegated_child_context('child'):
        enabled, disabled = _resolve_child_toolsets(
            SimpleNamespace(enabled_toolsets=['assist_egress']), requested, 'worker')
        assert 'assist_egress' in enabled
        assert exposed() == {'location_public_control'}, 'parent availability cache leaked into child'
assert exposed() == names, 'child verdict leaked back into parent'

def invoke(name, sid):
    return run_tool_execution_middleware(name, {},
        lambda args: registry.dispatch(name, args, session_id=sid), session_id=sid)

for name in ('get_location', 'travel', 'directions'):
    before = len(calls)
    denied = invoke(name, 'child')
    assert 'only to the parent' in str(denied)
    assert len(calls) == before, 'guessed child call reached relay'
    assert invoke(name, parent.session_id) == 'host'
assert invoke('location_public_control', 'child') == 'host'
parent.session_id = 'parent-after-compression'
assert invoke('get_location', parent.session_id) == 'host'
before = len(calls)
assert 'only to the parent' in str(invoke('get_location', 'parent-before-compression'))
assert len(calls) == before
print('PASS native availability default/explicit child inheritance, guessed calls, public control, compression')
print('pinned_resolver_sha256=' + hashlib.sha256(open('/opt/hermes/tools/delegate_tool_toolsets.py','rb').read()).hexdigest())
