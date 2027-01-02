"""Managed invocation eligibility without graph-construction startup waits."""
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from assist.protected_gpg import ProtectedGPGError
from assist.protected_gpg_approval import GPGApprovals
from assist import protected_gpg_tools as module
from assist.sandbox import DockerSandboxBackend


class SyntheticStartingSandbox:
    def __init__(self, future):
        self.future = future
        self.waits = 0
    def wait(self):
        self.waits += 1
        return self.future.result()


def setup_proposal(tmp_path, monkeypatch, wrapper_type):
    work = tmp_path/'thread'/'domain'
    work.mkdir(parents=True)
    (work/'input.txt').write_text('Ordinary synthetic input')
    (tmp_path/'thread'/'tmp').mkdir()
    monkeypatch.setattr(module, 'managed_startup_type', lambda:wrapper_type)
    checked = []
    monkeypatch.setattr(module, 'ManagedGPGIsolation',
        lambda backend, root, tid: lambda *_: checked.append((backend, root, tid)))
    def no_stage(*_): raise AssertionError('Unbound stage check used')
    approvals = GPGApprovals(None, no_stage, None)
    return work, checked, approvals


def test_older_host_capable_base_gets_no_protected_tools(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'assist.sandbox_startup', None)
    assert module.managed_proposal_tools(None,'owner',str(tmp_path),'thread',
        str(tmp_path/'thread/domain'),object()) == ()


def test_graph_build_does_not_wait_and_invocation_uses_resolved_backend(tmp_path, monkeypatch):
    work, checked, approvals = setup_proposal(tmp_path,monkeypatch,SyntheticStartingSandbox)
    future = Future()
    wrapper = SyntheticStartingSandbox(future)
    tools = module.managed_proposal_tools(approvals,'owner',str(tmp_path),'thread',str(work),wrapper)
    assert len(tools)==2 and wrapper.waits==0 and not future.done()
    backend = object.__new__(DockerSandboxBackend)
    future.set_result(backend)
    result = tools[0].invoke({'input_path':'input.txt','output_path':'output.gpg'})
    assert result['state']=='pending'
    assert wrapper.waits==1
    assert checked==[(backend,str(tmp_path),'thread')]
    assert approvals.previews('owner','thread')==[result]
    assert approvals.previews('other-owner','thread')==[]


def test_unknown_backend_with_wait_method_is_not_a_capability(tmp_path, monkeypatch):
    work, checked, approvals = setup_proposal(tmp_path,monkeypatch,SyntheticStartingSandbox)
    unrelated = SimpleNamespace(wait=lambda:pytest.fail('Unknown backend waited'))
    assert module.managed_proposal_tools(approvals,'owner',str(tmp_path),'thread',str(work),unrelated)==()
    assert not checked


def test_bad_startup_result_reports_unavailable_without_authorization(tmp_path, monkeypatch):
    work, checked, approvals = setup_proposal(tmp_path,monkeypatch,SyntheticStartingSandbox)
    future = Future(); future.set_result(object())
    tools = module.managed_proposal_tools(approvals,'owner',str(tmp_path),'thread',str(work),SyntheticStartingSandbox(future))
    result = tools[0].invoke({'input_path':'input.txt','output_path':'output.gpg'})
    assert result['status']=='unavailable'
    assert not checked and not approvals._pending


def test_existing_startup_wrapper_invocation_where_available(tmp_path, monkeypatch):
    try:
        starting_type = module.managed_startup_type()
    except ProtectedGPGError:
        pytest.skip('Matching managed startup source is absent in this candidate')
    work, checked, approvals = setup_proposal(tmp_path,monkeypatch,starting_type)
    future = Future()
    wrapper = starting_type(future,SimpleNamespace(live=None))
    tools = module.managed_proposal_tools(approvals,'owner',str(tmp_path),'thread',str(work),wrapper)
    assert len(tools)==2 and not future.done()
    backend = object.__new__(DockerSandboxBackend)
    future.set_result(backend)
    assert tools[0].invoke({'input_path':'input.txt','output_path':'output.gpg'})['state']=='pending'
    assert checked==[(backend,str(tmp_path),'thread')]
