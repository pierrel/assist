"""Synthetic proposal, completed turn, masked approval and actual GPG output."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import shutil
import tempfile
import threading

import pytest

from assist.protected_gpg import GPGProposal, ProtectedGPG, ProtectedGPGError
from assist.protected_gpg_approval import GPGApprovals, proposal_tools


@pytest.fixture
def flow(tmp_path):
    work = tmp_path/'domain'
    work.mkdir()
    (work/'input.txt').write_text('Synthetic reviewed input.\n')
    private = Path(tempfile.mkdtemp(prefix='gpg-flow-', dir='/tmp'))
    active = {'turn': True}
    locks = []
    def stage(*_):
        if not active['turn']:
            raise ProtectedGPGError('Proposal requires active managed turn')
    def isolated(*_):
        if active['turn'] or not locks:
            raise ProtectedGPGError('Owning turn remains active')
    @contextmanager
    def lifecycle(proposal):
        locks.append(proposal)
        try:
            isolated()
            yield
        finally:
            locks.pop()
    execution = ProtectedGPG(isolated, str(private))
    approvals = GPGApprovals(execution, stage, lifecycle)
    proposal = GPGProposal('thread', 'encrypt', str(work), 'input.txt', 'output.gpg')
    try:
        yield approvals, proposal, active, work
    finally:
        execution.close()
        shutil.rmtree(private)


def test_real_proposal_turn_teardown_approval_roundtrip(flow):
    approvals, proposal, active, work = flow
    tools = proposal_tools(approvals, 'current-user', 'thread', str(work))
    assert [t.name for t in tools] == ['gpg_symmetric_encrypt', 'gpg_symmetric_decrypt']
    card = tools[0].invoke({'input_path': 'input.txt', 'output_path': 'output.gpg'})
    assert 'passphrase' not in str(card)
    active['turn'] = False  # The completed proposal turn retains no backend.
    result = approvals.approve('current-user', 'thread', card['token'], 'synthetic-only')
    assert result['status'] == 'success'
    assert set(result) == {'status', 'output_path', 'bytes'}
    with pytest.raises(ProtectedGPGError):
        approvals.approve('current-user', 'thread', card['token'], 'synthetic-only')
    active['turn'] = True
    decrypt = tools[1].invoke({'input_path': 'output.gpg', 'output_path': 'restored.txt'})
    active['turn'] = False
    approvals.approve('current-user', 'thread', decrypt['token'], 'synthetic-only')
    assert (work/'restored.txt').read_bytes() == (work/'input.txt').read_bytes()


@pytest.mark.parametrize('case', ['owner', 'thread', 'cancel', 'expired', 'changed', 'active'])
def test_actual_approval_failure_controls(flow, case):
    approvals, proposal, active, work = flow
    card = approvals.propose('current-user', proposal)
    token = card['token']
    active['turn'] = case == 'active'
    owner, tid = 'current-user', 'thread'
    if case == 'owner': owner = 'other-user'
    if case == 'thread': tid = 'other-thread'
    if case == 'cancel': approvals.cancel(owner, tid, token)
    if case == 'expired':
        approvals._pending[token] = replace(approvals._pending[token], deadline=0)
    if case == 'changed': (work/'input.txt').write_text('Changed after user review')
    with pytest.raises(ProtectedGPGError):
        approvals.approve(owner, tid, token, 'synthetic-only')
    assert not (work/'output.gpg').exists()
    assert not approvals.execution._grants


def test_duplicate_concurrent_submission_only_one_executes(flow):
    approvals, proposal, active, work = flow
    card = approvals.propose('current-user', proposal)
    active['turn'] = False
    results = []
    barrier = threading.Barrier(2)
    def submit():
        barrier.wait()
        try:
            results.append(approvals.approve('current-user','thread',card['token'],'synthetic-only'))
        except ProtectedGPGError:
            results.append('denied')
    first = threading.Thread(target=submit)
    second = threading.Thread(target=submit)
    first.start(); second.start()
    first.join(10); second.join(10)
    assert not first.is_alive() and not second.is_alive()
    assert sum(isinstance(result, dict) for result in results) == 1
    assert results.count('denied') == 1


def test_slow_isolation_cannot_renew_original_review_expiry(flow, monkeypatch):
    approvals, proposal, active, work = flow
    card = approvals.propose('current-user', proposal)
    active['turn'] = False
    pending = approvals._pending[card['token']]
    clock = [pending.deadline - 1]
    monkeypatch.setattr('assist.protected_gpg.time.monotonic', lambda:clock[0])
    original = approvals.execution._require_isolation
    def delayed(*args):
        original(*args)
        clock[0] = pending.deadline + 1
    monkeypatch.setattr(approvals.execution, '_require_isolation', delayed)
    with pytest.raises(ProtectedGPGError, match='expired before execution'):
        approvals.approve('current-user','thread',card['token'],'synthetic-only')
    assert not approvals.execution._grants
    assert not (work/'output.gpg').exists()
