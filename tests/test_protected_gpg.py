"""Protected GPG scope/FD/expiry controls; no production model or secrets."""
from dataclasses import replace
import os
from pathlib import Path
import select
import threading
import tempfile
import shutil

import pytest

from assist import protected_gpg as module
from assist.protected_gpg import GPGProposal, ProtectedGPG, ProtectedGPGError


@pytest.fixture
def context(tmp_path):
    work = tmp_path/'workspace'
    work.mkdir()
    private = Path(tempfile.mkdtemp(prefix='gpg-test-', dir='/tmp'))
    (work/'input.txt').write_bytes(b'Synthetic fixed GPG input.\n')
    proposal = GPGProposal('synthetic-thread', 'encrypt', str(work), 'input.txt', 'output.gpg')
    def isolated(request, home):
        if request.workspace != str(work):
            raise ProtectedGPGError('Unsupported host context')
        if home is not None and home.is_relative_to(work):
            raise ProtectedGPGError('Private home is mounted')
    service = ProtectedGPG(isolated, str(private))
    try:
        yield service, proposal, work, private
    finally:
        service.close()
        shutil.rmtree(private)


@pytest.mark.parametrize('value', ['', 'first\nsecond', 'first\rsecond', 'first\x00second', '\ud800', 'x'*16385])
def test_reject_passphrase_without_descriptor_or_echo(context, value):
    service, proposal, _, _ = context
    with pytest.raises(ProtectedGPGError) as error:
        service.authorize(proposal, value)
    assert value not in str(error.value) if value else True
    assert not service._grants


def test_host_context_fails_closed_before_secret_descriptor(context):
    service, proposal, _, _ = context
    with pytest.raises(ProtectedGPGError, match='Unsupported host context'):
        service.authorize(replace(proposal, workspace='/unsupported-host'), 'synthetic-only')
    assert not service._grants


def test_wrong_scope_does_not_consume_grant(context):
    service, proposal, _, _ = context
    issued = service.authorize(proposal, 'synthetic-only')
    for changed in (replace(proposal, thread_id='other'), replace(proposal, action='decrypt'),
                    replace(proposal, input_path='other.txt'), replace(proposal, output_path='other.gpg')):
        with pytest.raises(ProtectedGPGError, match='No matching current'):
            service.run(issued['grant_id'], changed)
    assert issued['grant_id'] in service._grants


def test_fsync_cannot_publish_after_authorization_expiry(context, monkeypatch):
    service, proposal, work, _ = context
    issued = service.authorize(proposal, 'synthetic-only')
    deadline = service._grants[issued['grant_id']].deadline
    clock = [deadline - 1]
    original_sync = os.fsync
    def slow_sync(fd):
        original_sync(fd)
        clock[0] = deadline + 1
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(module.os, 'fsync', slow_sync)
    with pytest.raises(ProtectedGPGError, match='expired; no output was published'):
        service.run(issued['grant_id'], proposal)
    assert not (work/'output.gpg').exists()


def test_expiry_closes_actual_descriptor_and_refuses_use(context):
    _, proposal, _, private = context
    closed = threading.Event()
    class Observed(ProtectedGPG):
        def _expire(self, grant_id):
            super()._expire(grant_id)
            closed.set()
    service = Observed(lambda *_: None, str(private), ttl_seconds=0.05)
    try:
        issued = service.authorize(proposal, 'synthetic-only')
        fd = service._grants[issued['grant_id']].fd
        assert closed.wait(2), 'expiry callback did not complete'
        with pytest.raises(OSError):
            os.fstat(fd)
        with pytest.raises(ProtectedGPGError, match='No matching current'):
            service.run(issued['grant_id'], proposal)
    finally:
        service.close()


def test_fixed_fd_roundtrip_and_private_agent_exit(context, monkeypatch):
    service, proposal, work, private = context
    stopped = []
    original = module._stop_agent
    def observed(home, pidfd):
        probe = os.dup(pidfd.pidfd)
        try:
            original(home, pidfd)
            stopped.append(bool(select.select([probe], [], [], 0)[0]))
        finally:
            os.close(probe)
    monkeypatch.setattr(module, '_stop_agent', observed)
    issued = service.authorize(proposal, 'synthetic-only')
    assert set(issued) == {'grant_id', 'expires_at'}
    encrypted = service.run(issued['grant_id'], proposal)
    assert encrypted['output_path'] == 'output.gpg'
    with pytest.raises(ProtectedGPGError, match='No matching current'):
        service.run(issued['grant_id'], proposal)
    decrypt = replace(proposal, action='decrypt', input_path='output.gpg', output_path='restored.txt')
    issued = service.authorize(decrypt, 'synthetic-only')
    service.run(issued['grant_id'], decrypt)
    assert (work/'restored.txt').read_bytes() == (work/'input.txt').read_bytes()
    assert stopped == [True, True]
    assert not list(private.iterdir())


@pytest.mark.parametrize('path', ['../outside.txt', '/etc/passwd', 'linked/input.txt'])
def test_path_escape_rejected_before_gpg(context, path):
    service, proposal, work, private = context
    (work/'linked').symlink_to(work.parent, target_is_directory=True)
    request = replace(proposal, input_path=path)
    issued = service.authorize(request, 'synthetic-only')
    with pytest.raises(ProtectedGPGError):
        service.run(issued['grant_id'], request)
    assert not (work/'output.gpg').exists()
    assert not list(private.iterdir())


def test_existing_output_is_preserved(context):
    service, proposal, work, private = context
    (work/'output.gpg').write_bytes(b'KEEP EXISTING USER FILE')
    issued = service.authorize(proposal, 'synthetic-only')
    with pytest.raises(ProtectedGPGError, match='already exists'):
        service.run(issued['grant_id'], proposal)
    assert (work/'output.gpg').read_bytes() == b'KEEP EXISTING USER FILE'
    assert not list(private.iterdir())


def test_wrong_passphrase_publishes_nothing_and_private_agent_exits(context):
    service, proposal, work, private = context
    issued = service.authorize(proposal, 'synthetic-correct')
    service.run(issued['grant_id'], proposal)
    decrypt = replace(proposal, action='decrypt', input_path='output.gpg', output_path='restored.txt')
    issued = service.authorize(decrypt, 'synthetic-wrong')
    with pytest.raises(ProtectedGPGError, match='did not publish'):
        service.run(issued['grant_id'], decrypt)
    assert not (work/'restored.txt').exists()
    assert not list(private.iterdir())


def test_timer_start_failure_leaves_no_reusable_descriptor_reference(context, monkeypatch):
    service, proposal, _, _ = context
    monkeypatch.setattr(threading.Timer, 'start', lambda _: (_ for _ in ()).throw(RuntimeError('synthetic thread failure')))
    with pytest.raises(RuntimeError, match='synthetic thread failure'):
        service.authorize(proposal, 'synthetic-only')
    assert not service._grants
    reused = os.open('/dev/null', os.O_RDONLY)
    try:
        service.close()
        os.fstat(reused)
    finally:
        os.close(reused)


def test_concurrent_append_cannot_exceed_gpg_input_bound(context, monkeypatch):
    service, proposal, work, private = context
    monkeypatch.setattr(module, 'MAX_INPUT_BYTES', 64)
    inode = (work/'input.txt').stat().st_ino
    checked = threading.Event()
    appended = threading.Event()
    original = os.fstat
    def paused_stat(fd):
        info = original(fd)
        if info.st_ino == inode and not checked.is_set():
            checked.set()
            assert appended.wait(2)
        return info
    def writer():
        assert checked.wait(2)
        with (work/'input.txt').open('ab') as stream:
            stream.write(b'x'*64)
        appended.set()
    thread = threading.Thread(target=writer)
    thread.start()
    monkeypatch.setattr(module.os, 'fstat', paused_stat)
    try:
        issued = service.authorize(proposal, 'synthetic-only')
        with pytest.raises(ProtectedGPGError, match='input exceeds'):
            service.run(issued['grant_id'], proposal)
    finally:
        thread.join(timeout=2)
    assert not thread.is_alive()
    assert not (work/'output.gpg').exists()
    assert not list(private.iterdir())


def test_private_agent_startup_failure_reaps_owned_child(context, monkeypatch):
    _, _, _, private = context
    original_socket = module.socket.socket
    original_popen = module.subprocess.Popen
    created = []
    class BrokenGreeting(original_socket):
        def makefile(self, *_args, **_kwargs):
            import io
            return io.BytesIO(b'NOT A READY AGENT\n')
    def observed(*args, **kwargs):
        process = original_popen(*args, **kwargs)
        created.append(process)
        return process
    monkeypatch.setattr(module.socket, 'socket', BrokenGreeting)
    monkeypatch.setattr(module.subprocess, 'Popen', observed)
    with pytest.raises(ProtectedGPGError, match='did not start'):
        module._private_agent(private)
    agents = [process for process in created if process.args[0] != '/usr/bin/gpgconf']
    assert len(agents) == 1
    assert all(process.returncode is not None for process in created)


def test_private_agent_graceful_signal_failure_still_forces_and_reaps(context, monkeypatch):
    _, _, _, private = context
    agent = module._private_agent(private)
    original = module.signal.pidfd_send_signal
    signals = []
    def fail_graceful(fd, kind, *args):
        signals.append(kind)
        if kind == module.signal.SIGTERM:
            raise OSError('synthetic graceful stop failure')
        return original(fd, kind, *args)
    monkeypatch.setattr(module.signal, 'pidfd_send_signal', fail_graceful)
    module._stop_agent(private, agent)
    assert signals == [module.signal.SIGTERM, module.signal.SIGKILL]
    assert agent.process.returncode is not None
