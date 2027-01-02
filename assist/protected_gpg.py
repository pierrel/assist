"""One-use, scoped GnuPG operations; no agent-readable passphrase interface."""
from __future__ import annotations

from dataclasses import dataclass, replace
import fcntl
import hashlib
import os
from pathlib import Path, PurePosixPath
import select
import socket
import sys
import signal
import stat
import subprocess
import tempfile
import threading
import time
from typing import Callable, Literal
from uuid import uuid4

MAX_PASSPHRASE_BYTES = 16 * 1024
MAX_INPUT_BYTES = 32 * 1024 * 1024
MAX_OUTPUT_BYTES = 64 * 1024 * 1024
MAX_TTL_SECONDS = 300


class ProtectedGPGError(Exception):
    """A fixed, non-secret operation failure suitable for the tool caller."""


@dataclass(frozen=True)
class GPGInputReview:
    workspace: tuple[int, int]
    input_file: tuple[int, int, int, int]
    input_digest: str
    output_directory: tuple[int, int]
    scratch: tuple[int, int] | None = None


@dataclass(frozen=True)
class GPGProposal:
    """Trusted action and file paths; scratch is bound by the web composition."""

    thread_id: str
    action: Literal['encrypt', 'decrypt']
    workspace: str
    input_path: str
    output_path: str
    review: GPGInputReview | None = None
    scratch: str | None = None


@dataclass
class _Grant:
    proposal: GPGProposal
    fd: int
    deadline: float
    timer: threading.Timer


def _parent(root: int, relative: str) -> tuple[int, str]:
    """Open only real directories below an already opened workspace."""
    parts = relative.split('/')
    if (not relative or PurePosixPath(relative).is_absolute()
            or any(part in ('', '.', '..') or '\x00' in part for part in parts)):
        raise ProtectedGPGError('Use a relative workspace file path')
    current = os.dup(root)
    try:
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                            dir_fd=current)
            os.close(current)
            current = child
        return current, parts[-1]
    except BaseException:
        os.close(current)
        raise


def _roots(proposal: GPGProposal) -> tuple[int, int | None]:
    """Open the workspace and optional sibling tmp through one thread directory."""
    if proposal.scratch is None:
        return os.open(proposal.workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW), None
    workspace = Path(os.path.abspath(proposal.workspace))
    if os.path.abspath(proposal.scratch) != str(workspace.parent / 'tmp'):
        raise ProtectedGPGError('Protected output requires the owning thread scratch directory')
    thread = os.open(workspace.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    root = scratch = None
    try:
        root = os.open(workspace.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=thread)
        scratch = os.open('tmp', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=thread)
        return root, scratch
    except BaseException:
        for fd in (scratch, root):
            if fd is not None:
                os.close(fd)
        raise
    finally:
        os.close(thread)


def _file_parent(root: int, scratch: int | None, path: str, *, output=False):
    """Map only ordinary workspace inputs and the existing thread /tmp mount."""
    if scratch is None:
        return _parent(root, path)
    if path.startswith('/tmp/'):
        return _parent(scratch, path[5:])
    if output:
        raise ProtectedGPGError('Protected outputs must use the thread /tmp path')
    for prefix in ('/workspace/', '/user/'):
        if path.startswith(prefix):
            return _parent(root, path[len(prefix):])
    return _parent(root, path)


@dataclass
class _PrivateAgent:
    process: subprocess.Popen
    pidfd: int
    socket_path: Path


def _remove_agent_socket(home: Path, socket_path: Path) -> None:
    socket_path.unlink(missing_ok=True)
    if socket_path.parent != home:
        socket_path.parent.rmdir()


def _stop_agent(home: Path, agent: _PrivateAgent | None) -> None:
    """Terminate and reap the exact private child, without a cleanup command."""
    if agent is None:
        return
    try:
        try:
            signal.pidfd_send_signal(agent.pidfd, signal.SIGTERM)
        except OSError:
            pass
        if not select.select([agent.pidfd], [], [], 2)[0]:
            try:
                signal.pidfd_send_signal(agent.pidfd, signal.SIGKILL)
            except OSError:
                raise ProtectedGPGError('Private GnuPG cleanup could not be confirmed') from None
        agent.process.wait(timeout=2)
        _remove_agent_socket(home, agent.socket_path)
    finally:
        os.close(agent.pidfd)


def _private_agent(home: Path) -> _PrivateAgent:
    """Own the supervised agent from spawn, including failed startup."""
    # Supervised GnuPG accepts its standard socket as descriptor 3. A tiny
    # fixed bootstrap remaps that descriptor in the child, avoiding unsafe
    # preexec_fn use in the threaded web process. No secret is passed to it.
    bootstrap = (
        'import os,sys; os.dup2(int(sys.argv[1]),3,inheritable=True); '
        'os.execve("/usr/bin/gpg-agent",["gpg-agent","--no-options",'
        '"--homedir",sys.argv[2],"--supervised","--disable-scdaemon",'
        '"--no-allow-external-cache","--default-cache-ttl","0",'
        '"--max-cache-ttl","0"],'
        '{"HOME":sys.argv[2],"GNUPGHOME":sys.argv[2],"PATH":"/usr/bin:/bin",'
        '"XDG_RUNTIME_DIR":sys.argv[2],"LISTEN_PID":str(os.getpid()),"LISTEN_FDS":"1","LISTEN_FDNAMES":"std"})'
    )
    environment = {'PATH': '/usr/bin:/bin', 'HOME': str(home),
                   'GNUPGHOME': str(home), 'XDG_RUNTIME_DIR': str(home)}
    location = subprocess.run(['/usr/bin/gpgconf', '--homedir', str(home),
                               '--list-dirs', 'agent-socket'], env=environment,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=3, check=True)
    socket_path = Path(location.stdout.decode().strip())
    socket_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(socket_path))
        listener.listen(2)
        process = subprocess.Popen(
            [sys.executable, '-I', '-c', bootstrap, str(listener.fileno()), str(home)],
            pass_fds=(listener.fileno(),), stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True, env={'PATH': '/usr/bin:/bin'})
        agent = None
        try:
            agent = _PrivateAgent(process, os.pidfd_open(process.pid), socket_path)
            with socket.socket(socket.AF_UNIX) as control:
                control.settimeout(3)
                control.connect(str(socket_path))
                with control.makefile('rwb', buffering=0) as stream:
                    if not stream.readline(512).startswith(b'OK'):
                        raise ProtectedGPGError('Private GnuPG agent did not start')
                    stream.write(b'GETINFO pid\n')
                    if stream.readline(512).strip() != f'D {process.pid}'.encode():
                        raise ProtectedGPGError('Private GnuPG agent ownership changed')
                    if not stream.readline(512).startswith(b'OK'):
                        raise ProtectedGPGError('Private GnuPG agent did not start')
            return agent
        except BaseException:
            if agent is not None:
                _stop_agent(home, agent)
            else:
                process.kill()
                process.wait(timeout=2)
                _remove_agent_socket(home, socket_path)
            raise


def _snapshot_input(source: int) -> int:
    """Give GnuPG an immutable bounded snapshot, despite concurrent appends."""
    info = os.fstat(source)
    if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_INPUT_BYTES:
        raise ProtectedGPGError('GnuPG input must be a regular file no larger than 32 MiB')
    snapshot = os.memfd_create('assist-gpg-input', os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        total = 0
        while True:
            data = os.read(source, min(65536, MAX_INPUT_BYTES - total + 1))
            if not data:
                break
            total += len(data)
            if total > MAX_INPUT_BYTES:
                raise ProtectedGPGError('GnuPG input exceeds 32 MiB')
            pending = memoryview(data)
            while pending:
                pending = pending[os.write(snapshot, pending):]
        os.lseek(snapshot, 0, os.SEEK_SET)
        fcntl.fcntl(snapshot, fcntl.F_ADD_SEALS,
                    fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL)
        return snapshot
    except BaseException:
        os.close(snapshot)
        raise


def _file_identity(info) -> tuple[int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _digest(fd: int) -> str:
    digest = hashlib.sha256()
    offset = 0
    while data := os.pread(fd, 65536, offset):
        digest.update(data)
        offset += len(data)
    return digest.hexdigest()


def review_proposal(proposal: GPGProposal) -> GPGProposal:
    """Bind the displayed paths to their current input and workspace version."""
    root, scratch = _roots(proposal)
    source_parent = output_parent = source = snapshot = None
    try:
        source_parent, name = _file_parent(root, scratch, proposal.input_path)
        output_parent, output_name = _file_parent(root, scratch, proposal.output_path, output=True)
        source = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=source_parent)
        before = os.fstat(source)
        snapshot = _snapshot_input(source)
        after = os.fstat(source)
        if _file_identity(before) != _file_identity(after):
            raise ProtectedGPGError('Input changed while preparing GnuPG review')
        try:
            os.stat(output_name, dir_fd=output_parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise ProtectedGPGError('GnuPG output already exists; choose another path')
        workspace = os.fstat(root)
        output = os.fstat(output_parent)
        scratch_info = os.fstat(scratch) if scratch is not None else None
        return replace(proposal, review=GPGInputReview(
            (workspace.st_dev, workspace.st_ino), _file_identity(after),
            _digest(snapshot), (output.st_dev, output.st_ino),
            (scratch_info.st_dev, scratch_info.st_ino) if scratch_info is not None else None))
    finally:
        for fd in (snapshot, source, output_parent, source_parent, scratch, root):
            if fd is not None:
                os.close(fd)


class ProtectedGPG:
    """Own passphrase descriptors until expiry or one exact authorized use.

    The required trusted isolation check must reject unsupported host graphs,
    unisolated parents/children, and any private home reachable through ordinary
    mounts. This service is not exposed until that runtime boundary is proved.
    """

    def __init__(self, require_isolation: Callable[[GPGProposal, Path | None], None],
                 private_root: str, *, ttl_seconds: float = MAX_TTL_SECONDS):
        if not 0 < ttl_seconds <= MAX_TTL_SECONDS:
            raise ValueError('Invalid protected-action lifetime')
        self._require_isolation = require_isolation
        self._private_root = private_root
        if len(os.fsencode(private_root)) > 72:
            raise ValueError('Private GnuPG runtime path is too long for its Unix socket')
        self._ttl = ttl_seconds
        self._grants: dict[str, _Grant] = {}
        self._lock = threading.Lock()

    def _expire(self, grant_id: str) -> None:
        with self._lock:
            grant = self._grants.pop(grant_id, None)
        if grant is not None:
            grant.timer.cancel()
            os.close(grant.fd)

    def close(self) -> None:
        """Revoke all still-unused grants owned by this instance."""
        with self._lock:
            ids = list(self._grants)
        for grant_id in ids:
            self._expire(grant_id)

    def authorize(self, proposal: GPGProposal, passphrase: str, *, deadline: float | None = None) -> dict:
        """Accept masked approval for one proposal, returning metadata only."""
        if proposal.action not in ('encrypt', 'decrypt'):
            raise ProtectedGPGError('Unsupported protected action')
        if not isinstance(passphrase, str) or any(c in passphrase for c in '\r\n\x00'):
            raise ProtectedGPGError('Passphrase must be single-line UTF-8 text')
        try:
            data = passphrase.encode('utf-8')
        except UnicodeError:
            raise ProtectedGPGError('Passphrase must be single-line UTF-8 text') from None
        if not 1 <= len(data) <= MAX_PASSPHRASE_BYTES:
            raise ProtectedGPGError('Passphrase must be 1 to 16384 UTF-8 bytes')
        now = time.monotonic()
        deadline = now + self._ttl if deadline is None else min(now + self._ttl, deadline)
        if deadline <= now:
            raise ProtectedGPGError('GnuPG authorization expired before execution')
        self._require_isolation(proposal, None)
        if deadline <= time.monotonic():
            raise ProtectedGPGError('GnuPG authorization expired before execution')
        fd = os.memfd_create('assist-protected', os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        try:
            pending = memoryview(data + b'\n')
            while pending:
                pending = pending[os.write(fd, pending):]
            os.lseek(fd, 0, os.SEEK_SET)
            fcntl.fcntl(fd, fcntl.F_ADD_SEALS,
                        fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK
                        | fcntl.F_SEAL_SEAL)
            grant_id = uuid4().hex
            duration = deadline - time.monotonic()
            if duration <= 0:
                raise ProtectedGPGError('GnuPG authorization expired before execution')
            timer = threading.Timer(duration, self._expire, (grant_id,))
            timer.daemon = True
            with self._lock:
                old = [key for key, grant in self._grants.items()
                       if grant.proposal.thread_id == proposal.thread_id]
                self._grants[grant_id] = _Grant(proposal, fd, deadline, timer)
                try:
                    timer.start()
                except BaseException:
                    self._grants.pop(grant_id, None)
                    raise
            for key in old:
                self._expire(key)
            return {'grant_id': grant_id, 'expires_at': time.time() + duration}
        except BaseException:
            os.close(fd)
            raise

    def run(self, grant_id: str, proposal: GPGProposal) -> dict:
        """Consume exact approval and publish one output; never return plaintext."""
        self._require_isolation(proposal, None)
        with self._lock:
            grant = self._grants.get(grant_id)
            if (grant is None or grant.proposal != proposal
                    or time.monotonic() >= grant.deadline):
                raise ProtectedGPGError('No matching current GnuPG authorization')
            self._grants.pop(grant_id)
            grant.timer.cancel()
        try:
            return self._run(grant)
        except (OSError, ValueError, StopIteration, subprocess.SubprocessError):
            raise ProtectedGPGError('GnuPG did not publish an output file; authorization was consumed') from None
        finally:
            os.close(grant.fd)

    def _run(self, grant: _Grant) -> dict:
        proposal = grant.proposal
        root, scratch = _roots(proposal)
        input_parent = output_parent = input_fd = output_fd = None
        try:
            input_parent, input_name = _file_parent(root, scratch, proposal.input_path)
            output_parent, output_name = _file_parent(root, scratch, proposal.output_path, output=True)
            source = os.open(input_name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                             dir_fd=input_parent)
            try:
                before = os.fstat(source) if proposal.review is not None else None
                input_fd = _snapshot_input(source)
                after = os.fstat(source) if proposal.review is not None else None
                if proposal.review is not None:
                    workspace = os.fstat(root)
                    output = os.fstat(output_parent)
                    scratch_info = os.fstat(scratch) if scratch is not None else None
                    if ((workspace.st_dev, workspace.st_ino) != proposal.review.workspace
                            or ((scratch_info.st_dev, scratch_info.st_ino) if scratch_info is not None else None)
                            != proposal.review.scratch
                            or (output.st_dev, output.st_ino) != proposal.review.output_directory
                            or _file_identity(before) != proposal.review.input_file
                            or _file_identity(after) != proposal.review.input_file
                            or _digest(input_fd) != proposal.review.input_digest):
                        raise ProtectedGPGError('Reviewed GnuPG input or workspace changed; review again')
            finally:
                os.close(source)
            try:
                os.stat(output_name, dir_fd=output_parent, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise ProtectedGPGError('GnuPG output already exists; choose another path')
            # An unnamed inode cannot be swapped by a workspace writer. Linking
            # it at the end is atomic and refuses an existing destination.
            output_fd = os.open('.', os.O_TMPFILE | os.O_RDWR, 0o600, dir_fd=output_parent)
            with tempfile.TemporaryDirectory(prefix='gpg-', dir=self._private_root) as temporary:
                home = Path(temporary)
                self._require_isolation(proposal, home)
                agent_pidfd = None
                try:
                    agent_pidfd = _private_agent(home)
                    self._require_isolation(proposal, agent_pidfd.socket_path.parent)
                    remaining = min(30, grant.deadline - time.monotonic())
                    if remaining <= 0:
                        raise ProtectedGPGError('GnuPG authorization expired before execution')
                    command = ['/usr/bin/timeout', '--kill-after=1s', str(remaining),
                               '/usr/bin/prlimit', f'--fsize={MAX_OUTPUT_BYTES}', '--cpu=30', '--core=0',
                               '--', '/usr/bin/gpg', '--no-options', '--homedir', str(home),
                               '--batch', '--yes', '--no-tty', '--no-autostart',
                               '--pinentry-mode', 'loopback', '--no-symkey-cache',
                               '--passphrase-fd', str(grant.fd), '--output', f'/proc/self/fd/{output_fd}',
                               '--symmetric' if proposal.action == 'encrypt' else '--decrypt',
                               '--', f'/proc/self/fd/{input_fd}']
                    process = subprocess.Popen(command, pass_fds=(grant.fd, input_fd, output_fd),
                                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                               stderr=subprocess.DEVNULL, start_new_session=True,
                                               env={'PATH': '/usr/bin:/bin', 'HOME': str(home),
                                                    'GNUPGHOME': str(home), 'XDG_RUNTIME_DIR': str(home)})
                    try:
                        returncode = process.wait(timeout=remaining + 2)
                    except BaseException:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait(timeout=2)
                        raise
                    if returncode != 0:
                        raise ProtectedGPGError('GnuPG did not publish an output file; authorization was consumed')
                    if time.monotonic() >= grant.deadline:
                        raise ProtectedGPGError('GnuPG authorization expired; no output was published')
                finally:
                    _stop_agent(home, agent_pidfd)
            self._require_isolation(proposal, None)
            if time.monotonic() >= grant.deadline:
                raise ProtectedGPGError('GnuPG authorization expired; no output was published')
            os.fsync(output_fd)
            size = os.fstat(output_fd).st_size
            if time.monotonic() >= grant.deadline:
                raise ProtectedGPGError('GnuPG authorization expired; no output was published')
            os.link(f'/proc/self/fd/{output_fd}', output_name,
                    dst_dir_fd=output_parent, follow_symlinks=True)
            return {'status': 'success', 'output_path': proposal.output_path, 'bytes': size}
        finally:
            for fd in (output_fd, input_fd, output_parent, input_parent, scratch, root):
                if fd is not None:
                    os.close(fd)
