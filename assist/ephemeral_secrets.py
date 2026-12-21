"""Bounded thread-local tmpfs entry, with deletion owned by the user timer manager."""
from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import hashlib
import os
from pathlib import Path
import stat
import subprocess
import time
from uuid import uuid4

TTL_SECONDS = 300
MAX_BYTES = 16 * 1024
MAX_FILES = 16


def path_for_thread(thread_dir: str) -> Path:
    """Compute a host path; this does not create a file or directory."""
    return (Path('/dev/shm') / f'assist-secrets-{os.getuid()}'
            / hashlib.sha256(os.path.abspath(thread_dir).encode()).hexdigest())


def directory(thread_dir: str) -> Path:
    """Return this thread's private tmpfs directory, never a disk fallback."""
    # /dev/shm is the Linux shared-memory mount, outside thread backups and Git.
    if not any(line.split()[1:3] == ['/dev/shm', 'tmpfs']
               for line in Path('/proc/mounts').read_text().splitlines()):
        raise OSError('Secret tmpfs is unavailable')
    target = path_for_thread(thread_dir)
    root = target.parent
    for path in (root, target):
        try:
            path.mkdir(mode=0o700)
        except FileExistsError:
            pass
        info = path.lstat()
        if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) != 0o700):
            raise OSError('Secret directory is not private')
    return target


def _arm_expiry(path: Path, expires_at: float) -> None:
    """Arm an independent timer before any plaintext is written."""
    from assist.sandbox_expiry import _environment
    deadline = datetime.fromtimestamp(expires_at, timezone.utc)
    subprocess.run(
        ['systemd-run', '--user', '--quiet', '--collect',
         '--unit=assist-secret-' + path.name,
         '--on-calendar=' + deadline.strftime('%Y-%m-%d %H:%M:%S.%f UTC'),
         '--timer-property=AccuracySec=1us', '--timer-property=RemainAfterElapse=no', '/usr/bin/rm', '-f', '--', str(path)],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, check=True, timeout=5, env=_environment())


def put(thread_dir: str, value: str) -> dict:
    """Store text without logging it; return only its virtual path and expiry."""
    data = value.encode('utf-8')
    if not 1 <= len(data) <= MAX_BYTES:
        raise ValueError('Secret must be 1 to 16384 UTF-8 bytes')
    target = directory(thread_dir)
    lock = os.open(target, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if len(os.listdir(lock)) >= MAX_FILES:
            raise ValueError('Temporary secret directory is full; wait for expiry')
        name = uuid4().hex
        path = target / name
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=lock)
        try:
            with os.fdopen(fd, 'wb') as output:
                # If the timer fires while we stall, subsequent fd writes go
                # to the unlinked inode and cannot recreate its pathname.
                expires_at = time.time() + TTL_SECONDS
                _arm_expiry(path, expires_at)
                output.write(data)
            if time.time() >= expires_at or not path.exists():
                raise ValueError('Secret expired before entry completed; enter it again')
            return {'path': '/secrets/' + name, 'expires_at': expires_at}
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    finally:
        os.close(lock)
