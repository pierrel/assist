"""Anchored workspace opens and range responses owning one regular file."""
import os
from pathlib import Path

from fastapi.responses import FileResponse


def open_workspace_file(root_fd: int, relative: str) -> int:
    """Open beneath an owned directory without following path-component links.

    Callers may first resolve safe internal aliases to a relative canonical
    name. That name is a hint, never authority: this walk opens every component
    beneath ROOT_FD. Nonblocking leaf opens allow regular-file validation.
    """
    parts = Path(relative).parts
    if (not parts or Path(relative).is_absolute()
            or any(part in {'', '.', '..'} for part in parts)):
        raise OSError('invalid workspace path')
    directory_fd = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                              dir_fd=directory_fd)
            os.close(directory_fd)
            directory_fd = next_fd
        return os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                       dir_fd=directory_fd)
    finally:
        os.close(directory_fd)


class PinnedFileResponse(FileResponse):
    """Preserve FileResponse range semantics while retaining the checked inode."""

    def __init__(self, file, **kwargs):
        self._owned_file = os.fdopen(os.dup(file.fileno()), 'rb')
        try:
            super().__init__(f'/proc/self/fd/{self._owned_file.fileno()}',
                             stat_result=os.fstat(self._owned_file.fileno()), **kwargs)
        except BaseException:
            self._owned_file.close()
            raise

    async def __call__(self, scope, receive, send):
        # Keep all opens inside this response's lifetime, rather than passing
        # a descriptor pathname to a server for deferred zero-copy delivery.
        scope = {**scope, 'extensions': {
            key: value for key, value in scope.get('extensions', {}).items()
            if key != 'http.response.pathsend'}}
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._owned_file.close()
