"""The queued Deep turn's pending Docker backend and pre-model inputs."""
from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager

from deepagents.backends.protocol import (
    BackendProtocol,
    EditResult,
    ExecuteResponse,
    FileDownloadResponse,
    FileInfo,
    FileUploadResponse,
    GlobResult,
    GrepResult,
    LsResult,
    ReadResult,
    SandboxBackendProtocol,
    WriteResult,
)

from assist.backends import DOMAIN_SKILLS_PATH
from assist.sandbox import DockerSandboxBackend


class SandboxStartupError(RuntimeError):
    """Startup failed. Keep the exact container if its stop is unconfirmed."""

    def __init__(self, *, generation: object | None = None) -> None:
        self.generation = generation
        super().__init__("The sandbox is unavailable for this turn.")


class StartingSandbox(SandboxBackendProtocol):
    """Keep Docker's tool surface while one worker prepares the actual backend.

    The protocol's async methods run their synchronous twins in a worker.
    Delegate whole operations so path translation, mounts, command limits and
    error handling all belong to the backend that actually started.
    """

    work_dir = "/workspace"
    native_agent_dir = True

    def __init__(self, ready: Future[DockerSandboxBackend], prompt_files: PromptFiles) -> None:
        self.ready = ready
        self.prompt_files = prompt_files

    def wait(self) -> DockerSandboxBackend:
        backend = self.ready.result()
        # A superseded approval can run two graph invocations in one turn.
        # Once tools can mutate files, further prompt reads must see them.
        self.prompt_files.live = backend
        return backend

    @property
    def id(self) -> str:
        return self.wait().id

    def execute(self, command: str) -> ExecuteResponse:
        return self.wait().execute(command)

    def execute_host_command(self, argv: list[str]) -> ExecuteResponse:
        return self.wait().execute_host_command(argv)

    def ls(self, path: str) -> LsResult:
        return self.wait().ls(path)

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        return self.wait().read(file_path, offset, limit)

    def write(self, file_path: str, content: str) -> WriteResult:
        return self.wait().write(file_path, content)

    def edit(self, file_path: str, old_string: str, new_string: str,
             replace_all: bool = False) -> EditResult:
        return self.wait().edit(file_path, old_string, new_string, replace_all)

    def grep(self, pattern: str, path: str | None = None, glob: str | None = None) -> GrepResult:
        return self.wait().grep(pattern, path, glob)

    def glob(self, pattern: str, path: str = "/") -> GlobResult:
        return self.wait().glob(pattern, path)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return self.wait().upload_files(files)

    def download_files(self, paths: list[str], *,
                       max_bytes: int | None = None) -> list[FileDownloadResponse]:
        return self.wait().download_files(paths, max_bytes=max_bytes)


@contextmanager
def _directory(name: str, parent: int | None = None) -> Iterator[int]:
    fd = os.open(name, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


class PromptFiles(BackendProtocol):
    """Fixed inputs for memory and catalog discovery only, never agent tools.

    Snapshot after prior-writer exclusion. Unusual layouts or a large catalog
    use the ordinary Docker path instead of changing what the prompt contains.
    """

    def __init__(self, work_dir: str, agent_dir: str) -> None:
        self.live: DockerSandboxBackend | None = None
        self.files: dict[str, FileDownloadResponse] = {}
        self.entries: list[FileInfo] = []
        self.remaining = 4 * 1024 * 1024
        with _directory(work_dir) as workspace, _directory(agent_dir) as agent:
            if os.fstat(workspace).st_uid != os.geteuid():
                raise ValueError("workspace has a different execution user")
            self._read(workspace, "AGENTS.md", "/workspace/AGENTS.md")
            self._read(agent, "memory.md", "/agent/memory.md")
            try:
                with (_directory(".claude", workspace) as dot,
                      _directory("skills", dot) as skills, os.scandir(skills) as entries):
                    for index, entry in enumerate(entries):
                        if index >= 256:
                            raise ValueError("large skill catalog")
                        if entry.is_dir(follow_symlinks=False):
                            if "\\" in entry.name:
                                raise ValueError("nonportable skill name")
                            path = "/workspace" + DOMAIN_SKILLS_PATH + entry.name
                            with _directory(entry.name, skills) as directory:
                                self._read(directory, "SKILL.md", path + "/SKILL.md")
                            self.entries.append({"path": path, "is_dir": True})
            except FileNotFoundError:
                if self.entries:
                    raise

    def _read(self, directory: int, name: str, path: str) -> None:
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory)
        except FileNotFoundError:
            self.files[path] = FileDownloadResponse(path=path, error="file_not_found")
            return
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or info.st_size > self.remaining):
                raise ValueError("not a bounded independent file")
            data = stream.read(self.remaining + 1)
            self.remaining -= len(data)
            if self.remaining < 0:
                raise ValueError("large prompt inputs")
            self.files[path] = FileDownloadResponse(path=path, content=data)

    def ls(self, path: str) -> LsResult:
        if self.live is not None:
            return self.live.ls(path)
        if path != DOMAIN_SKILLS_PATH:
            raise ValueError("unexpected prompt directory")
        return LsResult(entries=self.entries)

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        if self.live is not None:
            return self.live.download_files(paths)
        return [self.files[path] for path in paths]
