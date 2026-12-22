import os
import tempfile

from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from deepagents.backends.protocol import (
    BackendProtocol,
    EditResult,
    FileUploadResponse,
    WriteResult,
)


class _ReferencesNormalizingBackend(FilesystemBackend):
    """FilesystemBackend that strips a leading ``references/`` (or
    ``/references/``) from incoming paths before resolution.

    The research agent's backend is rooted at ``<working_dir>/references``;
    if the agent then writes to ``references/foo.org`` (because its prompt
    or the caller's task description still mentions the directory name),
    ``virtual_mode=True`` resolution would produce a NESTED
    ``<working_dir>/references/references/foo.org`` instead of the
    intended ``<working_dir>/references/foo.org``.

    Stripping the prefix here keeps the file in the right place even when
    Qwen3.6 slips and prefixes its own paths.  This is purely a
    convenience layer — the actual confinement still comes from
    ``virtual_mode=True``'s ``..`` blocking, not from this normalization.
    """

    def _normalize(self, path):
        if not path:
            return path
        for prefix in ("/references/", "references/"):
            if path.startswith(prefix):
                stripped = path[len(prefix):]
                return "/" + stripped if path.startswith("/") else stripped
        return path

    def read(self, file_path, *args, **kwargs):
        return super().read(self._normalize(file_path), *args, **kwargs)

    def write(self, file_path, *args, **kwargs):
        return super().write(self._normalize(file_path), *args, **kwargs)

    def edit(self, file_path, *args, **kwargs):
        return super().edit(self._normalize(file_path), *args, **kwargs)

    # Override ls / grep / glob (the protocol's current API) — NOT
    # ls_info / grep_raw / glob_info, which deepagents marks deprecated
    # for v0.7 removal.  The framework calls the new names; overriding
    # only the deprecated ones leaves ``_normalize`` as dead code (see
    # the parallel comment in DockerSandboxBackend).

    def ls(self, path, *args, **kwargs):
        return super().ls(self._normalize(path), *args, **kwargs)

    def grep(self, pattern, path=None, glob=None):
        return super().grep(pattern, self._normalize(path), glob)

    def glob(self, pattern, path="/", *args, **kwargs):
        return super().glob(pattern, self._normalize(path), *args, **kwargs)


class _EmptyFileRecoveryFilesystemBackend(FilesystemBackend):
    """Filesystem backend that can initialize a real zero-byte file once."""

    def _write_path(self, file_path: str) -> str:
        return file_path

    def write(self, file_path: str, content: str) -> WriteResult:
        path = self._write_path(file_path)
        result = super().write(path, content)
        if not (result.error and " because it already exists" in result.error):
            return result
        # DeepAgents' memory prompt correctly treats an empty file as no saved
        # memory, but write_file refuses that existing zero-byte source. An
        # empty-string edit succeeds only for an actually empty regular file
        # and retains no-clobber behavior for every other case.
        recovered = super().edit(path, "", content)
        if recovered.error:
            return result
        return WriteResult(path=file_path)


class _UserWorkspaceAliasBackend(_EmptyFileRecoveryFilesystemBackend):
    """Expose the default workspace through the user-owned ``/user`` alias."""

    @staticmethod
    def _normalize(path):
        if path == "/user":
            return "/"
        if path and path.startswith("/user/"):
            return path[len("/user"):]
        return path

    def read(self, file_path, *args, **kwargs):
        return super().read(self._normalize(file_path), *args, **kwargs)

    def _write_path(self, file_path: str) -> str:
        return self._normalize(file_path)

    def edit(self, file_path, *args, **kwargs):
        return super().edit(self._normalize(file_path), *args, **kwargs)

    def ls(self, path, *args, **kwargs):
        return super().ls(self._normalize(path), *args, **kwargs)

    def grep(self, pattern, path=None, glob=None):
        return super().grep(pattern, self._normalize(path), glob)

    def glob(self, pattern, path="/", *args, **kwargs):
        return super().glob(pattern, self._normalize(path), *args, **kwargs)

STATEFUL_PATHS = [
    "/question.txt",
    "question.txt",
    "/dev_notes.txt",
    "dev_notes.txt",
    "/large_tool_results/",
    "large_tool_results/",
    "large_tool_results",
    # deepagents 0.6.1's SummarizationMiddleware offloads the pre-
    # summarization conversation history here as a per-thread file so
    # the agent can read_file it back if a summary is too thin.  Without
    # this routing the offload lands in the user's git-tracked workspace
    # (the default backend root) — wrong layer.  Mirror large_tool_results/
    # routing so it's thread-local + ephemeral.
    "/conversation_history/",
    "conversation_history/",
    "conversation_history",
]

SKILLS_ROUTE = "/skills/"
SKILLS_DIR = os.path.join(os.path.dirname(__file__), "skills")
MAIN_SKILLS_ROUTE = "/main-skills/"
MAIN_SKILLS_DIR = os.path.join(os.path.dirname(__file__), "main_skills")
MAIN_GUIDANCE_SKILLS_ROUTE = "/main-guidance-skills/"
MAIN_GUIDANCE_SKILLS_DIR = os.path.join(
    os.path.dirname(__file__), "main_guidance_skills")
CALLER_SKILLS_ROUTE = "/caller-skills/"
CALLER_SKILLS_DIR = os.path.join(os.path.dirname(__file__), "caller_skills")
DISPATCH_SKILLS_ROUTE = "/dispatch-skills/"
DISPATCH_SKILLS_DIR = os.path.join(os.path.dirname(__file__), "dispatch_skills")


class ReadOnlyFilesystemBackend(FilesystemBackend):
    """Package files exposed to agents for reading, never mutation."""

    def write(self, file_path: str, content: str) -> WriteResult:
        return WriteResult(error="This filesystem is read-only.", path=file_path)

    def edit(self, file_path: str, old_string: str, new_string: str,
             replace_all: bool = False) -> EditResult:
        return EditResult(error="This filesystem is read-only.", path=file_path)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=path, error="permission_denied")
                for path, _content in files]


class BundledSkillsBackend(ReadOnlyFilesystemBackend):
    """Read-only backend marking an Assist-owned packaged skill route."""


class LegacySkillsBackend(ReadOnlyFilesystemBackend):
    """Read-only backend marking the unchanged inbound-SMS skill route."""


def create_skills_backend(root_dir: str) -> BackendProtocol:
    """Return a read-only backend for a skill tree."""
    return ReadOnlyFilesystemBackend(root_dir=root_dir, virtual_mode=True)


def create_legacy_skills_backend(root_dir: str) -> BackendProtocol:
    """Return the pre-progressive-disclosure triage skill backend."""
    return LegacySkillsBackend(root_dir=root_dir, virtual_mode=True)


def create_bundled_skills_backend(root_dir: str) -> BackendProtocol:
    """Return a read-only backend marked as an Assist-owned skill tree."""
    return BundledSkillsBackend(root_dir=root_dir, virtual_mode=True)

# Domain skills live in the cloned repo at <working_dir>/.claude/skills/ — the
# agentskills.io open-standard path that Claude Code and the Agent SDK also read
# (same bytes, no shim).  This is a SOURCE PATH for the skills middleware, NOT a
# composite route: it is intentionally absent from `routes()` so it falls
# through to the *default* backend (= the working_dir) and is reachable in both
# local and sandbox modes without any per-feature route.  Do NOT register it as
# a route — that would shadow the working_dir default backend and the feature
# would silently go dark.  See docs/2026-06-06-in-repo-domain-skills.org.
DOMAIN_SKILLS_PATH = "/.claude/skills/"


def routes(stateful_paths: list[str]) -> dict:
    routes = {path: StateBackend() for path in stateful_paths}
    routes[SKILLS_ROUTE] = create_bundled_skills_backend(SKILLS_DIR)
    return routes


def create_composite_backend(fs_root: str | None = None,
                             stateful_paths: list[str] | None = None,
                             extra_routes: dict[str, BackendProtocol] | None = None,
                             default_backend: BackendProtocol | None = None,
                             ) -> CompositeBackend:
    """Compose a backend.  ``default_backend``, if given, becomes the
    composite's default (the target for every non-routed path) instead of a
    ``FilesystemBackend`` rooted at ``fs_root`` — letting an embedder supply
    a custom default backend while still getting the standard
    ``stateful_paths`` -> ``StateBackend`` routing and any ``extra_routes``.
    When ``default_backend`` is given, ``fs_root`` is ignored."""
    if default_backend is None and not fs_root:
        fs_root = tempfile.mkdtemp()
    if stateful_paths is None:
        stateful_paths = []
    merged_routes = routes(stateful_paths)
    if extra_routes:
        merged_routes.update(extra_routes)
    return CompositeBackend(
        default=(default_backend if default_backend is not None
                 else _UserWorkspaceAliasBackend(
                     root_dir=fs_root, virtual_mode=True)),
        routes=merged_routes
    )


def create_sandbox_composite_backend(sandbox_backend: BackendProtocol,
                                     stateful_paths: list[str] | None = None,
                                     extra_routes: dict[str, BackendProtocol] | None = None,
                                     ) -> CompositeBackend:
    """Create a composite backend that routes to a sandbox for default operations.

    Ephemeral paths (question.txt, large_tool_results/) go to StateBackend,
    everything else goes to the sandbox backend.  ``extra_routes`` lets
    an embedder (e.g. emacsos-server) inject additional virtual-path
    routes, typically to register a skills directory at a path not
    rooted under the assist repo.
    """
    if stateful_paths is None:
        stateful_paths = STATEFUL_PATHS

    merged_routes = routes(stateful_paths)
    if extra_routes:
        merged_routes.update(extra_routes)
    return CompositeBackend(
        default=sandbox_backend,
        routes=merged_routes
    )


def create_references_backend(working_dir: str,
                              extra_routes: dict[str, BackendProtocol] | None = None) -> CompositeBackend:
    """Create a composite backend rooted at ``<working_dir>/references/``.

    Research report files default to one workspace directory. Explicit
    ``extra_routes`` retain shared caller-owned mounts such as /secrets. The same
    ``STATEFUL_PATHS`` routing applies — ``question.txt`` etc. still go
    to ``StateBackend`` (ephemeral, never hits disk).

    Uses ``_ReferencesNormalizingBackend`` so paths like
    ``references/foo.org`` (which would otherwise nest under the already-
    references-rooted backend) get the leading ``references/`` stripped.

    Construction must NOT create ``references/`` on disk.
    ``ThreadManager.new()`` instantiates a ``Thread`` with
    ``sandbox_backend=None`` synchronously inside ``POST /threads*``, and
    ``Thread`` builds the research sub-agent eagerly via
    ``create_research_agent`` → ``create_references_backend``.  If we
    eagerly mkdir ``references/`` here, the workspace is no longer empty
    when the background ``_initialize_thread`` later constructs
    ``DomainManager`` — its ``is_empty`` check then short-circuits the
    git clone, leaving the thread without a ``.git/`` and breaking the
    post-run sync (prod incident 2026-05-04, thread 20260504091127-
    183e8f35).  ``ReferencesCleanupRunnable._ensure_dir`` mkdirs at
    invoke time; that is the right moment.
    """
    references_root = os.path.join(working_dir, "references")
    return CompositeBackend(
        default=_ReferencesNormalizingBackend(
            root_dir=references_root, virtual_mode=True,
        ),
        routes={**routes(STATEFUL_PATHS), **(extra_routes or {})},
    )
