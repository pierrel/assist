"""Verify the existing managed Docker boundary before protected GPG use."""
from __future__ import annotations

import os
from pathlib import Path
from contextlib import ExitStack, contextmanager

from assist.protected_gpg import GPGProposal, ProtectedGPGError


def _outside_mounts(path: Path, mounts: list[dict]) -> bool:
    resolved = path.resolve()
    for mount in mounts:
        source = mount.get('Source')
        if not source:
            continue
        root = Path(source).resolve()
        if resolved == root or root in resolved.parents or resolved in root.parents:
            return False
    return True


def _restricted_namespace(attrs: dict) -> bool:
    config = attrs.get('HostConfig', {})
    if (config.get('Privileged') or config.get('CapAdd')
            or config.get('PidMode', '') not in ('', 'private')
            or config.get('IpcMode', '') not in ('', 'private', 'shareable')
            or config.get('NetworkMode') == 'host'):
        return False
    for mount in attrs.get('Mounts', []):
        source = Path(mount.get('Source', '/')).resolve()
        # Host proc permits descriptor inspection; runtime sockets can create
        # another container with arbitrary host mounts. Neither is ordinary I/O.
        if (source == Path('/') or source == Path('/proc')
                or Path('/proc') in source.parents
                or source.name in ('docker.sock', 'containerd.sock')
                or source in (Path('/run'), Path('/var/run'))):
            return False
    return True


class BetweenTurnGPGIsolation:
    """Hold existing lifecycle fences while no owning turn remains alive.

    The installer must provide a service-wide managed-graph check: this class
    cannot establish that host tools are absent by inspecting Docker alone.
    It is deliberately unusable without that trusted composition contract.
    """

    def __init__(self, client, threads_root: str, require_managed_service):
        self.client = client
        self.root = os.path.realpath(threads_root)
        self.require_managed_service = require_managed_service

    def __call__(self, proposal: GPGProposal, private_home: Path | None):
        from docker.errors import DockerException
        from assist.browser import authority
        from assist.sandbox_manager import SandboxManager

        denied = 'Protected GnuPG requires isolated managed tools after turn teardown'
        self.require_managed_service()
        workspace = os.path.join(self.root, proposal.thread_id, 'domain')
        scratch = os.path.join(self.root, proposal.thread_id, 'tmp')
        if (os.path.realpath(proposal.workspace) != workspace
                or proposal.scratch is not None and os.path.realpath(proposal.scratch) != scratch):
            raise ProtectedGPGError(denied)
        try:
            with authority.fence(self.root, proposal.thread_id, timeout=1) as state:
                if not state.covered or state.lease is not None:
                    raise ProtectedGPGError(denied)
            if SandboxManager.current_container(workspace) is not None:
                raise ProtectedGPGError(denied)
            client = self.client if self.client is not None else SandboxManager._get_docker_client()
            for generation in client.containers.list(
                    all=True, filters={'label': 'assist.sandbox=true'}):
                generation.reload()
                if not _restricted_namespace(generation.attrs):
                    raise ProtectedGPGError(denied)
                if not _outside_mounts(Path(workspace), generation.attrs.get('Mounts', [])):
                    raise ProtectedGPGError(denied)
                if proposal.scratch is not None and not _outside_mounts(
                        Path(scratch), generation.attrs.get('Mounts', [])):
                    raise ProtectedGPGError(denied)
                if private_home is not None and not _outside_mounts(
                        private_home, generation.attrs.get('Mounts', [])):
                    raise ProtectedGPGError('Private GnuPG state overlaps an ordinary mount')
        except (DockerException, OSError, RuntimeError):
            raise ProtectedGPGError(denied) from None

    @contextmanager
    def lifecycle(self, proposal: GPGProposal):
        from assist.browser import authority
        from assist.git_sync import GitSyncError, _workspace_lock
        # Same order as ordinary Git lifecycle. The short authority fence is
        # nested only by __call__; continuation runs after both locks release.
        directory = os.path.join(self.root, proposal.thread_id)
        with ExitStack() as stack:
            try:
                stack.enter_context(_workspace_lock(directory))
                stack.enter_context(authority.generation_fence(
                    self.root, proposal.thread_id, timeout=1))
                self(proposal, None)
            except (GitSyncError, OSError, RuntimeError):
                raise ProtectedGPGError(
                    'GnuPG did not start because workspace admission was unavailable; review again') from None
            yield


class ManagedGPGIsolation:
    """Bind protected actions to one existing parent-owned sandbox generation.

    Children must share that generation; a host graph or unrelated container
    cannot gain access by supplying a thread ID or a native-path flag.
    """

    def __init__(self, backend, threads_root: str, thread_id: str):
        self.backend = backend
        self.root = os.path.realpath(threads_root)
        self.thread_id = thread_id
        self.workspace = os.path.join(self.root, thread_id, 'domain')

    def __call__(self, proposal: GPGProposal, private_home: Path | None) -> None:
        from docker.errors import DockerException
        from assist.browser import authority
        from assist.sandbox import DockerSandboxBackend
        from assist.sandbox_manager import SandboxManager

        denied = 'Protected GnuPG requires the isolated owning execution'
        if (not isinstance(self.backend, DockerSandboxBackend)
                or proposal.thread_id != self.thread_id
                or os.path.realpath(proposal.workspace) != self.workspace
                or proposal.scratch is not None
                and os.path.realpath(proposal.scratch) != os.path.join(self.root, self.thread_id, 'tmp')):
            raise ProtectedGPGError(denied)
        container = self.backend.container
        owner = SandboxManager._generation_owners.get(container.id)
        if (SandboxManager.current_container(self.workspace) is not container
                or owner is None or os.path.realpath(owner[0]) != self.root
                or owner[1] != self.thread_id):
            raise ProtectedGPGError(denied)
        try:
            with authority.fence(self.root, self.thread_id, timeout=1) as state:
                if (not state.covered or state.lease is None
                        or state.lease['owner_run_id'] != owner[2]
                        or container.id not in state.lease['generations']):
                    raise ProtectedGPGError(denied)
            container.reload()
            attrs = container.attrs
            if proposal.scratch is not None and not any(
                    mount.get('Destination') == '/tmp' and mount.get('RW')
                    and os.path.realpath(mount.get('Source', '')) == os.path.realpath(proposal.scratch)
                    for mount in attrs.get('Mounts', [])):
                raise ProtectedGPGError('Protected GnuPG requires its existing thread /tmp mount')
            config = attrs.get('HostConfig', {})
            status = attrs.get('State', {})
            if (not status.get('Running') or status.get('Paused')
                    or config.get('Privileged') or config.get('CapAdd')
                    or config.get('PidMode', '') not in ('', 'private')
                    or config.get('IpcMode', '') not in ('', 'private', 'shareable')
                    or config.get('NetworkMode') == 'host'
                    or any(m.get('Source') in ('/var/run/docker.sock', '/run/docker.sock')
                           for m in attrs.get('Mounts', []))):
                raise ProtectedGPGError(denied)
            if private_home is not None:
                # Include retained managed generations, not only the active
                # parent's mounts. This read does not create or stop containers.
                generations = container.client.containers.list(
                    all=True, filters={'label': 'assist.sandbox=true'})
                for generation in generations:
                    generation.reload()
                    if not _outside_mounts(private_home, generation.attrs.get('Mounts', [])):
                        raise ProtectedGPGError('Private GnuPG state overlaps an ordinary mount')
        except (DockerException, OSError, RuntimeError):
            raise ProtectedGPGError(denied) from None
