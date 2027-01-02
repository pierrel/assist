"""Invocation-time eligibility for the managed Deep main-thread tools."""
import os
from pathlib import Path

from assist.protected_gpg import ProtectedGPGError
from assist.protected_gpg_approval import proposal_tools
from assist.protected_gpg_isolation import ManagedGPGIsolation
from assist.sandbox import DockerSandboxBackend


def managed_startup_type():
    """Require the current managed startup contract; older embedders fail closed."""
    try:
        import assist.sandbox_startup as startup
    except ImportError:
        raise ProtectedGPGError('Protected GnuPG is unavailable in this execution') from None
    source = getattr(startup, '__file__', None)
    if not source or Path(source).resolve().parent != Path(__file__).resolve().parent:
        raise ProtectedGPGError('Protected GnuPG is unavailable in this execution')
    return startup.StartingSandbox


def managed_proposal_tools(approvals, owner, root, thread_id, workspace, backend):
    """Bind authority without waiting for Docker while building the graph.

    This binding belongs only to the reviewed managed-only web composition.
    At actual invocation, resolve its known startup wrapper and verify the exact
    live parent generation. No model argument selects a backend or host route.
    """
    try:
        starting_type = managed_startup_type()
    except ProtectedGPGError:
        return ()
    if (not isinstance(backend, (DockerSandboxBackend, starting_type))
            or os.path.realpath(workspace) != os.path.join(os.path.realpath(root), thread_id, 'domain')):
        return ()

    def stage(proposal, home):
        managed_startup_type()
        resolved = backend.wait() if isinstance(backend, starting_type) else backend
        if not isinstance(resolved, DockerSandboxBackend):
            raise ProtectedGPGError('Protected GnuPG requires isolated managed tools')
        ManagedGPGIsolation(resolved, root, thread_id)(proposal, home)

    return proposal_tools(approvals, owner, thread_id, workspace, stage_isolation=stage,
                          scratch=os.path.join(os.path.realpath(root), thread_id, 'tmp'))
