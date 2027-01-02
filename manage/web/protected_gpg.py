"""Managed Deep web composition for fixed, private GnuPG approvals."""
from contextlib import contextmanager
import asyncio
import json
import os
from pathlib import Path
import stat
from fastapi import Request

from assist.protected_gpg import ProtectedGPG, ProtectedGPGError
from assist.protected_gpg_approval import GPGApprovals
from assist.protected_gpg_isolation import BetweenTurnGPGIsolation
from assist.protected_gpg_tools import managed_proposal_tools, managed_startup_type

SERVICE = None


def owner_identity():
    """Bind review to the current authenticated account, including token rotation."""
    from manage.web.approval_tokens import review_token
    return review_token('protected-gpg-owner', [])


def previews(thread_id):
    return SERVICE.previews(owner_identity(), thread_id) if SERVICE is not None else []


def _private_directory(path):
    if not any(line.split()[1:3] == ['/dev/shm', 'tmpfs']
               for line in Path('/proc/mounts').read_text().splitlines()):
        raise ProtectedGPGError('Protected GnuPG private memory storage is unavailable')
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o700):
        raise ProtectedGPGError('Protected GnuPG private memory storage is unavailable')


def install(app):
    """Install only for the reviewed managed Deep web startup contract.

    Older host-capable compositions retain their ordinary functionality and
    receive no protected tools, skill, or credential endpoint. Graph creation
    never waits for the current Docker startup future.
    """
    global SERVICE
    try:
        managed_startup_type()
    except ProtectedGPGError:
        return
    if not os.environ.get('ASSIST_PHONE_API_TOKEN'):
        return
    from assist.thread_engine import read_thread_engine
    from assist.thread_manager import set_protected_gpg_tool_factory
    from manage.web import phone_api, state, threads
    from manage.web.protected_gpg_routes import approval_router

    private = Path('/dev/shm') / f'assist-protected-gpg-{os.getuid()}'
    between = BetweenTurnGPGIsolation(None, state.MANAGER.root_dir, managed_startup_type)

    def isolated(proposal, home):
        if (proposal.scratch is None
                or read_thread_engine(state.MANAGER.thread_dir(proposal.thread_id)).name != 'deepagents'):
            raise ProtectedGPGError('Protected GnuPG is unavailable for this execution')
        between(proposal, home)

    @contextmanager
    def lifecycle(proposal):
        with between.lifecycle(proposal):
            isolated(proposal, None)
            try:
                _private_directory(private)
            except OSError:
                raise ProtectedGPGError('Protected GnuPG private memory storage is unavailable') from None
            yield

    def no_unbound_stage(*_):
        raise ProtectedGPGError('Protected GnuPG requires its owning managed tool')

    SERVICE = GPGApprovals(ProtectedGPG(isolated, str(private)), no_unbound_stage, lifecycle)

    def factory(thread_id, workspace, backend):
        if (not os.environ.get('ASSIST_PHONE_API_TOKEN')
                or read_thread_engine(state.MANAGER.thread_dir(thread_id)).name != 'deepagents'):
            return ()
        return managed_proposal_tools(SERVICE, owner_identity(), state.MANAGER.root_dir,
                                      thread_id, workspace, backend)

    def authenticate(request: Request):
        phone_api._authenticate(request)
        phone_api._thread_dir(request.path_params['thread_id'])
        return owner_identity()

    def continue_sync(thread_id, result):
        message = ('The approved protected GnuPG action completed: '
                   + json.dumps(result, ensure_ascii=False)
                   + ". Continue the user's task from this artifact; do not repeat the protected operation.")
        with threads._RUN_ADMISSION_LOCK:
            run = threads._create_run(thread_id, message, origin='protected-gpg')
        threads._RESUME_SCHEDULER.submit(run.id, thread_id, user_priority=True)

    async def continuation(thread_id, result):
        await asyncio.to_thread(continue_sync, thread_id, result)

    set_protected_gpg_tool_factory(factory)
    app.include_router(approval_router(SERVICE, authenticate, continuation),
                       prefix=phone_api.PHONE_API_PREFIX)
