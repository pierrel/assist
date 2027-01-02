"""Authenticated private approval routes, installed only by managed composition."""
import asyncio
import time
import anyio

from fastapi import APIRouter, Depends, HTTPException, Request

from assist.protected_gpg import ProtectedGPGError
from manage.web.protected_gpg_body import read_passphrase
from manage.web.drain import RUN_GATE

PRIVATE_BODY_SECONDS = 30


def approval_router(approvals, authenticate, continue_result):
    """Require auth before private body input; continuation gets metadata only.

    Authentication returns the current user's stable opaque identity. The
    installer must also enforce visible-thread access in that dependency.
    No generic approval body or durable approval store receives credentials.
    The synchronous continuation admits metadata in the same drained worker as
    execution, so request cancellation cannot separate the two effects.
    """
    router = APIRouter()

    @router.post('/threads/{thread_id}/protected-gpg/{token}/approve')
    async def approve(thread_id: str, token: str, request: Request,
                      owner=Depends(authenticate)):
        try:
            card = await anyio.to_thread.run_sync(approvals.preview, owner, thread_id, token)
            async with asyncio.timeout(min(PRIVATE_BODY_SECONDS,
                                           max(0, card['expires_at'] - time.time()))):
                passphrase = await read_passphrase(request)
            def execute_and_continue(private_value):
                with RUN_GATE.active() as accepted:
                    if not accepted:
                        raise ProtectedGPGError('Server is stopping; no protected action was authorized')
                    result = approvals.approve(owner, thread_id, token, private_value)
                    continue_result(thread_id, result)
                    return result
            result = await anyio.to_thread.run_sync(execute_and_continue, passphrase)
        except ProtectedGPGError as error:
            raise HTTPException(409, str(error)) from None
        except TimeoutError:
            raise HTTPException(408, 'Private GnuPG submission timed out; refresh the review') from None
        finally:
            passphrase = None
        return {**result, 'thread_id': thread_id, 'kind': 'protected_gpg', 'token': token}

    @router.post('/threads/{thread_id}/protected-gpg/{token}/cancel')
    async def cancel(thread_id: str, token: str, owner=Depends(authenticate)):
        try:
            result = await anyio.to_thread.run_sync(approvals.cancel, owner, thread_id, token)
            return {**result, 'thread_id': thread_id,
                    'kind': 'protected_gpg', 'token': token}
        except ProtectedGPGError as error:
            raise HTTPException(409, str(error)) from None

    return router
