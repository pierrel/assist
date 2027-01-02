"""Authenticated private approval routes, installed only by managed composition."""
import asyncio
import time

from fastapi import APIRouter, Depends, HTTPException, Request

from assist.protected_gpg import ProtectedGPGError
from manage.web.protected_gpg_body import read_passphrase

PRIVATE_BODY_SECONDS = 30


def approval_router(approvals, authenticate, continue_result):
    """Require auth before private body input; continuation gets metadata only.

    Authentication returns the current user's stable opaque identity. The
    installer must also enforce visible-thread access in that dependency.
    No generic approval body or durable approval store receives credentials.
    """
    router = APIRouter()

    @router.post('/threads/{thread_id}/protected-gpg/{token}/approve')
    async def approve(thread_id: str, token: str, request: Request,
                      owner=Depends(authenticate)):
        try:
            card = approvals.preview(owner, thread_id, token)
            async with asyncio.timeout(min(PRIVATE_BODY_SECONDS,
                                           max(0, card['expires_at'] - time.time()))):
                passphrase = await read_passphrase(request)
            result = await asyncio.to_thread(approvals.approve, owner, thread_id,
                                             token, passphrase)
        except ProtectedGPGError as error:
            raise HTTPException(409, str(error)) from None
        except TimeoutError:
            raise HTTPException(408, 'Private GnuPG submission timed out; refresh the review') from None
        finally:
            passphrase = None
        # Approval is consumed before continuation. A continuation failure is
        # not an invitation to execute GnuPG again.
        await continue_result(thread_id, result)
        return {**result, 'thread_id': thread_id, 'kind': 'protected_gpg', 'token': token}

    @router.post('/threads/{thread_id}/protected-gpg/{token}/cancel')
    async def cancel(thread_id: str, token: str, owner=Depends(authenticate)):
        try:
            return {**approvals.cancel(owner, thread_id, token), 'thread_id': thread_id,
                    'kind': 'protected_gpg', 'token': token}
        except ProtectedGPGError as error:
            raise HTTPException(409, str(error)) from None

    return router
