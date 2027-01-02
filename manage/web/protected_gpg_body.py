"""Bounded credential input; never use generic validation that echoes inputs."""
from __future__ import annotations

import json

from fastapi import HTTPException, Request

from assist.protected_gpg import MAX_PASSPHRASE_BYTES


async def read_passphrase(request: Request) -> str:
    """Read one private submission without producing a Run, log or tool payload.

    The authenticated owning-proposal route must perform its access checks
    before calling this reader. The returned text stays in trusted code only.
    """
    body = bytearray()
    try:
        async for chunk in request.stream():
            if len(body) + len(chunk) > MAX_PASSPHRASE_BYTES * 6 + 128:
                raise HTTPException(status_code=413, detail='Protected GnuPG request is too large')
            body.extend(chunk)
        try:
            value = json.loads(body)
            if (not isinstance(value, dict) or set(value) != {'passphrase'}
                    or not isinstance(value['passphrase'], str)):
                raise ValueError
            passphrase = value['passphrase']
            if (not 1 <= len(passphrase.encode('utf-8')) <= MAX_PASSPHRASE_BYTES
                    or any(character in passphrase for character in '\r\n\x00')):
                raise ValueError
        except (ValueError, UnicodeError):
            raise HTTPException(status_code=422, detail='Expected a bounded single-line UTF-8 passphrase') from None
        return passphrase
    finally:
        body[:] = b'\x00' * len(body)
