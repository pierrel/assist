"""Authenticated native-client RFB transport on the existing phone boundary."""
import asyncio
from concurrent.futures import ThreadPoolExecutor

from fastapi import Depends, HTTPException, Request, WebSocket
from starlette.websockets import WebSocketState
from starlette.concurrency import run_in_threadpool

from assist import hermes_display
from manage.web.app import app
from manage.web import threads
from manage.web.phone_api import (
    PHONE_API_PREFIX, _StrictModel, _authenticate, _thread_dir, _validated_body,
)
from pydantic import Field


async def _drain_cleanup(task):
    """Finish this exact cleanup task despite repeated request cancellation."""
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    task.result()  # Cleanup failures remain visible after cancellation.
    if cancelled:
        raise asyncio.CancelledError


class _Control(_StrictModel):
    generation: str = Field(min_length=1, max_length=128)
    viewer: str | None = Field(default=None, max_length=128)


@app.post(PHONE_API_PREFIX + "/threads/{tid}/browser/native/{action}",
          dependencies=[Depends(_authenticate)])
async def native_control(tid: str, action: str, request: Request):
    body = await _validated_body(request, _Control, max_bytes=1024)

    def apply():
        _thread_dir(tid)
        try:
            result = hermes_display.control(threads._HERMES_RUNTIME, tid, action,
                                            body.generation, body.viewer)
        except (hermes_display.NativeDisplayUnavailable, RuntimeError) as error:
            raise HTTPException(409, str(error)) from None
        if action == "takeover":
            threads.THREAD_QUEUE.request_pause(tid)
        for run_id, thread_id in result.pop("waiting", []):
            threads._RESUME_SCHEDULER.submit(run_id, thread_id)
        return result

    return await run_in_threadpool(apply)


@app.websocket(PHONE_API_PREFIX + "/threads/{tid}/browser/native/stream")
async def native_stream(tid: str, websocket: WebSocket):
    try:
        _authenticate(websocket)
        await run_in_threadpool(_thread_dir, tid)
        token = websocket.headers.get("x-browser-attachment", "")
        if not token or len(token) > 128:
            raise hermes_display.NativeDisplayUnavailable("Missing browser attachment")
    except (HTTPException, hermes_display.NativeDisplayUnavailable):
        await websocket.close(code=4403)
        return
    acquisition = asyncio.create_task(run_in_threadpool(
        hermes_display.attach, threads._HERMES_RUNTIME, tid, token))
    try:
        stream = await asyncio.shield(acquisition)
    except asyncio.CancelledError:
        async def cleanup_acquisition():
            try:
                acquired = await asyncio.shield(acquisition)
            except Exception:
                return  # Failed attachment registered no stream.
            await run_in_threadpool(hermes_display.detach, threads._HERMES_RUNTIME, tid, acquired)

        await _drain_cleanup(asyncio.create_task(cleanup_acquisition()))
        raise
    except hermes_display.NativeDisplayUnavailable:
        await websocket.close(code=4403)
        return
    io = None
    loop = asyncio.get_running_loop()

    async def output():
        while chunk := await loop.run_in_executor(io, stream.read):
            for start in range(0, len(chunk), 65536):
                await websocket.send_bytes(chunk[start:start + 65536])

    async def input():
        while True:
            data = await websocket.receive_bytes()
            if len(data) > 65536:
                raise ValueError("Browser input exceeds its bound")
            await loop.run_in_executor(io, stream.write, data)

    tasks = []
    try:
        await websocket.accept()
        io = ThreadPoolExecutor(max_workers=2, thread_name_prefix="native-rfb")
        tasks = [asyncio.create_task(output()), asyncio.create_task(input())]
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        async def cleanup_stream():
            # Shutdown wakes blocked Docker reads before cancelling their awaiters.
            try:
                await run_in_threadpool(hermes_display.detach, threads._HERMES_RUNTIME, tid, stream)
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                if io is not None:
                    io.shutdown(wait=False, cancel_futures=True)
                if (websocket.client_state != WebSocketState.DISCONNECTED
                        and websocket.application_state != WebSocketState.DISCONNECTED):
                    await websocket.close()

        await _drain_cleanup(asyncio.create_task(cleanup_stream()))
