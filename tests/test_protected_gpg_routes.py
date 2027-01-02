"""Private authenticated ASGI submission executes a completed-turn proposal."""
import importlib.util
from pathlib import Path
import sys

from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
import pytest

from tests.test_protected_gpg_approval import flow


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_masked_approval_http_artifact_and_failure_controls(flow, monkeypatch, caplog):
    root = Path(__file__).resolve().parents[1]
    body = load_file('private_body_fixture', root/'manage/web/protected_gpg_body.py')
    monkeypatch.setitem(sys.modules, 'manage.web.protected_gpg_body', body)
    routes = load_file('private_routes_fixture', root/'manage/web/protected_gpg_routes.py')
    approvals, proposal, active, work = flow
    card = approvals.propose('current-user', proposal)
    active['turn'] = False
    continuations = []
    async def authenticate(request: Request):
        if request.headers.get('authorization') != 'Bearer synthetic-auth':
            raise HTTPException(401, 'Authentication required')
        return 'current-user'
    def continuation(tid, result):
        continuations.append((tid, result))
    app = FastAPI()
    app.include_router(routes.approval_router(approvals, authenticate, continuation))
    client = TestClient(app)
    url = f"/threads/thread/protected-gpg/{card['token']}/approve"
    marker = 'synthetic-protected-body-marker'
    assert client.post(url, content=b'not-json').status_code == 401
    headers = {'authorization':'Bearer synthetic-auth'}
    malformed = client.post(url, headers=headers, json={'passphrase':marker,'action':'decrypt'})
    assert malformed.status_code == 422
    response = client.post(url, headers=headers, json={'passphrase':marker})
    assert response.status_code == 200
    assert (work/'output.gpg').is_file()
    assert continuations == [('thread', {key:response.json()[key] for key in ('status','output_path','bytes')})]
    duplicate = client.post(url, headers=headers, json={'passphrase':marker})
    assert duplicate.status_code == 409
    assert marker not in response.text + duplicate.text + malformed.text + caplog.text + str(continuations)


def test_incomplete_private_body_cannot_outlive_read_deadline(flow, monkeypatch, caplog):
    import asyncio
    import httpx
    root = Path(__file__).resolve().parents[1]
    body = load_file('bounded_private_body_fixture', root/'manage/web/protected_gpg_body.py')
    monkeypatch.setitem(sys.modules, 'manage.web.protected_gpg_body', body)
    routes = load_file('bounded_private_routes_fixture', root/'manage/web/protected_gpg_routes.py')
    monkeypatch.setattr(routes, 'PRIVATE_BODY_SECONDS', .02)
    approvals, proposal, active, work = flow
    card = approvals.propose('current-user', proposal)
    active['turn'] = False
    async def authenticated(): return 'current-user'
    def continuation(*_): pytest.fail('Incomplete body resumed the agent')
    app = FastAPI()
    app.include_router(routes.approval_router(approvals, authenticated, continuation))
    async def incomplete():
        yield b'{"passphrase":"synthetic-incomplete-private-marker'
        await asyncio.Event().wait()
    async def submit():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://synthetic') as client:
            return await client.post(f"/threads/thread/protected-gpg/{card['token']}/approve",content=incomplete())
    response = asyncio.run(submit())
    assert response.status_code == 408
    assert 'synthetic-incomplete-private-marker' not in response.text + caplog.text
    assert not approvals.execution._grants
    assert not (work/'output.gpg').exists()


def test_canceled_request_drains_execution_and_continuation_together(flow, monkeypatch):
    import asyncio
    import threading
    import httpx
    from manage.web.drain import RunGate
    root = Path(__file__).resolve().parents[1]
    routes = load_file('canceled_private_routes', root/'manage/web/protected_gpg_routes.py')
    gate = RunGate()
    monkeypatch.setattr(routes, 'RUN_GATE', gate, raising=False)
    approvals, proposal, active, work = flow
    card = approvals.propose('current-user', proposal)
    active['turn'] = False
    entered, release, drained = threading.Event(), threading.Event(), threading.Event()
    finished = threading.Event()
    original = approvals.approve
    def held(*args):
        entered.set()
        assert release.wait(3)
        try:
            return original(*args)
        finally:
            finished.set()
    monkeypatch.setattr(approvals, 'approve', held)
    continuations = []
    def continuation(tid, result): continuations.append((tid, result))
    async def authenticated(): return 'current-user'
    app = FastAPI()
    app.include_router(routes.approval_router(approvals, authenticated, continuation))
    def drain():
        gate.close_when_idle()
        drained.set()
    async def submit():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://synthetic') as client:
            request = asyncio.create_task(client.post(
                f"/threads/thread/protected-gpg/{card['token']}/approve",
                json={'passphrase':'synthetic-cancel-only'}))
            assert await asyncio.to_thread(entered.wait, 2)
            request.cancel()
            with pytest.raises(asyncio.CancelledError): await request
            closing = threading.Thread(target=drain)
            closing.start()
            try:
                assert not await asyncio.to_thread(drained.wait, .03)
                release.set()
                assert await asyncio.to_thread(drained.wait, 3)
            finally:
                release.set()
                closing.join(3)
    try:
        asyncio.run(submit())
        assert (work/'output.gpg').is_file()
        assert len(continuations) == 1
        from assist.protected_gpg import ProtectedGPGError
        with pytest.raises(ProtectedGPGError, match='No current GnuPG review'):
            approvals.preview('current-user','thread',card['token'])
    finally:
        release.set()
        assert finished.wait(3)


@pytest.mark.parametrize('action', ['approve', 'cancel'])
def test_contended_approval_lock_keeps_unrelated_requests_live(flow, monkeypatch, action):
    import asyncio
    import threading
    import time
    import httpx
    root = Path(__file__).resolve().parents[1]
    routes = load_file('contended_private_routes', root/'manage/web/protected_gpg_routes.py')
    approvals, proposal, active, _ = flow
    card = approvals.propose('current-user', proposal)
    active['turn'] = False
    async def authenticated(): return 'current-user'
    app = FastAPI()
    app.include_router(routes.approval_router(approvals, authenticated, lambda *_:None))
    @app.get('/healthy')
    async def healthy(): return {'healthy':True}
    async def requests():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://synthetic') as client:
            start = time.monotonic()
            pending = asyncio.create_task(client.post(
                f"/threads/thread/protected-gpg/{card['token']}/{action}",
                json={'passphrase':'synthetic-contention-only'} if action=='approve' else None))
            await asyncio.sleep(.03)
            assert (await client.get('/healthy')).status_code == 200
            assert time.monotonic()-start < .3
            return await pending
    approvals._lock.acquire()
    release = threading.Timer(.6, approvals._lock.release)
    release.start()
    try:
        assert asyncio.run(requests()).status_code == 200
    finally:
        release.join(2)
