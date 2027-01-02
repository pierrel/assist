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
    async def continuation(tid, result):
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
    async def continuation(*_): pytest.fail('Incomplete body resumed the agent')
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
