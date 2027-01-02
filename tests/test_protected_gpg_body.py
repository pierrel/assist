"""Unbound private-input reader; no claim of production route integration."""
import json
import importlib.util
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
import pytest

# Import the unbound reader without manage.web's process-wide route startup.
_spec = importlib.util.spec_from_file_location(
    'protected_gpg_body_fixture',
    Path(__file__).resolve().parents[1]/'manage/web/protected_gpg_body.py')
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
read_passphrase = _module.read_passphrase


@pytest.fixture
def reader():
    app = FastAPI()
    received = []
    @app.post('/synthetic-input')
    async def endpoint(request: Request):
        value = await read_passphrase(request)
        received.append(len(value))  # Never record the entered text.
        return {'accepted': True}
    return TestClient(app), received


def test_valid_submission_returns_metadata_only(reader, caplog):
    client, received = reader
    response = client.post('/synthetic-input', json={'passphrase':'synthetic-private-marker'})
    assert response.json() == {'accepted':True}
    assert received == [24]
    assert 'synthetic-private-marker' not in response.text + caplog.text


@pytest.mark.parametrize('value', [
    {'passphrase':{'private':'synthetic-private-marker'}},
    {'passphrase':'synthetic-private-marker','action':'extra'},
    {'passphrase':'synthetic-private-marker\nsecond'},
    {'passphrase':'synthetic-private-marker\x00'},
    {'passphrase':'\ud800'}, {'passphrase':''}, {'passphrase':'x'*16385}, {},
])
def test_invalid_private_input_is_never_reflected_or_delivered(reader, value, caplog):
    client, received = reader
    response = client.post('/synthetic-input', content=json.dumps(value))
    assert response.status_code == 422
    assert not received
    assert 'synthetic-private-marker' not in response.text + caplog.text


def test_malformed_and_oversize_bodies_are_not_reflected(reader, caplog):
    client, received = reader
    for body in (b'{"passphrase":"synthetic-private-marker', b'x'*100000):
        response = client.post('/synthetic-input', content=body)
        assert response.status_code in (413,422)
        assert 'synthetic-private-marker' not in response.text + caplog.text
    assert not received
