"""Ordinary synthetic file ownership, ranges, aliases and response cleanup."""
import asyncio
import importlib.util
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

_spec = importlib.util.spec_from_file_location(
    'workspace_file_fixture', Path(__file__).resolve().parents[1]/'manage/web/workspace_files.py')
_files = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_files)


def test_response_keeps_original_regular_file_after_normal_rename(tmp_path):
    path = tmp_path/'chart.png'
    original = b'synthetic-original-image-bytes'
    path.write_bytes(original)
    with path.open('rb') as file:
        response = _files.PinnedFileResponse(file, media_type='image/png')
    path.rename(tmp_path/'archived.png')
    path.write_bytes(b'synthetic-replacement-image-bytes')
    app = FastAPI()
    @app.get('/synthetic')
    def show(): return response
    assert TestClient(app).get('/synthetic').content == original
    assert response._owned_file.closed


@pytest.mark.parametrize('range_value,expected,status', [
    ('bytes=2-5', b'2345', 206), ('bytes=-3', b'789', 206),
    ('bytes=99-100', b'', 416),
])
def test_pinned_response_preserves_byte_ranges(tmp_path, range_value, expected, status):
    path = tmp_path/'document.pdf'
    path.write_bytes(b'0123456789')
    responses = []
    app = FastAPI()
    @app.get('/synthetic')
    def show():
        with path.open('rb') as file:
            result = _files.PinnedFileResponse(file, media_type='application/pdf')
            responses.append(result)
            return result
    result = TestClient(app).get('/synthetic',headers={'Range':range_value})
    assert result.status_code == status
    if expected: assert result.content == expected
    assert responses[0]._owned_file.closed


def test_response_closes_owned_file_when_send_fails(tmp_path):
    path = tmp_path/'ordinary.pdf'
    path.write_bytes(b'synthetic file')
    with path.open('rb') as file:
        response = _files.PinnedFileResponse(file, media_type='application/pdf')
    async def fail(_): raise ConnectionError('synthetic closed client')
    async def receive(): return {'type':'http.disconnect'}
    scope = {'type':'http','method':'GET','headers':[], 'extensions':{'http.response.pathsend':{}}}
    with pytest.raises(ConnectionError):
        asyncio.run(response(scope, receive, fail))
    assert response._owned_file.closed


def test_directory_descriptor_opens_regular_nested_file(tmp_path):
    (tmp_path/'reports').mkdir()
    (tmp_path/'reports'/'ordinary.txt').write_bytes(b'synthetic nested file')
    root = os.open(tmp_path, os.O_RDONLY|os.O_DIRECTORY)
    try:
        fd = _files.open_workspace_file(root,'reports/ordinary.txt')
        with os.fdopen(fd,'rb') as file:
            assert file.read() == b'synthetic nested file'
    finally:
        os.close(root)
