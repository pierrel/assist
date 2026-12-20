"""Synthetic entry boundaries; live tmpfs/timer proof is separate from unit fixtures."""
import json
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from assist import ephemeral_secrets as secrets
from assist.sandbox import DockerSandboxBackend
from manage.web import phone_api
from manage.web.app import app


@pytest.fixture
def entry(tmp_path, monkeypatch):
    from assist.browser import authority
    folder = tmp_path / 'test'
    folder.mkdir()
    authority.mark_new_thread(str(tmp_path), 'test')
    secret_folder = tmp_path / 'secret-files'
    secret_folder.mkdir()
    monkeypatch.setattr(secrets, 'directory', lambda _: secret_folder)
    monkeypatch.setenv(phone_api.PHONE_API_TOKEN_ENV, 'synthetic-token')
    monkeypatch.setattr(phone_api, '_thread_dir', lambda _: str(folder))
    return TestClient(app), secret_folder


def test_entry_requires_auth_before_lookup(entry, monkeypatch):
    client, folder = entry
    monkeypatch.setattr(phone_api, '_thread_dir', lambda _: pytest.fail('lookup before auth'))
    response = client.post('/api/v1/phone/threads/test/secrets', json={'secret': 'synthetic'})
    assert response.status_code == 401
    assert response.headers['cache-control'] == 'no-store'
    assert not [p for p in folder.iterdir() if not p.name.startswith('.')]


@pytest.mark.parametrize('value', [ {'secret': {'private': 'synthetic-marker'}},
    {'secret': 'synthetic-marker', 'extra': True}, {'secret': '\ud800'}, {},
    {'secret': ''}, {'secret': 'synthetic-marker' * 2000}])
def test_invalid_input_never_echoes_plaintext(entry, value):
    client, folder = entry
    response = client.post('/api/v1/phone/threads/test/secrets',
        headers={'Authorization': 'Bearer synthetic-token'}, content=json.dumps(value))
    assert response.status_code in (413, 422)
    assert 'synthetic-marker' not in response.text
    assert not [p for p in folder.iterdir() if not p.name.startswith('.')]


def test_success_arms_before_plaintext_and_returns_no_value(entry, monkeypatch, caplog):
    client, folder = entry
    def arm(path, deadline):
        assert path.read_bytes() == b''
        assert path.stat().st_mode & 0o777 == 0o600
        assert deadline > secrets.time.time()
    monkeypatch.setattr(secrets, '_arm_expiry', arm)
    response = client.post('/api/v1/phone/threads/test/secrets',
        headers={'Authorization': 'Bearer synthetic-token'}, json={'secret': 'synthetic-marker'})
    assert response.status_code == 200
    issued = response.json()
    assert set(issued) == {'path', 'expires_at'}
    assert (folder / Path(issued['path']).name).read_text() == 'synthetic-marker'
    assert 'synthetic-marker' not in response.text + caplog.text


def test_expiry_between_arming_and_write_cannot_recreate_path(entry, monkeypatch):
    _, folder = entry
    monkeypatch.setattr(secrets, '_arm_expiry', lambda path, deadline: path.unlink())
    with pytest.raises(ValueError, match='expired'):
        secrets.put('test', 'synthetic-marker')
    assert not [p for p in folder.iterdir() if not p.name.startswith('.')]


def test_timer_failure_cleans_empty_file_without_plaintext(entry, monkeypatch):
    client, folder = entry
    def unavailable(path, deadline):
        assert path.read_bytes() == b''
        raise subprocess.CalledProcessError(1, ['synthetic'])
    monkeypatch.setattr(secrets, '_arm_expiry', unavailable)
    response = client.post('/api/v1/phone/threads/test/secrets',
        headers={'Authorization': 'Bearer synthetic-token'}, json={'secret': 'synthetic-marker'})
    assert response.status_code == 503
    assert 'synthetic-marker' not in response.text
    assert not [p for p in folder.iterdir() if not p.name.startswith('.')]


def test_entry_capacity_is_bounded(entry, monkeypatch):
    _, folder = entry
    for index in range(secrets.MAX_FILES):
        (folder / str(index)).touch()
    monkeypatch.setattr(secrets, '_arm_expiry', lambda *_: pytest.fail('timer at capacity'))
    with pytest.raises(ValueError, match='full'):
        secrets.put('test', 'synthetic-marker')
    assert len(list(folder.iterdir())) == secrets.MAX_FILES


def test_secret_mount_path_is_exact_and_optional():
    mounted = DockerSandboxBackend(None, native_secrets=True)
    unmounted = DockerSandboxBackend(None)
    assert mounted._resolve('/secrets/id') == '/secrets/id'
    assert mounted._resolve('/secrets2/id') == '/workspace/secrets2/id'
    assert unmounted._resolve('/secrets/id') == '/workspace/secrets/id'


def test_timer_uses_absolute_deadline_and_no_value_in_argv(monkeypatch):
    calls = []
    monkeypatch.setattr(secrets.subprocess, 'run', lambda *a, **k: calls.append((a, k)))
    secrets._arm_expiry(Path('/dev/shm/synthetic'), 1800000000)
    args, kwargs = calls[0]
    assert any(arg.startswith('--on-calendar=') for arg in args[0])
    assert '--timer-property=AccuracySec=1us' in args[0]
    assert kwargs['timeout'] == 5


@pytest.mark.parametrize('mounted', [False, True])
def test_research_child_keeps_parent_native_secret_path(mounted, tmp_path):
    from unittest.mock import MagicMock, patch
    from assist.agent import create_research_agent

    container = MagicMock()
    container.exec_run.return_value = (0, b'')
    parent = DockerSandboxBackend(container, native_secrets=mounted)
    with patch('assist.agent.create_deep_agent') as graph:
        graph.return_value = MagicMock()
        create_research_agent(MagicMock(), str(tmp_path), sandbox_backend=parent)
    child = graph.call_args.kwargs['backend'].default
    expected = '/secrets/id' if mounted else '/workspace/references/secrets/id'
    assert child._resolve('/secrets/id') == expected
    assert child._resolve('/references/secrets/id') == '/workspace/references/secrets/id'


@pytest.mark.parametrize('role', ['context-agent', 'critique-agent', 'research-agent', 'delegate-agent'])
def test_host_child_file_tools_read_parent_secret(role, tmp_path):
    from unittest.mock import MagicMock, patch
    from assist.thread_manager import ThreadManager
    from assist import ephemeral_secrets

    root = tmp_path / 'threads'
    for tid in ('parent', 'child'):
        (root / tid).mkdir(parents=True)
    work = root / 'parent' / 'domain'
    work.mkdir()
    secret_dir = tmp_path / 'private-entry'
    secret_dir.mkdir()
    (secret_dir / 'id').write_text('synthetic-host-child-value')
    manager = ThreadManager(str(root))
    manager._model = MagicMock()
    try:
        with patch.object(ephemeral_secrets, 'path_for_thread', side_effect=lambda thread_dir:
                          secret_dir if str(thread_dir) == str(root / 'parent') else tmp_path / 'wrong-thread'), \
                patch('assist.agent.create_deep_agent') as graph:
            graph.return_value = MagicMock()
            manager.get('child', working_dir=str(work), assistant_id=role,
                        secret_thread_id='parent')
        backend = graph.call_args.kwargs['backend']
        assert 'synthetic-host-child-value' in str(backend.read('/secrets/id'))
        assert backend.write('/secrets/other', 'copy').error is not None
    finally:
        manager.conn.close()


def test_retained_generation_without_mount_rejects_entry_then_recovers(entry, monkeypatch):
    from assist.browser import authority
    from assist.sandbox_manager import SandboxManager
    from unittest.mock import MagicMock
    client, folder = entry
    root = str(folder.parent)
    tid = 'test'
    with authority.fence(root, tid) as state:
        state.begin('synthetic-owner', 1)
        state.add_generation('synthetic-owner', 'retained-generation')
    docker = MagicMock()
    retained = docker.containers.get.return_value
    retained.attrs = {'Mounts': []}
    monkeypatch.setattr(SandboxManager, '_get_docker_client', lambda: docker)
    monkeypatch.setattr(secrets, '_arm_expiry', lambda *_: None)
    response = client.post('/api/v1/phone/threads/test/secrets', headers={'Authorization': 'Bearer synthetic-token'}, json={'secret':'synthetic-marker'})
    assert response.status_code == 409
    assert 'no secret path was issued' in response.text
    assert not [p for p in folder.iterdir() if len(p.name) == 32]
    retained.stop.assert_not_called()
    retained.remove.assert_not_called()
    with authority.fence(root, tid) as state:
        state.remove_generation('synthetic-owner', 'retained-generation')
        state.clear('synthetic-owner')
    response = client.post('/api/v1/phone/threads/test/secrets', headers={'Authorization': 'Bearer synthetic-token'}, json={'secret':'synthetic-marker'})
    assert response.status_code == 200
    assert (folder / Path(response.json()['path']).name).read_text() == 'synthetic-marker'


def test_retained_mount_must_match_readonly_thread_source(entry, monkeypatch):
    from assist.browser import authority
    from assist.sandbox_manager import SandboxManager
    from unittest.mock import MagicMock
    client, folder = entry
    with authority.fence(str(folder.parent), 'test') as state:
        state.begin('synthetic-owner', 1)
        state.add_generation('synthetic-owner', 'mounted-generation')
    docker = MagicMock()
    monkeypatch.setattr(SandboxManager, '_get_docker_client', lambda: docker)
    monkeypatch.setattr(secrets, '_arm_expiry', lambda *_: None)
    for source, rw, status in [(str(folder), False, 409), (str(secrets.path_for_thread(str(folder.parent / 'test'))), True, 409), (str(secrets.path_for_thread(str(folder.parent / 'test'))), False, 200)]:
        docker.containers.get.return_value.attrs = {'Mounts':[{'Destination':'/secrets','Source':source,'RW':rw}]}
        response = client.post('/api/v1/phone/threads/test/secrets', headers={'Authorization':'Bearer synthetic-token'}, json={'secret':'synthetic-marker'})
        assert response.status_code == status


def test_entry_waits_boundedly_for_generation_creation_without_writing(entry, monkeypatch):
    from assist.browser import authority
    client, folder = entry
    monkeypatch.setattr(secrets, 'put', lambda *_: pytest.fail('writer ran while generation lock was held'))
    with authority.generation_fence(str(folder.parent), 'test'):
        response = client.post('/api/v1/phone/threads/test/secrets', headers={'Authorization':'Bearer synthetic-token'}, json={'secret':'synthetic-marker'})
    assert response.status_code == 503
    assert 'no secret path was issued' in response.text
    assert not list(folder.iterdir())
