"""Synthetic composition/authentication/continuation; no model or Docker run."""
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import tempfile

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from assist.protected_gpg import GPGProposal, ProtectedGPG, ProtectedGPGError
from assist.browser import authority
from assist.run_service import RunService
from assist.sandbox_manager import SandboxManager
from assist import thread_manager
from manage.web import protected_gpg as web
from manage.web import state, threads


def test_unsupported_source_installs_no_dead_tools_or_routes(monkeypatch):
    def unavailable(): raise ProtectedGPGError('Unsupported source')
    monkeypatch.setattr(web,'managed_startup_type',unavailable)
    monkeypatch.setattr(web,'SERVICE',None)
    monkeypatch.setattr(thread_manager,'_protected_gpg_tool_factory',None)
    app=FastAPI()
    before=list(app.routes)
    web.install(app)
    assert app.routes==before
    assert web.SERVICE is None
    assert thread_manager._protected_gpg_tool_factory is None


def test_private_api_executes_and_continues_without_credential_payload(tmp_path, monkeypatch, caplog):
    root=tmp_path/'threads'
    directory=root/'thread-1'
    workspace=directory/'domain'
    workspace.mkdir(parents=True)
    (workspace/'ordinary.txt').write_text('Ordinary synthetic GPG input')
    private=Path(tempfile.mkdtemp(prefix='gpg-web-',dir='/tmp'))
    monkeypatch.setattr(state.MANAGER,'root_dir',str(root))
    monkeypatch.setattr(web,'managed_startup_type',lambda:object)
    monkeypatch.setattr(web,'SERVICE',None)
    monkeypatch.setattr(thread_manager,'_protected_gpg_tool_factory',None)
    monkeypatch.setattr(SandboxManager,'_containers',{})
    monkeypatch.setattr(SandboxManager,'_generation_owners',{})
    monkeypatch.setenv('ASSIST_PHONE_API_TOKEN','synthetic-web-auth')
    client_reads=[]
    def docker_client():
        client_reads.append(True)
        return SimpleNamespace(containers=SimpleNamespace(list=lambda **_:[]))
    monkeypatch.setattr(SandboxManager,'_get_docker_client',docker_client)
    monkeypatch.setattr(web,'_private_directory',lambda _:None)
    monkeypatch.setattr(web,'ProtectedGPG',lambda check,_:ProtectedGPG(check,str(private)))
    proposals=[]
    monkeypatch.setattr(web,'managed_proposal_tools',lambda *args:proposals.append(args) or ())
    store=RunService(str(root))
    monkeypatch.setattr(threads,'_runs',lambda:store)
    queued=[]
    monkeypatch.setattr(threads._RESUME_SCHEDULER,'submit',lambda *args,**kwargs:queued.append((args,kwargs)))
    app=FastAPI()
    try:
        web.install(app)
        assert not client_reads  # Startup does not initialize Docker.
        thread_manager._protected_gpg_tool_factory('thread-1',str(workspace),object())
        assert proposals and not client_reads  # Graph building does not wait.
        authority.mark_new_thread(str(root),'thread-1')
        card=web.SERVICE.propose(web.owner_identity(),GPGProposal(
            'thread-1','encrypt',str(workspace),'ordinary.txt','ordinary.gpg'),
            stage_isolation=lambda *_:None)  # Synthetic stage; no graph-isolation claim.
        url=f"/api/v1/phone/threads/thread-1/protected-gpg/{card['token']}/approve"
        client=TestClient(app)
        assert client.post(url,content=b'bad-private-body').status_code==401
        marker='synthetic-private-web-value'
        response=client.post(url,headers={'Authorization':'Bearer synthetic-web-auth'},
                             json={'passphrase':marker})
        assert response.status_code==200
        assert response.json()['output_path']=='ordinary.gpg'
        assert (workspace/'ordinary.gpg').is_file()
        assert len(queued)==1
        runs=store.list('thread-1')
        assert len(runs)==1
        persisted=b''.join(path.read_bytes() for path in root.rglob('*.json'))
        assert marker.encode() not in persisted
        assert b'ordinary.gpg' in persisted
        assert marker not in response.text+caplog.text+str(queued)
        assert client.post(url,headers={'Authorization':'Bearer synthetic-web-auth'},
                           json={'passphrase':marker}).status_code==409
        assert len(queued)==1
        assert not web.SERVICE.execution._grants
    finally:
        if web.SERVICE is not None:web.SERVICE.execution.close()
        shutil.rmtree(private)
