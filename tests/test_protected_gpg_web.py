"""Synthetic composition/authentication/continuation; no model or Docker run."""
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import shlex
import subprocess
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


@pytest.mark.parametrize("git_bound", [False, True])
def test_private_api_executes_and_continues_without_credential_payload(tmp_path, monkeypatch, caplog, git_bound):
    root=tmp_path/'threads'
    directory=root/'thread-1'
    workspace=directory/'domain'
    workspace.mkdir(parents=True)
    scratch=directory/'tmp'
    scratch.mkdir()
    (workspace/'ordinary.txt').write_text('Ordinary synthetic GPG input')
    if git_bound:
        from assist.git_sync import _initial_binding, _write_state, identity
        import assist.git_sync as git_sync
        import assist.thread_git as thread_git
        from manage.web.thread_git_lifecycle import ThreadGitLifecycle
        from assist.browser.manager import BrowserManager
        monkeypatch.setenv('GIT_CONFIG_GLOBAL','/dev/null')
        monkeypatch.setenv('GIT_CONFIG_NOSYSTEM','1')
        origin=tmp_path/'ordinary-origin.git'
        def git(*args, cwd=workspace):
            return subprocess.run(['git',*map(str,args)],cwd=cwd,check=True,
                                  capture_output=True,text=True).stdout.strip()
        git('init','--bare',origin,cwd=tmp_path)
        git('init','-b','assist/thread')
        git('add','ordinary.txt')
        git('-c','user.name=Synthetic','-c','user.email=synthetic@localhost',
            'commit','-m','Ordinary test input')
        git('remote','add','origin',origin)
        git('push','origin','HEAD:main','HEAD:assist/thread')
        branch,tip=identity(str(workspace))
        binding=_initial_binding(str(origin))
        binding.update(branch=branch,floor=tip)
        _write_state(str(directory),binding)
        monkeypatch.setenv('ASSIST_DOMAINS',str(origin))
        command='git --git-dir='+shlex.quote(str(workspace/'.git'))+' --work-tree='+shlex.quote(str(workspace))
        monkeypatch.setattr(git_sync,'_WORKTREE_GIT',command)
        monkeypatch.setattr(thread_git,'_WORKTREE_GIT',command)
        class OrdinaryGitExecutor:
            container=SimpleNamespace(id='synthetic-git-executor')
            def execute(self, command):
                result=subprocess.run(command,shell=True,cwd=workspace,
                                      stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                return SimpleNamespace(exit_code=result.returncode,truncated=False)
        executor=OrdinaryGitExecutor()
        monkeypatch.setattr(SandboxManager,'get_git_verification_backend',lambda *_a,**_k:executor)
        monkeypatch.setattr(SandboxManager,'get_pi_sandbox_backend',lambda *_a,**_k:executor)
        monkeypatch.setattr(SandboxManager,'cleanup_verified',lambda *_a,**_k:None)
        monkeypatch.setattr(BrowserManager,'confirm_owner_stopped',lambda *_a,**_k:False)
        prepared=[]
        original_prepare=ThreadGitLifecycle.prepare
        def real_prepare(self,*args,**kwargs):
            result=original_prepare(self,*args,**kwargs)
            prepared.append(True)
            return result
        monkeypatch.setattr(ThreadGitLifecycle,'prepare',real_prepare)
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
            'thread-1','encrypt',str(workspace),'ordinary.txt','/tmp/ordinary.gpg',scratch=str(scratch)),
            stage_isolation=lambda *_:None)  # Synthetic stage; no graph-isolation claim.
        url=f"/api/v1/phone/threads/thread-1/protected-gpg/{card['token']}/approve"
        client=TestClient(app)
        assert client.post(url,content=b'bad-private-body').status_code==401
        marker='synthetic-private-web-value'
        response=client.post(url,headers={'Authorization':'Bearer synthetic-web-auth'},
                             json={'passphrase':marker})
        assert response.status_code==200
        assert response.json()['output_path']=='/tmp/ordinary.gpg'
        assert (scratch/'ordinary.gpg').is_file()
        assert not (workspace/'ordinary.gpg').exists()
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
        if git_bound:
            assert git('status','--porcelain')==''
            assert git('rev-parse','HEAD')==tip
            consumed=[]
            class CannedContinuation:
                thread_id='thread-1'
                agent=None
                def pending_reply(self):return None
                def message(self,text):
                    artifact='roundtrip.txt' if '/tmp/roundtrip.txt' in text else 'ordinary.gpg'
                    assert '/tmp/'+artifact in text
                    assert (scratch/artifact).read_bytes()
                    assert git('status','--porcelain')==''
                    consumed.append(text)
                    return 'Protected scratch artifact is available at /tmp/ordinary.gpg'
                def get_messages(self):return []
                def get_raw_messages(self):return []
            monkeypatch.setattr(state.MANAGER,'get',lambda *_a,**_k:CannedContinuation())
            monkeypatch.setattr(threads,'_get_sandbox_backend',lambda *_a,**_k:executor)
            monkeypatch.setattr(threads,'_get_domain_manager',lambda *_a,**_k:None)
            monkeypatch.setattr(threads,'get_cached_description',lambda *_a:'Ordinary test continuation')
            monkeypatch.setattr(BrowserManager,'_sessions',{})
            monkeypatch.setattr(BrowserManager,'register',lambda *_a:None)
            monkeypatch.setattr(BrowserManager,'cleanup',lambda *_a,**_k:None)
            threads._execute_run(runs[0].id,'thread-1')
            current=store.get('thread-1',runs[0].id)
            assert current.status=='success',current.error
            assert prepared and consumed
            assert git('status','--porcelain')==''
            assert git('rev-parse','HEAD')==tip
            assert git('rev-parse','refs/heads/assist/thread',cwd=origin)==tip
        # A prior output is a valid ordinary scratch input for the next action.
        next_card=web.SERVICE.propose(web.owner_identity(),GPGProposal(
            'thread-1','decrypt',str(workspace),'/tmp/ordinary.gpg','/tmp/roundtrip.txt',
            scratch=str(scratch)),stage_isolation=lambda *_:None)
        response=client.post(
            f"/api/v1/phone/threads/thread-1/protected-gpg/{next_card['token']}/approve",
            headers={'Authorization':'Bearer synthetic-web-auth'},json={'passphrase':marker})
        assert response.status_code==200
        assert response.json()['output_path']=='/tmp/roundtrip.txt'
        assert (scratch/'roundtrip.txt').read_bytes()==(workspace/'ordinary.txt').read_bytes()
        assert not (workspace/'roundtrip.txt').exists()
        assert len(queued)==2
        if git_bound:
            pending=[run for run in store.list('thread-1') if run.status=='pending']
            assert len(pending)==1
            threads._execute_run(pending[0].id,'thread-1')
            assert store.get('thread-1',pending[0].id).status=='success'
            assert len(consumed)==2
            assert git('status','--porcelain')==''
            assert git('rev-parse','HEAD')==tip
            assert git('rev-parse','refs/heads/assist/thread',cwd=origin)==tip
    finally:
        if web.SERVICE is not None:web.SERVICE.execution.close()
        shutil.rmtree(private)
