"""Closed host gate and concrete private-mount path containment checks."""
from pathlib import Path

import pytest

from assist.protected_gpg import GPGProposal, ProtectedGPGError
from assist.protected_gpg_isolation import ManagedGPGIsolation, _outside_mounts


def test_host_graph_cannot_forge_managed_access(tmp_path):
    proposal = GPGProposal('thread','encrypt',str(tmp_path/'thread/domain'),'in','out')
    for backend in (None, object()):
        with pytest.raises(ProtectedGPGError, match='isolated owning execution'):
            ManagedGPGIsolation(backend,str(tmp_path),'thread')(proposal,None)


def test_retained_parent_mount_would_expose_private_home(tmp_path):
    home = tmp_path/'protected'/'action'
    assert not _outside_mounts(home,[{'Source':str(tmp_path),'Destination':'/ordinary','RW':False}])
    assert not _outside_mounts(home,[{'Source':str(home),'Destination':'/ordinary','RW':False}])
    assert _outside_mounts(home,[{'Source':str(tmp_path/'workspace'),'Destination':'/workspace','RW':True}])


def test_mount_source_symlink_is_resolved(tmp_path):
    (tmp_path/'alias').symlink_to(tmp_path,target_is_directory=True)
    assert not _outside_mounts(tmp_path/'private',[{'Source':str(tmp_path/'alias')}])


@pytest.mark.parametrize('config,mounts', [
    ({'PidMode':'host'}, []), ({'Privileged':True}, []),
    ({}, [{'Source':'/proc/123/fd'}]), ({}, [{'Source':'/run'}]),
    ({}, [{'Source':'/var/run/docker.sock'}]), ({}, [{'Source':'/'}]),
])
def test_retained_namespace_rejects_host_access(config, mounts, monkeypatch):
    from assist.protected_gpg_isolation import _restricted_namespace
    # These are canonical synthetic metadata strings, not host paths to inspect.
    monkeypatch.setattr(Path, 'resolve', lambda self:self)
    assert not _restricted_namespace({'HostConfig':config,'Mounts':mounts})


def test_workspace_contention_has_private_fixed_failure(tmp_path):
    from assist.git_sync import _workspace_lock
    from assist.protected_gpg_isolation import BetweenTurnGPGIsolation
    directory = tmp_path/'thread'
    directory.mkdir()
    proposal = GPGProposal('thread','encrypt',str(directory/'domain'),'in','out')
    gate = BetweenTurnGPGIsolation(None, str(tmp_path), lambda:None)
    with _workspace_lock(str(directory)):
        with pytest.raises(ProtectedGPGError, match='did not start.*review again'):
            with gate.lifecycle(proposal):
                pytest.fail('Busy workspace entered protected execution')
