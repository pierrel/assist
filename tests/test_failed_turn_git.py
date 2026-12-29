"""Failed workers retain real Git edits without publishing or losing the failure."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from assist.git_sync import GitSyncError, GitWorkspaceBusyError, _workspace_lock, require_clean
from assist.hermes_runtime import HermesRuntimeError
from assist.thread_queue import ThreadAffinityQueue, ThreadPauseRequested
from manage.web import threads
from manage.web.thread_git_lifecycle import ThreadGitLifecycle
from tests.test_thread_git_simple import LocalSandbox, bound_thread, repositories  # noqa: F401
from tests.test_local_git import git


@pytest.fixture
def worker_workspace(bound_thread, monkeypatch, tmp_path):
    owner, source, server, _phone = bound_thread
    monkeypatch.setenv("ASSIST_DOMAINS", str(source))
    monkeypatch.setattr(threads.MANAGER, "root_dir", str(tmp_path))
    monkeypatch.setattr(threads.MANAGER, "thread_default_working_dir", lambda _tid: str(server))
    monkeypatch.setattr(threads, "THREAD_QUEUE", ThreadAffinityQueue())
    monkeypatch.setattr(threads, "_dispatch_pending_after", lambda *_args: None)
    monkeypatch.setattr(threads, "_complete_child_handoff", lambda *_args: None)
    monkeypatch.setattr(threads, "_get_domain_manager", lambda _tid: None)
    monkeypatch.setattr(threads, "get_cached_description", lambda _tid: "description")
    monkeypatch.setattr(threads.BrowserManager, "reconcile_startup", lambda *_args: False)
    monkeypatch.setattr(threads.BrowserManager, "cleanup", lambda *_args: None)
    # This fixture isolates post-model Git failure preservation; shared owner
    # admission and generation fencing have independent integration coverage.
    monkeypatch.setattr(threads.BrowserManager, "register", lambda *_args: None)
    monkeypatch.setattr(threads, "EGRESS_STORE", None)
    stopped = []
    generation = SimpleNamespace(id="model-generation")
    model = LocalSandbox()
    model.container = generation
    monkeypatch.setattr(threads, "_get_sandbox_backend", lambda *_args, **_kwargs: model)
    monkeypatch.setattr(threads.SandboxManager, "cleanup_verified",
                        lambda _worktree, gen: stopped.append(gen))

    def backend(_self, _timezone):
        # Recovery must use a fresh restricted sandbox only after model teardown.
        assert generation in stopped
        assert threads.THREAD_QUEUE.peek_holder() is not None
        with pytest.raises(GitWorkspaceBusyError):
            with _workspace_lock(str(server.parent / "thread")):
                pass
        return LocalSandbox()

    monkeypatch.setattr(ThreadGitLifecycle, "_backend", backend)
    monkeypatch.setattr(ThreadGitLifecycle, "_verify_clean",
                        lambda _self, _timezone: require_clean(LocalSandbox()))
    # prepare uses a sandbox before the model starts as well.
    original_prepare = ThreadGitLifecycle.prepare

    def prepare(self, timezone, **kwargs):
        stopped.append(generation)
        try:
            return original_prepare(self, timezone, **kwargs)
        finally:
            stopped.clear()

    monkeypatch.setattr(ThreadGitLifecycle, "prepare", prepare)
    monkeypatch.setattr(ThreadGitLifecycle, "_host_fence", lambda _self: nullcontext())
    return owner, source, server, stopped, generation


@pytest.mark.parametrize(("engine", "commit_fails"), [
    ("deep", False), ("hermes", False), ("child", False), ("deep", True),
])
def test_failed_worker_commits_tracked_and_new_files(worker_workspace, monkeypatch, engine, commit_fails):
    owner, source, server, stopped, generation = worker_workspace
    original = git("rev-parse", "HEAD", cwd=server)
    failure = HermesRuntimeError("provider failed") if engine == "hermes" else RuntimeError("provider failed")

    continuations = []

    def fail(*_args, **_kwargs):
        assert generation not in stopped
        (server / "README").write_text("changed before failure\n")
        (server / "batch.org").write_bytes(b"new batch\n")
        if commit_fails:
            continuations.append(threads._create_run(
                "thread", "Follow up", origin="continuation"))
            (server / ".git" / "index.lock").write_text("contended index\n")
        raise failure

    class Chat:
        thread_id = "thread"
        def pending_reply(self):
            return None
        message = staticmethod(fail)

    monkeypatch.setattr(threads.MANAGER, "get", lambda *_args, **_kwargs: Chat())
    monkeypatch.setattr(threads, "_is_pi_thread", lambda _tid: False)
    if engine == "hermes":
        monkeypatch.setattr(threads, "read_thread_engine", lambda _directory: SimpleNamespace(name="hermes"))
        monkeypatch.setattr(threads, "HERMES_PREVIEW", SimpleNamespace(admits=lambda _engine: True))
        monkeypatch.setattr(threads, "_HERMES_RUNTIME", SimpleNamespace(
            run_slice=fail, stop=lambda _tid: stopped.append(generation),
            stop_work=lambda _tid, _work: (stopped.append(generation), True)[1],
            release_slice=lambda _tid: None))
    if engine == "child":
        parent = threads._create_run("thread", "Delegate the task")
        (server.parent / "sub-task").mkdir()
        run = threads._create_run("sub-task", "Do the task", mode="child",
                                  parent_thread_id="thread", parent_run_id=parent.id,
                                  dispatch_key="task")
    else:
        run = threads._create_run("thread", "Do the task")
    threads._execute_run_active(run.id, run.thread_id)

    saved = threads._runs().get(run.thread_id, run.id)
    assert saved.status == "error"
    if commit_fails:
        assert saved.error.startswith("provider failed")
        assert "Working-file commit could not be verified" in saved.error
        assert "reconcile the Git workspace" in saved.error
        assert git("rev-parse", "HEAD", cwd=server) == original
        assert git("rev-parse", "refs/heads/assist/thread", cwd=source) == original
        assert (server / "README").read_text() == "changed before failure\n"
        assert (server / "batch.org").read_bytes() == b"new batch\n"
        assert threads._get_status("thread")["error"] == saved.error
        assert threads._runs().get("thread", continuations[0].id).status == "cancelled"
        return
    assert saved.error == "provider failed"
    assert git("status", "--porcelain", cwd=server) == ""
    recovered = git("rev-parse", "HEAD", cwd=server)
    assert recovered != original
    assert git("rev-parse", "HEAD^", cwd=server) == original
    assert git("branch", "--show-current", cwd=server) == "assist/thread"
    assert git("show", "HEAD:README", cwd=server) == "changed before failure"
    assert git("show", "HEAD:batch.org", cwd=server) == "new batch"
    assert git("rev-parse", "refs/heads/assist/thread", cwd=source) == original
    assert generation in stopped
    # The next normal prepare publishes the retained commit, without model replay.
    owner.apply_prepare(LocalSandbox(), owner.plan_prepare())
    assert git("rev-parse", "refs/heads/assist/thread", cwd=source) == recovered


def test_recovery_commit_failure_retains_bytes_and_both_errors(worker_workspace, monkeypatch):
    owner, source, server, stopped, generation = worker_workspace
    original = git("rev-parse", "HEAD", cwd=server)
    lifecycle = ThreadGitLifecycle(owner, str(server))
    stopped.append(generation)

    def commit_failure(*_args):
        raise GitSyncError("disk full")

    monkeypatch.setattr(owner, "commit", commit_failure)
    primary = RuntimeError("provider failed")
    with threads.THREAD_QUEUE.acquire("thread"), _workspace_lock(str(server.parent / "thread")), \
            pytest.raises(RuntimeError, match="provider failed") as caught:
        with lifecycle.preserve_on_error(None):
            (server / "README").write_text("tracked draft\n")
            (server / "batch.org").write_bytes(b"new draft\n")
            raise primary
    assert caught.value is primary
    assert "commit could not be verified: disk full" in primary.__notes__[0]
    assert (server / "README").read_text() == "tracked draft\n"
    assert (server / "batch.org").read_bytes() == b"new draft\n"
    assert git("rev-parse", "HEAD", cwd=server) == original
    assert git("rev-parse", "refs/heads/assist/thread", cwd=source) == original


def test_fair_pause_does_not_finalize_partial_work(worker_workspace):
    owner, _source, server, _stopped, _generation = worker_workspace
    lifecycle = ThreadGitLifecycle(owner, str(server))
    original = git("rev-parse", "HEAD", cwd=server)
    with pytest.raises(ThreadPauseRequested):
        with lifecycle.preserve_on_error(None):
            (server / "batch.org").write_text("partial work\n")
            raise ThreadPauseRequested()
    assert git("rev-parse", "HEAD", cwd=server) == original
    assert (server / "batch.org").read_text() == "partial work\n"


def test_hermes_transient_teardown_failure_preserves_git_before_follower_dispatch(
        worker_workspace, monkeypatch):
    owner, source, server, stopped, generation = worker_workspace
    original = git("rev-parse", "HEAD", cwd=server)
    attempts = []
    release = threads.THREAD_QUEUE._release_if_holder

    def release_after_checkout_unlock(handle):
        with _workspace_lock(str(server.parent / "thread")):
            return release(handle)

    monkeypatch.setattr(threads.THREAD_QUEUE, "_release_if_holder", release_after_checkout_unlock)

    def stop(_tid):
        attempts.append(True)
        if len(attempts) == 1:
            raise RuntimeError("fixture transient native teardown failure")
        stopped.append(generation)

    def fail(*_args, **_kwargs):
        (server / "README").write_text("native draft before failed cleanup\n")
        (server / "draft.txt").write_text("new native draft\n")
        raise HermesRuntimeError("provider failed")

    def dispatch(*_args):
        assert generation in stopped
        assert git("status", "--porcelain", cwd=server) == "", "followers dispatched before failed-turn files were committed"
        assert git("rev-parse", "HEAD", cwd=server) != original

    monkeypatch.setattr(threads, "HERMES_PREVIEW", SimpleNamespace(admits=lambda _engine: True))
    monkeypatch.setattr(threads, "_dispatch_pending_after", dispatch)
    monkeypatch.setattr(threads, "_HERMES_RUNTIME", SimpleNamespace(
        run_slice=fail, stop=stop,
        stop_work=lambda tid, _work: (stop(tid), True)[1],
        release_slice=lambda _tid: None))
    run = threads._create_run("thread", "Keep the draft")
    threads._execute_hermes_run(run, user_priority=False)
    assert threads._runs().get("thread", run.id).status == "error"
    assert git("show", "HEAD:README", cwd=server) == "native draft before failed cleanup"
    assert git("show", "HEAD:draft.txt", cwd=server) == "new native draft"
    assert git("rev-parse", "refs/heads/assist/thread", cwd=source) == original


def test_hermes_rejected_dirty_prepare_keeps_existing_edits_uncommitted(
        worker_workspace, monkeypatch):
    _owner, source, server, stopped, generation = worker_workspace
    (server / "README").write_bytes(b"pre-existing tracked edit\n")
    (server / "unowned.txt").write_bytes(b"pre-existing untracked edit\n")
    head = git("rev-parse", "HEAD", cwd=server)
    remote = git("rev-parse", "refs/heads/assist/thread", cwd=source)
    dirty = git("status", "--porcelain", cwd=server)
    original_bytes = {name: (server / name).read_bytes() for name in ("README", "unowned.txt")}
    monkeypatch.setattr(threads, "HERMES_PREVIEW", SimpleNamespace(admits=lambda _engine: True))
    monkeypatch.setattr(threads, "_HERMES_RUNTIME", SimpleNamespace(
        run_slice=lambda *_args, **_kwargs: pytest.fail("Dirty checkout must not start Hermes"),
        stop_work=lambda _tid, _work: (stopped.append(generation), True)[1],
        release_slice=lambda _tid: None))

    for prompt in ("Update the note", "Try updating the note again"):
        run = threads._create_run("thread", prompt)
        threads._execute_hermes_run(run, user_priority=False)
        saved = threads._runs().get("thread", run.id)
        assert saved.status == "error"
        assert "uncommitted" in saved.error.lower()
        assert git("rev-parse", "HEAD", cwd=server) == head
        assert git("rev-parse", "refs/heads/assist/thread", cwd=source) == remote
        assert git("status", "--porcelain", cwd=server) == dirty
        assert {name: (server / name).read_bytes() for name in original_bytes} == original_bytes
        assert threads.THREAD_QUEUE.current_handle() is None


def test_hermes_resume_setup_failure_still_preserves_retained_native_edits(
        worker_workspace, monkeypatch):
    _owner, source, server, stopped, generation = worker_workspace
    (server / "README").write_bytes(b"retained native tracked edit\n")
    (server / "draft.txt").write_bytes(b"retained native new file\n")
    original = git("rev-parse", "HEAD", cwd=server)
    set_status = threads._set_status

    def failed_projection(tid, stage, **kwargs):
        if stage == "processing":
            raise OSError("fixture resume status write failed")
        return set_status(tid, stage, **kwargs)

    monkeypatch.setattr(threads, "_set_status", failed_projection)
    monkeypatch.setattr(threads, "HERMES_PREVIEW", SimpleNamespace(admits=lambda _engine: True))
    monkeypatch.setattr(threads, "_HERMES_RUNTIME", SimpleNamespace(
        run_slice=lambda *_args, **_kwargs: pytest.fail("Setup failed before native resume"),
        stop_work=lambda _tid, _work: (stopped.append(generation), True)[1],
        release_slice=lambda _tid: None))
    run = threads._create_run("thread", None, resume=True, pending_text="Keep the draft")
    threads._execute_hermes_run(run, user_priority=False)
    assert threads._runs().get("thread", run.id).status == "error"
    assert git("status", "--porcelain", cwd=server) == ""
    assert git("rev-parse", "HEAD", cwd=server) != original
    assert git("show", "HEAD:README", cwd=server) == "retained native tracked edit"
    assert git("show", "HEAD:draft.txt", cwd=server) == "retained native new file"
    assert git("rev-parse", "refs/heads/assist/thread", cwd=source) == original
    assert threads.THREAD_QUEUE.current_handle() is None
