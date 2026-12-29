"""Complete local-first Git sequences over real bare and working repositories."""

from dataclasses import dataclass
from contextlib import nullcontext
import asyncio
from pathlib import Path
import subprocess

import pytest

from assist.git_sync import (GitSyncError, _initial_binding, _write_state, authorize_branch,
                             bind, identity, publish_initial_branch)
from assist.domain_manager import git_diff_main
from assist.local_git import LocalGit
from assist.thread_git import GitExpectedRefChangedError, ThreadGit
from manage.web import review
from manage.web.thread_git_lifecycle import ThreadGitLifecycle
from tests.test_local_git import commit, git, repositories  # noqa: F401


@dataclass
class Response:
    exit_code: int = 0
    error: str | None = None
    truncated: bool = False


class LocalSandbox:
    container = None

    def execute(self, command):
        result = subprocess.run(command, shell=True, check=False, capture_output=True)
        return Response(exit_code=result.returncode)

    def upload_files(self, files):
        for name, content in files:
            Path(name).write_bytes(content)
        return [Response() for _ in files]


@pytest.fixture
def bound_thread(tmp_path, repositories, monkeypatch):
    source, server, phone = repositories
    directory = tmp_path / "thread"
    directory.mkdir()
    branch, revision = identity(str(server))
    state = _initial_binding(str(source))
    state.update(branch=branch, floor=revision)
    _write_state(str(directory), state)
    import assist.thread_git as module
    import assist.git_sync as git_sync
    command = f"git --git-dir={server / '.git'} --work-tree={server}"
    monkeypatch.setattr(module, "_WORKTREE_GIT", command)
    monkeypatch.setattr(git_sync, "_WORKTREE_GIT", command)
    return ThreadGit(str(directory), str(server), (str(source),)), source, server, phone


def test_phone_before_turn_and_during_turn_then_user_merge(bound_thread, monkeypatch):
    owner, source, server, phone = bound_thread
    first = commit(phone, "before.txt", "before\n")
    git("push", "origin", "assist/thread", cwd=phone)
    owner.apply_prepare(LocalSandbox(), owner.plan_prepare())
    assert identity(str(server))[1] == first
    assert (server / "before.txt").read_text() == "before\n"

    server_result = commit(server, "server.txt", "server\n")
    commit(phone, "during.txt", "during\n")
    git("push", "origin", "assist/thread", cwd=phone)
    original_git = LocalGit.git
    pushes = []

    def observe_push(host, *arguments, **options):
        if arguments[0] == "push":
            pushes.append(arguments)
        return original_git(host, *arguments, **options)

    monkeypatch.setattr(LocalGit, "git", observe_push)
    result_branch = owner.publish()
    assert result_branch == "assist-result/" + server_result
    assert len(pushes) == 2
    assert pushes[0][-1] == server_result + ":refs/heads/assist/thread"
    assert "--force" not in " ".join(pushes[0])
    assert pushes[1][-1] == server_result + ":refs/heads/" + result_branch
    assert git("rev-parse", "refs/heads/assist/thread", cwd=source) != server_result
    git("fetch", "origin", result_branch, cwd=phone)
    git("-c", "user.name=Phone", "-c", "user.email=phone@localhost",
        "merge", "--no-ff", "FETCH_HEAD", cwd=phone)
    combined = git("rev-parse", "HEAD", cwd=phone)
    git("push", "origin", "assist/thread", cwd=phone)
    owner.apply_prepare(LocalSandbox(), owner.plan_prepare())
    assert identity(str(server))[1] == combined
    assert (server / "server.txt").read_text() == "server\n"
    assert (server / "during.txt").read_text() == "during\n"


def test_noop_turn_and_remote_retry_without_model(bound_thread):
    owner, source, server, _ = bound_thread
    owner.apply_prepare(LocalSandbox(), owner.plan_prepare())
    assert owner.publish() is None
    desired = commit(server, "retained.txt", "saved\n")
    # A previous push failed; the next top-level preflight republishes the
    # existing commit without invoking any model or altering its bytes.
    owner.apply_prepare(LocalSandbox(), owner.plan_prepare())
    assert git("rev-parse", "refs/heads/assist/thread", cwd=source) == desired


def test_new_thread_publishes_at_main_before_no_change_turn(
        repositories, tmp_path, monkeypatch):
    source, server, _ = repositories
    git("push", "origin", ":assist/thread", cwd=server)
    directory = tmp_path / "new-thread"
    directory.mkdir()
    from assist.browser.manager import BrowserManager
    monkeypatch.setattr(BrowserManager, "confirm_owner_stopped", lambda *args, **kwargs: False)
    monkeypatch.setenv("ASSIST_DOMAINS", str(source))
    bind(str(directory), str(source))
    authorize_branch(str(directory), str(server))
    publish_initial_branch(str(directory), str(server))
    assert git("rev-parse", "refs/heads/assist/thread", cwd=source) == identity(str(server))[1]
    owner = ThreadGit(str(directory), str(server), (str(source),))
    assert owner.plan_prepare().remote == identity(str(server))[1]


def test_empty_web_thread_publishes_its_configured_branch(
        repositories, tmp_path, monkeypatch):
    source, _, _ = repositories
    from assist.browser.manager import BrowserManager
    from manage.web import threads
    thread_root = tmp_path / "threads"
    thread_root.mkdir()
    monkeypatch.setattr(threads.MANAGER, "root_dir", str(thread_root))
    monkeypatch.setattr(threads, "DOMAINS", [str(source)])
    monkeypatch.setenv("ASSIST_DOMAINS", str(source))
    monkeypatch.setattr(BrowserManager, "confirm_owner_stopped", lambda *args, **kwargs: False)
    response = asyncio.run(threads.create_thread(str(source), "deepagents", None))
    tid = response.headers["location"].removeprefix("/thread/")
    worktree = threads.MANAGER.thread_default_working_dir(tid)
    branch, revision = identity(worktree)
    assert branch != "main"
    assert git("rev-parse", "refs/heads/" + branch, cwd=source) == revision


def test_new_thread_does_not_advance_an_existing_remote_branch(
        repositories, tmp_path, monkeypatch):
    source, server, _ = repositories
    old_remote = git("rev-parse", "refs/heads/assist/thread", cwd=source)
    commit(server, "later.txt", "new main tip\n")
    git("push", "origin", "HEAD:main", cwd=server)
    directory = tmp_path / "new-thread"
    directory.mkdir()
    from assist.browser.manager import BrowserManager
    monkeypatch.setattr(BrowserManager, "confirm_owner_stopped", lambda *args, **kwargs: False)
    monkeypatch.setenv("ASSIST_DOMAINS", str(source))
    bind(str(directory), str(source))
    authorize_branch(str(directory), str(server))
    with pytest.raises(GitSyncError, match="already names different work"):
        publish_initial_branch(str(directory), str(server))
    assert git("rev-parse", "refs/heads/assist/thread", cwd=source) == old_remote


def test_unconfirmed_browser_generation_is_a_git_hold(bound_thread, monkeypatch):
    owner, _, server, _ = bound_thread
    from assist.browser.manager import BrowserManager, BrowserUnavailable
    def unavailable(*_args, **_kwargs):
        raise BrowserUnavailable("generation scan is incomplete")
    monkeypatch.setattr(BrowserManager, "confirm_owner_stopped", unavailable)
    lifecycle = ThreadGitLifecycle(owner, str(server), (str(server.parent), "thread"))
    with pytest.raises(GitSyncError, match="generation needs verification"):
        with lifecycle._host_fence():
            pass


def test_server_dirty_work_is_not_overwritten_by_phone_push(bound_thread):
    owner, _, server, phone = bound_thread
    (server / "unsaved.txt").write_text("local bytes\n")
    commit(phone, "published.txt", "published\n")
    git("push", "origin", "assist/thread", cwd=phone)
    before = (server / "unsaved.txt").read_bytes()
    plan = owner.plan_prepare()
    with pytest.raises(Exception, match="uncommitted changes"):
        owner.apply_prepare(LocalSandbox(), plan)
    assert (server / "unsaved.txt").read_bytes() == before


def test_dirty_retained_commit_cannot_publish_before_preflight(bound_thread, monkeypatch):
    owner, source, server, _ = bound_thread
    commit(server, "retained.txt", "committed result\n")
    (server / "unsaved.txt").write_text("user draft\n")
    original_remote = git("rev-parse", "refs/heads/assist/thread", cwd=source)
    lifecycle = ThreadGitLifecycle(owner, str(server))
    import assist.git_sync as git_sync
    monkeypatch.setattr(lifecycle, "_verify_clean",
                        lambda _: git_sync.require_clean(LocalSandbox()))
    with pytest.raises(Exception, match="uncommitted changes"):
        lifecycle.prepare(None)
    assert git("rev-parse", "refs/heads/assist/thread", cwd=source) == original_remote
    assert (server / "unsaved.txt").read_text() == "user draft\n"


def test_unmerged_index_cannot_be_committed_or_published(bound_thread, tmp_path):
    owner, source, server, _ = bound_thread
    commit(server, "README", "thread side\n")
    published = git("rev-parse", "refs/heads/assist/thread", cwd=source)
    local = git("rev-parse", "HEAD", cwd=server)
    main = tmp_path / "main"
    git("clone", "-b", "main", source, main)
    commit(main, "README", "main side\n")
    git("push", "origin", "main", cwd=main)
    git("fetch", "origin", "main", cwd=server)
    merge = subprocess.run(["git", "-c", "user.name=Test", "-c",
                            "user.email=test@localhost", "merge", "--no-edit",
                            "origin/main"],
                           cwd=server, capture_output=True, check=False)
    assert merge.returncode != 0
    unmerged = git("ls-files", "-u", cwd=server)
    assert unmerged

    with pytest.raises(GitSyncError, match="needs reconciliation"):
        owner.commit(LocalSandbox(), "must not publish conflict markers")

    assert git("ls-files", "-u", cwd=server) == unmerged
    assert git("rev-parse", "HEAD", cwd=server) == local
    assert git("rev-parse", "refs/heads/assist/thread", cwd=source) == published


def test_resolved_merge_can_finish_with_both_parents(bound_thread, tmp_path):
    owner, source, server, _ = bound_thread
    thread_tip = commit(server, "README", "thread side\n")
    main = tmp_path / "main"
    git("clone", "-b", "main", source, main)
    main_tip = commit(main, "README", "main side\n")
    git("push", "origin", "main", cwd=main)
    git("fetch", "origin", "main", cwd=server)
    merge = subprocess.run(["git", "-c", "user.name=Test", "-c",
                            "user.email=test@localhost", "merge", "--no-edit",
                            "origin/main"],
                           cwd=server, capture_output=True, check=False)
    assert merge.returncode != 0
    assert git("ls-files", "-u", cwd=server)
    (server / "README").write_text("thread and main side\n")
    git("add", "README", cwd=server)
    assert not git("ls-files", "-u", cwd=server)

    owner.commit(LocalSandbox(), "resolved merge")

    assert git("rev-list", "--parents", "-n", "1", "HEAD", cwd=server).split() == [
        git("rev-parse", "HEAD", cwd=server), thread_tip, main_tip,
    ]


def test_prepare_holds_same_tree_ref_rewrite_after_sandbox_check(bound_thread, monkeypatch):
    owner, source, server, _ = bound_thread
    original = identity(str(server))[1]
    tree = git("rev-parse", original + "^{tree}", cwd=server)
    rewritten = git("-c", "user.name=Test", "-c", "user.email=test@localhost",
                    "commit-tree", tree, "-p", original, "-m", "late hook", cwd=server)
    lifecycle = ThreadGitLifecycle(owner, str(server))
    import assist.git_sync as git_sync
    monkeypatch.setattr(lifecycle, "_host_fence", nullcontext)
    monkeypatch.setattr(lifecycle, "_backend", lambda _: LocalSandbox())
    monkeypatch.setattr(lifecycle, "_verify_clean",
                        lambda _: git_sync.require_clean(LocalSandbox()))
    monkeypatch.setattr(lifecycle, "_cleanup",
                        lambda _: git("update-ref", "refs/heads/assist/thread",
                                      rewritten, original, cwd=server))
    with pytest.raises(GitSyncError, match="changed after sandbox teardown"):
        lifecycle.prepare(None)
    assert identity(str(server))[1] == rewritten
    assert git("rev-parse", "refs/heads/assist/thread", cwd=source) == original


def test_rewritten_local_tip_cannot_replace_divergent_published_ref(bound_thread, monkeypatch):
    owner, source, server, _ = bound_thread
    original = identity(str(server))[1]
    tree = git("rev-parse", original + "^{tree}", cwd=server)
    rewritten = git("-c", "user.name=Test", "-c", "user.email=test@localhost",
                    "commit-tree", tree, "-m", "unrelated", cwd=server)
    git("update-ref", "refs/heads/assist/thread", rewritten, original, cwd=server)
    lifecycle = ThreadGitLifecycle(owner, str(server))
    monkeypatch.setattr(lifecycle, "_host_fence", nullcontext)
    lifecycle.resume()
    original_git = LocalGit.git
    pushes = []

    def observe_push(host, *arguments, **options):
        if arguments[0] == "push":
            pushes.append(arguments)
        return original_git(host, *arguments, **options)

    monkeypatch.setattr(LocalGit, "git", observe_push)
    with pytest.raises(GitSyncError, match="Previous committed result"):
        owner.plan_prepare()
    assert pushes[0][-1] == rewritten + ":refs/heads/assist/thread"
    assert "--force" not in " ".join(pushes[0])
    assert git("rev-parse", "refs/heads/assist/thread", cwd=source) == original
    assert git("rev-parse", "refs/heads/assist-result/" + rewritten, cwd=source) == rewritten


def test_rejected_thread_push_without_remote_divergence_keeps_result_unpublished(
        bound_thread):
    owner, source, server, _ = bound_thread
    desired = commit(server, "server.txt", "saved result\n")
    hook = source / "hooks" / "pre-receive"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o700)
    with pytest.raises(GitSyncError, match="not verified"):
        owner.publish()
    assert identity(str(server))[1] == desired
    assert git("rev-parse", "refs/heads/assist/thread", cwd=source) != desired
    assert git("for-each-ref", "--format=%(refname)", "refs/heads/assist-result",
               cwd=source) == ""


def test_child_handoff_keeps_parent_base_and_holds_partial_edits(bound_thread, monkeypatch):
    owner, source, server, phone = bound_thread
    original = identity(str(server))[1]
    later = commit(phone, "phone.txt", "phone while child ran\n")
    git("push", "origin", "assist/thread", cwd=phone)
    lifecycle = ThreadGitLifecycle(owner, str(server))
    import assist.git_sync as git_sync
    monkeypatch.setattr(lifecycle, "_verify_clean",
                        lambda _: git_sync.require_clean(LocalSandbox()))
    monkeypatch.setattr(lifecycle, "_host_fence", nullcontext)
    lifecycle.handoff(None)
    assert identity(str(server))[1] == original
    assert git("rev-parse", "refs/heads/assist/thread", cwd=source) == later
    (server / "partial.txt").write_text("failed child draft\n")
    with pytest.raises(Exception, match="uncommitted changes"):
        lifecycle.handoff(None)
    assert (server / "partial.txt").read_text() == "failed child draft\n"
    assert identity(str(server))[1] == original


def test_merge_uses_published_history_only_and_preserves_checkout(
        bound_thread, tmp_path, monkeypatch):
    owner, source, server, phone = bound_thread
    thread_tip = commit(server, "published.txt", "thread\n")
    assert owner.publish() is None
    (server / "uncommitted.txt").write_text("server draft\n")
    phone_draft = (phone / "phone-draft.txt")
    phone_draft.write_text("phone draft\n")
    before_index = (server / ".git" / "index").read_bytes()
    main_client = tmp_path / "main-client"
    git("clone", "--no-hardlinks", "-b", "main", source, main_client)
    main_tip = commit(main_client, "main.txt", "main\n")
    git("push", "origin", "main", cwd=main_client)

    lifecycle = ThreadGitLifecycle(owner, str(server), (str(tmp_path), "thread"))
    monkeypatch.setattr(lifecycle, "_host_fence", nullcontext)
    monkeypatch.setattr(lifecycle, "_backend", lambda _: LocalSandbox())
    monkeypatch.setattr(lifecycle, "_cleanup", lambda _: None)
    assert lifecycle.merge_and_push() == "Merged published thread assist/thread"
    merged = git("rev-parse", "refs/heads/main", cwd=source)
    assert merged not in {thread_tip, main_tip}
    assert git("merge-base", "--is-ancestor", thread_tip, merged, cwd=source) == ""
    assert git("merge-base", "--is-ancestor", main_tip, merged, cwd=source) == ""
    assert git("rev-parse", "refs/heads/assist/thread", cwd=source) == thread_tip
    assert identity(str(server))[1] == thread_tip
    assert (server / "uncommitted.txt").read_bytes() == b"server draft\n"
    assert phone_draft.read_bytes() == b"phone draft\n"
    assert (server / ".git" / "index").read_bytes() == before_index
    assert git("cat-file", "-e", merged + "^{commit}", cwd=server) == ""
    assert [change.path for change in git_diff_main(str(server), merged)] == [
        "uncommitted.txt"]


def test_bound_review_diff_rechecks_metadata_without_external_helper(repositories, tmp_path):
    _source, server, _phone = repositories
    base = git("rev-parse", "main", cwd=server)
    head = commit(server, "README", "changed\n")
    initial = git_diff_main(str(server), base, head)
    assert any("+changed" in change.diff for change in initial)

    marker = tmp_path / "external-helper-ran"
    git("config", "diff.external", f"sh -c 'touch {marker}'", cwd=server)
    attributes = server / ".git" / "info" / "attributes"
    attributes.write_text("README -diff\n")
    changed = git_diff_main(str(server), base, head)
    assert changed != initial
    assert not marker.exists()
    assert git("status", "--porcelain", cwd=server) == ""


def test_bound_review_diff_has_output_cap(repositories, monkeypatch):
    _source, server, _phone = repositories
    base = git("rev-parse", "main", cwd=server)
    head = commit(server, "README", "changed\n")
    monkeypatch.setattr("assist.domain_manager._REVIEW_DIFF_BYTES", 64)

    with pytest.raises(RuntimeError, match="Git review diff"):
        git_diff_main(str(server), base, head)


def test_bound_review_snapshot_rechecks_same_oid_metadata_without_domain_manager(
        bound_thread, monkeypatch):
    _owner, _source, server, _phone = bound_thread
    base = git("rev-parse", "main", cwd=server)
    head = commit(server, "README", "changed\n")
    monkeypatch.setattr(review.MANAGER, "thread_dir",
                        lambda _tid: str(server.parent / "thread"))
    monkeypatch.setattr(review.MANAGER, "thread_default_working_dir",
                        lambda _tid: str(server))
    monkeypatch.setattr(review, "_review_base", lambda _tid: base)

    original, _changes = review._review_snapshot("thread", None)
    (server / ".git" / "info" / "attributes").write_text("README -diff\n")
    changed, _changes = review._review_snapshot("thread", None)

    assert original["base_oid"] == changed["base_oid"] == base
    assert original["head_oid"] == changed["head_oid"] == head
    assert original["diff_digest"] != changed["diff_digest"]


def test_merge_conflict_leaves_main_and_thread_unchanged(bound_thread, tmp_path):
    owner, source, server, _ = bound_thread
    commit(server, "README", "thread\n")
    owner.publish()
    thread_tip = git("rev-parse", "refs/heads/assist/thread", cwd=source)
    main_client = tmp_path / "main-client"
    git("clone", "--no-hardlinks", "-b", "main", source, main_client)
    main_tip = commit(main_client, "README", "main\n")
    git("push", "origin", "main", cwd=main_client)
    with pytest.raises(Exception, match="conflicted"):
        owner.plan_merge_main()
    assert git("rev-parse", "refs/heads/main", cwd=source) == main_tip
    assert git("rev-parse", "refs/heads/assist/thread", cwd=source) == thread_tip


def test_merge_import_failure_does_not_publish_main(bound_thread):
    owner, source, server, _ = bound_thread
    commit(server, "thread.txt", "thread\n")
    owner.publish()
    original = git("rev-parse", "refs/heads/main", cwd=source)
    plan = owner.plan_merge_main()
    with pytest.raises(GitSyncError, match="restricted sandbox"):
        owner.import_merge(None, plan)
    assert git("rev-parse", "refs/heads/main", cwd=source) == original


def test_merge_confirmation_refuses_newer_published_tip(bound_thread, tmp_path):
    owner, source, server, phone = bound_thread
    commit(server, "thread.txt", "thread\n")
    owner.publish()
    observed = git("rev-parse", "refs/heads/assist/thread", cwd=source)
    main = git("rev-parse", "refs/heads/main", cwd=source)
    git("pull", "--ff-only", "origin", "assist/thread", cwd=phone)
    commit(phone, "phone.txt", "later\n")
    git("push", "origin", "assist/thread", cwd=phone)
    with pytest.raises(GitSyncError, match="changed"):
        owner.plan_merge_main(observed)
    assert git("rev-parse", "refs/heads/main", cwd=source) == main


def test_merge_confirmation_reports_deleted_published_branch_as_stale(bound_thread):
    owner, source, server, _ = bound_thread
    commit(server, "thread.txt", "thread\n")
    owner.publish()
    observed = git("rev-parse", "refs/heads/assist/thread", cwd=source)
    main = git("rev-parse", "refs/heads/main", cwd=source)
    git("update-ref", "-d", "refs/heads/assist/thread", cwd=source)
    with pytest.raises(GitExpectedRefChangedError, match="changed"):
        owner.plan_merge_main(observed)
    assert git("rev-parse", "refs/heads/main", cwd=source) == main


def test_merge_confirmation_reports_thread_move_during_fetch_as_stale(
        bound_thread, monkeypatch):
    owner, source, server, phone = bound_thread
    commit(server, "thread.txt", "thread\n")
    owner.publish()
    observed = git("rev-parse", "refs/heads/assist/thread", cwd=source)
    main = git("rev-parse", "refs/heads/main", cwd=source)
    git("pull", "--ff-only", "origin", "assist/thread", cwd=phone)
    commit(phone, "phone.txt", "later\n")
    original = LocalGit.git
    moved = False

    def move_before_fetch(host, *arguments, **options):
        nonlocal moved
        if arguments and arguments[0] == "fetch" and not moved:
            moved = True
            git("push", "origin", "assist/thread", cwd=phone)
        return original(host, *arguments, **options)

    monkeypatch.setattr(LocalGit, "git", move_before_fetch)
    with pytest.raises(GitExpectedRefChangedError, match="changed"):
        owner.plan_merge_main(observed)
    assert moved
    assert git("rev-parse", "refs/heads/main", cwd=source) == main


def test_merge_teardown_failure_does_not_publish_main(
        bound_thread, tmp_path, monkeypatch):
    owner, source, server, _ = bound_thread
    commit(server, "thread.txt", "thread\n")
    owner.publish()
    original = git("rev-parse", "refs/heads/main", cwd=source)
    lifecycle = ThreadGitLifecycle(owner, str(server), (str(tmp_path), "thread"))
    monkeypatch.setattr(lifecycle, "_host_fence", nullcontext)
    monkeypatch.setattr(lifecycle, "_backend", lambda _: LocalSandbox())

    def fail_cleanup(_):
        raise GitSyncError("Git sandbox teardown needs operator verification")

    monkeypatch.setattr(lifecycle, "_cleanup", fail_cleanup)
    with pytest.raises(GitSyncError, match="teardown"):
        lifecycle.merge_and_push()
    assert git("rev-parse", "refs/heads/main", cwd=source) == original


def test_merge_holds_when_published_thread_advances_during_import(
        bound_thread, tmp_path):
    owner, source, server, phone = bound_thread
    commit(server, "thread.txt", "thread\n")
    owner.publish()
    original_main = git("rev-parse", "refs/heads/main", cwd=source)
    plan = owner.plan_merge_main()
    owner.import_merge(LocalSandbox(), plan)
    git("pull", "--ff-only", "origin", "assist/thread", cwd=phone)
    commit(phone, "phone.txt", "later\n")
    git("push", "origin", "assist/thread", cwd=phone)
    with pytest.raises(GitExpectedRefChangedError, match="changed"):
        owner.publish_merge(plan)
    assert git("rev-parse", "refs/heads/main", cwd=source) == original_main


@pytest.mark.parametrize("ending", ["success", "error", "cancel"])
def test_shared_child_publishes_files_only_after_parent_writer_stops(
        bound_thread, tmp_path, monkeypatch, ending):
    from types import SimpleNamespace
    from assist.browser import authority, manager as browser
    from assist.run_service import RunService
    from assist.sandbox_manager import SandboxManager
    from assist.thread_queue import ThreadAffinityQueue
    from manage.web import threads, phone_api
    owner, source, server, _phone = bound_thread
    monkeypatch.setenv("ASSIST_DOMAINS", str(source))
    service = RunService(str(tmp_path))
    authority.mark_new_thread(str(tmp_path), "thread")
    parent = service.create("thread", "general-agent", "Complete the task", user_origin=True)
    service.claim("thread", parent.id)
    service.transition("thread", parent.id, "interrupted")
    service.create("thread", "general-agent", None, work_id=parent.work_id,
                   resume=True, user_event_id=parent.id)
    child = service.create("sub-shared", "delegate-agent", "Write findings", mode="child",
                           parent_thread_id="thread", parent_run_id=parent.id, dispatch_key="shared")
    container = SimpleNamespace(id="shared-writer")
    backend = SimpleNamespace(container=container)
    session = browser.BrowserSession(
        "thread", parent.id, str(server), str(tmp_path),
        browser.BrowserUserRequest(parent.id, parent.work_id, parent.text, parent.admission_sequence),
        work_id=parent.work_id, sandbox_backend=backend,
        sandbox_generation=container.id, run_service=service)
    session.paused = True
    session.identity = browser._ContainerIdentity(str(tmp_path), "172.20.0.2", container.id)
    with authority.fence(str(tmp_path), "thread") as state:
        state.begin(parent.id, parent.admission_sequence)
        state.add_generation(parent.id, container.id)
    containers = {str(server): container}
    monkeypatch.setattr(SandboxManager, "_containers", containers)
    monkeypatch.setattr(SandboxManager, "_generation_owners",
                        {container.id: (str(tmp_path), "thread", parent.id)})
    monkeypatch.setattr(SandboxManager, "_egress_client_ips", {})
    monkeypatch.setattr(browser.BrowserManager, "_sessions", {"thread": session})
    monkeypatch.setattr(browser, "_bounded_cli", lambda *_a, **_k: b"")
    monkeypatch.setattr(browser, "_sandbox_generations", lambda *_a: set())
    monkeypatch.setattr(browser, "_kill_container_confirmed", lambda _g: None)
    monkeypatch.setattr(browser, "forget_client", lambda *_a: None)
    monkeypatch.setattr(browser, "disarm_sandbox_browser", lambda *_a: None)
    monkeypatch.setattr("assist.sandbox_manager.confirm_generation_stopped", lambda _g: None)
    monkeypatch.setattr(threads.MANAGER, "root_dir", str(tmp_path))
    monkeypatch.setattr(threads.MANAGER, "thread_dir", lambda tid: str(tmp_path / tid))
    monkeypatch.setattr(threads.MANAGER, "thread_default_working_dir", lambda _t: str(server))
    monkeypatch.setattr(threads, "_runs", lambda: service)
    monkeypatch.setattr(threads, "THREAD_QUEUE", ThreadAffinityQueue())
    monkeypatch.setattr(threads, "EGRESS_STORE", None)
    monkeypatch.setattr(threads, "_complete_child_handoff", lambda _r: None)
    monkeypatch.setattr(threads, "_dispatch_pending_after", lambda *_a: None)
    monkeypatch.setattr(threads, "_get_sandbox_backend", lambda *_a, **_k:
                        pytest.fail("child must borrow, not replace execution"))
    host_git = LocalGit.git
    publications = []

    def checked_host_git(host, *args, **kwargs):
        assert not containers, "credentialed Git reached a live shared writer"
        if args[0] == "push":
            publications.append(args)
        return host_git(host, *args, **kwargs)

    monkeypatch.setattr(LocalGit, "git", checked_host_git)

    def message(_text):
        assert not session.paused
        (server / "child-findings.txt").write_text("child file effect\n")
        return "findings complete; publication belongs to parent boundary"

    monkeypatch.setattr(threads.MANAGER, "get", lambda *_a, **_k: SimpleNamespace(message=message))
    original = git("rev-parse", "refs/heads/assist/thread", cwd=source)
    threads._execute_child_run(child)
    assert service.get(child.thread_id, child.id).status == "success"
    assert "Git publication is pending" in service.get(child.thread_id, child.id).result
    assert publications == []
    assert git("rev-parse", "refs/heads/assist/thread", cwd=source) == original
    assert session.paused and containers
    if ending == "cancel":
        monkeypatch.setattr(threads, "_queue_browser_revocation", lambda *_a: None)
        monkeypatch.setattr(threads, "_set_status", lambda *_a, **_k: None)
        monkeypatch.setattr(phone_api.state, "_get_status", lambda _t: {"stage": "paused"})
        monkeypatch.setattr(phone_api, "_thread_dir", lambda _t: str(tmp_path / "thread"))
        monkeypatch.setattr(phone_api.RUN_STREAMS, "finish", lambda *_a: None)
        code, _result = phone_api._cancel_logical_run("thread", parent.id)
        assert code == 202
        assert threads._drain_held_browser_events("thread")
        assert not containers
        assert service.get("thread", parent.id).cancel_cleanup == "complete"
        assert (server / "child-findings.txt").read_text() == "child file effect\n"
        from assist.git_sync import GitDirtyWorktreeError, require_clean
        with pytest.raises(GitDirtyWorktreeError):
            require_clean(LocalSandbox())
        assert publications == []
        assert git("rev-parse", "refs/heads/assist/thread", cwd=source) == original
        return
    browser.BrowserManager.cleanup("thread", session)
    SandboxManager.cleanup(str(server), container)
    assert not containers
    monkeypatch.setattr(ThreadGitLifecycle, "_backend", lambda *_a: LocalSandbox())
    monkeypatch.setattr(ThreadGitLifecycle, "_cleanup", lambda *_a: None)
    monkeypatch.setattr(ThreadGitLifecycle, "_verify_clean", lambda *_a: None)
    lifecycle = ThreadGitLifecycle(owner, str(server), (str(tmp_path), "thread"), parent.id)
    if ending == "error":
        with pytest.raises(RuntimeError, match="synthetic parent failure"):
            with lifecycle.preserve_on_error(None):
                raise RuntimeError("synthetic parent failure")
        assert publications == []
        assert git("show", "HEAD:child-findings.txt", cwd=server) == "child file effect"
        # Existing next-turn preparation republishes the saved commit without
        # re-executing either the child or the browser submission.
        owner.plan_prepare()
    else:
        assert lifecycle.finish_visible("Complete shared parent and child files", None) is None
    assert publications
    assert git("show", "refs/heads/assist/thread:child-findings.txt", cwd=source) == "child file effect"
