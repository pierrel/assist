"""CPU-only reproduction of repeated child-error/completion/relaunch work."""
import pytest

from assist.thread_queue import ThreadAffinityQueue, ThreadHoldExpired, job_budget
from manage.web import threads
from tests.test_fair_scheduling_integration import wired
from tests.test_browser_handoff import handoff_host


def test_completion_relaunch_cannot_reset_original_job_budget(monkeypatch, tmp_path):
    monkeypatch.setattr(threads.MANAGER, 'root_dir', str(tmp_path))
    monkeypatch.setattr(threads, '_dispatch_pending_after', lambda *a, **k: None)
    threads.MANAGER.reserve('music')
    threads.MANAGER.reserve('healthy')
    root = threads._create_run('music', 'Find upcoming music events', origin='scheduled')
    healthy = threads._create_run('healthy', 'A quick unrelated question')
    store = threads._runs()
    queue = ThreadAffinityQueue()
    limit = threads.JOB_ACTIVE_LIMIT_MS
    assert limit == 28_800_000
    parent = root
    partial = tmp_path / 'music' / 'partial.txt'
    partial.write_text('Verified findings so far')

    clock = [0.0]
    monkeypatch.setattr("assist.thread_queue.time.monotonic", lambda: clock[0])

    def hold(run, elapsed):
        with job_budget(lambda: store.job_remaining_ms(run, limit),
                        lambda actual: store.charge_job(run, actual)):
            with queue.acquire(run.thread_id) as handle:
                # Advance this exact exclusive hold without sleeping or mocking
                # the queue, store, inheritance or completion producer.
                clock[0] += elapsed / 1000

    holds_ms = [5_400_000] * 5 + [1_800_000]
    for index, active_ms in enumerate(holds_ms):
        child = threads._create_run(
            f'sub-child{index}', 'research', mode='child',
            parent_thread_id='music', parent_run_id=parent.id,
            dispatch_key=f'child-{index}')
        assert child.job_root == root.job_root
        hold(child, active_ms)
        store.claim(child.thread_id, child.id)
        failed = store.transition(child.thread_id, child.id, 'error',
                                  error='child belongs to an earlier execution lifetime')
        parent = threads._complete_child_handoff(failed)
        if index < len(holds_ms) - 1:
            assert parent.job_root == root.job_root
    assert parent is None
    with pytest.raises(ThreadHoldExpired, match='Original job'):
        hold(child, 0)
    hold(healthy, 1)
    assert store.get('healthy', healthy.id).job_active_ms < limit
    assert partial.read_text() == 'Verified findings so far'
    assert len(store.scan_children()) == len(holds_ms)
    assert store.get('music', root.id).job_active_ms == limit


def test_stop_cancels_only_its_pending_descendants_and_preserves_approval(monkeypatch, tmp_path):
    monkeypatch.setattr(threads.MANAGER, 'root_dir', str(tmp_path))
    threads.MANAGER.reserve('parent')
    root = threads._create_run('parent', 'research', origin='system')
    store = threads._runs()
    child = threads._create_run('sub-pending', 'research', mode='child',
                               parent_thread_id='parent', parent_run_id=root.id,
                               dispatch_key='pending')
    approval = threads._create_run('sub-approval', 'research', mode='child',
                                  parent_thread_id='parent', parent_run_id=root.id,
                                  dispatch_key='approval')
    store.claim(approval.thread_id, approval.id)
    store.transition(approval.thread_id, approval.id, 'awaiting_approval')
    unrelated = threads._create_run('parent', 'new independent request')
    store.charge_job(root, 100)
    assert store.stop_exhausted_job(root, 100, 'budget exhausted') is not None
    assert store.get(child.thread_id, child.id).status == 'cancelled'
    assert store.get(approval.thread_id, approval.id).status == 'awaiting_approval'
    assert store.get('parent', unrelated.id).status == 'pending'
    assert store.stop_exhausted_job(root, 100, 'budget exhausted') is None
    with pytest.raises(threads.InvalidRunTransition, match='Stopped agent work'):
        threads._create_run('sub-new', 'research', mode='child',
                            parent_thread_id='parent', parent_run_id=root.id,
                            dispatch_key='new')


def test_nested_holds_and_fairness_resumes_charge_only_active_time(monkeypatch, tmp_path):
    monkeypatch.setattr(threads.MANAGER, 'root_dir', str(tmp_path))
    threads.MANAGER.reserve('parent')
    root = threads._create_run('parent', 'research')
    store = threads._runs()
    queue = ThreadAffinityQueue()
    clock = [0.0]
    monkeypatch.setattr('assist.thread_queue.time.monotonic', lambda: clock[0])
    with job_budget(lambda: store.job_remaining_ms(root, 1000),
                    lambda elapsed: store.charge_job(root, elapsed)):
        with queue.acquire('parent'):
            clock[0] += .02
            with queue.acquire('parent'):
                clock[0] += .03
        # This simulates arbitrary queued/approval time outside the actual hold.
        clock[0] += 9 * 60 * 60
        store.claim('parent', root.id)
        store.transition('parent', root.id, 'interrupted')
        successor = threads._create_run('parent', None, resume=True, work_id=root.work_id)
        assert successor.job_root == root.job_root
        with queue.acquire('parent'):
            clock[0] += .04
    assert store.get('parent', root.id).job_active_ms == pytest.approx(90)


def test_expired_job_notifies_and_redispatches_unrelated_work(monkeypatch, tmp_path):
    monkeypatch.setattr(threads.MANAGER, 'root_dir', str(tmp_path))
    threads.MANAGER.reserve('parent')
    root = threads._create_run('parent', 'research', origin='system')
    same_job = threads._create_run('parent', 'completion', job_source=root,
                                   origin='task-completion')
    unrelated = threads._create_run('parent', 'independent scheduled job', origin='system')
    store = threads._runs()
    dispatched = []
    notifications = []
    monkeypatch.setattr(threads, '_defer_to_browser_viewer', lambda run: False)
    monkeypatch.setattr(threads, '_runs_before_browser_reset', lambda runs: runs)
    monkeypatch.setattr(threads, '_mark_urgent', lambda tid, reason: notifications.append((tid, reason)))
    monkeypatch.setattr(threads, '_dispatch_pending_after', lambda tid, *a: dispatched.append(
        next((run.id for run in store.list(tid) if run.status == 'pending'), None)))
    monkeypatch.setattr(threads, '_notify_turn_observers', lambda *a: pytest.fail('duplicate completion'))
    monkeypatch.setattr(threads, '_execute_deep_run', lambda run, **kw: store.charge_job(run, threads.JOB_ACTIVE_LIMIT_MS + 1))
    threads._set_status('parent', 'queued', pending_run_id=unrelated.id)
    threads._execute_run_active(root.id, 'parent')
    assert store.get('parent', same_job.id).status == 'cancelled'
    assert store.get('parent', unrelated.id).status == 'pending'
    assert threads._get_status('parent')['stage'] == 'queued'
    assert dispatched == [unrelated.id]
    assert notifications == [('parent', threads._JOB_STOP_REASON)]
    threads._execute_run_active(root.id, 'parent')
    assert len(notifications) == 1


def test_expiry_after_tool_cannot_start_another_model_call():
    from assist.middleware.thread_queue_middleware import ThreadQueueMiddleware
    queue = ThreadAffinityQueue()
    with queue.acquire('parent') as handle:
        handle.expired = True
        with pytest.raises(ThreadHoldExpired):
            ThreadQueueMiddleware().before_model({}, None)


@pytest.mark.parametrize('same_job', [True, False])
def test_stop_closes_only_exact_job_retained_execution(monkeypatch, tmp_path, same_job):
    from types import SimpleNamespace
    from assist.browser.manager import BrowserManager, BrowserSession
    monkeypatch.setattr(threads.MANAGER, 'root_dir', str(tmp_path))
    threads.MANAGER.reserve('parent')
    root = threads._create_run('parent', 'research', origin='system')
    other = threads._create_run('parent', 'independent request')
    owner = root if same_job else other
    container = SimpleNamespace(id='exact-retained-generation')
    session = BrowserSession('parent', owner.id, str(tmp_path / 'parent'), str(tmp_path),
                             None, work_id=owner.work_id, sandbox_generation=container.id,
                             sandbox_backend=SimpleNamespace(container=container),
                             run_service=threads._runs())
    session.paused = True
    monkeypatch.setattr(BrowserManager, '_sessions', {'parent': session})
    stopped = []
    monkeypatch.setattr(threads.SandboxManager, 'cleanup', lambda wd, expected: stopped.append(expected))
    monkeypatch.setattr(threads, '_execute_deep_run',
                        lambda run, **kw: threads._runs().charge_job(run, threads.JOB_ACTIVE_LIMIT_MS + 1))
    monkeypatch.setattr(threads, '_dispatch_pending_after', lambda *a: None)
    threads._execute_run_active(root.id, 'parent')
    if same_job:
        assert session.closed
        assert stopped == [container]
        assert BrowserManager.current_session('parent') is None
    else:
        assert not session.closed
        assert stopped == []
        assert BrowserManager.current_session('parent') is session


def test_actual_queue_handoff_observes_the_previous_jobs_durable_charge(monkeypatch, tmp_path):
    import threading
    from assist.middleware.thread_queue_middleware import ThreadQueueMiddleware
    monkeypatch.setattr(threads.MANAGER, 'root_dir', str(tmp_path))
    threads.MANAGER.reserve('parent')
    root = threads._create_run('parent', 'research')
    store = threads._runs()
    queue = ThreadAffinityQueue()
    clock = [0.0]
    monkeypatch.setattr('assist.thread_queue.time.monotonic', lambda: clock[0])
    queued = threading.Event()
    outcomes = []

    def competitor():
        with job_budget(lambda: store.job_remaining_ms(root, 20),
                        lambda elapsed: store.charge_job(root, elapsed)):
            try:
                with queue.acquire('child', on_state_change=lambda stage: queued.set() if stage == 'queued' else None):
                    outcomes.append('incorrectly executed')
            except ThreadHoldExpired:
                outcomes.append('budget refused')

    with job_budget(lambda: store.job_remaining_ms(root, 20),
                    lambda elapsed: store.charge_job(root, elapsed)):
        with queue.acquire('parent') as handle:
            worker = threading.Thread(target=competitor)
            worker.start()
            assert queued.wait(2)
            clock[0] += .03
            queue._on_cap(handle)
            assert handle.expired
            assert queue.current_handle() is handle
            assert outcomes == []
            with pytest.raises(ThreadHoldExpired):
                ThreadQueueMiddleware().before_model({}, None)
    worker.join(2)
    assert not worker.is_alive()
    assert outcomes == ['budget refused']
    assert store.get('parent', root.id).job_active_ms == pytest.approx(30)


def test_child_dispatch_exhausts_job_with_durable_reasoned_notification(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace
    monkeypatch.setattr(threads.MANAGER, 'root_dir', str(tmp_path))
    threads.MANAGER.reserve('parent')
    workdir = tmp_path / 'workspace'
    workdir.mkdir()
    monkeypatch.setattr(threads.MANAGER, 'thread_default_working_dir', lambda tid: str(workdir))
    root = threads._create_run('parent', 'Find upcoming music events', origin='system')
    store = threads._runs()
    store.claim('parent', root.id)
    store.transition('parent', root.id, 'success', result='Initial findings')
    child = threads._create_run('sub-result', 'research', mode='child',
                                parent_thread_id='parent', parent_run_id=root.id,
                                dispatch_key='result')
    healthy = threads._create_run('parent', 'Independent scheduled job', origin='system')
    clock = [0.0]
    monkeypatch.setattr('assist.thread_queue.time.monotonic', lambda: clock[0])
    monkeypatch.setattr(threads, 'JOB_ACTIVE_LIMIT_MS', 10)
    monkeypatch.setattr(threads, 'THREAD_QUEUE', ThreadAffinityQueue())
    monkeypatch.setattr(threads, '_get_sandbox_backend', lambda *a, **kw: None)
    monkeypatch.setattr(threads, '_get_domain_manager', lambda *a: None)
    monkeypatch.setattr(threads.SandboxManager, 'cleanup', lambda *a, **kw: None)

    def message(text):
        clock[0] += .02
        (workdir / 'partial.txt').write_text('Verified child findings')
        return 'Verified child findings'

    monkeypatch.setattr(threads.MANAGER, 'get', lambda *a, **kw: SimpleNamespace(message=message))
    dispatched = []
    monkeypatch.setattr(threads._RESUME_SCHEDULER, 'submit', lambda rid, tid, **kw: dispatched.append(rid))
    threads._execute_run(child.id, child.thread_id)
    assert store.get(child.thread_id, child.id).status == 'success'
    assert store.get(child.thread_id, child.id).result == 'Verified child findings'
    assert store.get('parent', root.id).job_stopped
    assert not any(run.origin == 'task-completion' for run in store.list('parent'))
    assert (workdir / 'partial.txt').read_text() == 'Verified child findings'
    marker = json.loads((tmp_path / 'parent' / 'urgent_response').read_text())
    assert marker['reason'] == threads._JOB_STOP_REASON
    assert not marker['phone_ack']
    assert healthy.id in dispatched


def test_unavailable_budget_releases_unstarted_queue_reservation():
    queue = ThreadAffinityQueue()
    def unavailable():
        raise RuntimeError('store unavailable')
    with job_budget(unavailable, lambda ms: pytest.fail('no hold was admitted')):
        with pytest.raises(RuntimeError, match='store unavailable'):
            with queue.acquire('parent'):
                pytest.fail('model work was admitted')
    assert queue.current_handle() is None
    with queue.acquire('unrelated'):
        pass


@pytest.mark.parametrize('decision_type', ['approve', 'reject'])
def test_stopped_job_cannot_accept_an_unexecutable_approval(monkeypatch, tmp_path, decision_type):
    monkeypatch.setattr(threads.MANAGER, 'root_dir', str(tmp_path))
    threads.MANAGER.reserve('parent')
    root = threads._create_run('parent', 'Prepare a message')
    store = threads._runs()
    store.claim('parent', root.id)
    action = {'name': 'send_email', 'args': {'to': 'sam@example.test', 'body': 'hello'}}
    card = store.publish_approval('parent', root.id, action=action,
                                  requests=[action], proposal={}, interrupt_id='interrupt')
    store.charge_job(root, 100)
    store.stop_exhausted_job(root, 100, 'budget exhausted')
    before = store.list('parent')
    decision = {'type': decision_type}
    with pytest.raises(threads.InvalidRunTransition, match='saved approval cannot execute'):
        store.accept_approval('parent', card.id, decision, [decision])
    assert store.list('parent') == before
    saved = store.approval('parent', card.id)
    assert saved.state == 'pending'
    assert saved.decision is None
    assert saved.blocked_reason == 'budget exhausted'
    assert store.unfinished_approval_continuation('parent') is None


def test_productive_research_lower_bound_remains_below_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(threads.MANAGER, 'root_dir', str(tmp_path))
    threads.MANAGER.reserve('research')
    root = threads._create_run('research', 'Research this week’s events', origin='system')
    store = threads._runs()
    # Prior productive research recorded this carried-active lower bound,
    # rounded up to the next millisecond; final uncarried holds were excluded.
    productive_active_ms = 23_631_243
    store.charge_job(root, productive_active_ms)
    assert store.job_remaining_ms(root, threads.JOB_ACTIVE_LIMIT_MS) == 5_168_757
    assert store.stop_exhausted_job(root, threads.JOB_ACTIVE_LIMIT_MS, 'limit') is None
    child = threads._create_run('sub-next', 'research', mode='child',
                               parent_thread_id='research', parent_run_id=root.id,
                               dispatch_key='next')
    assert child.job_root == root.job_root
    assert child.status == 'pending'
    assert not store.get('research', root.id).job_stopped


def test_deleted_original_job_releases_queue_and_retires_child(monkeypatch, tmp_path):
    from types import SimpleNamespace
    monkeypatch.setattr(threads.MANAGER, 'root_dir', str(tmp_path))
    threads.MANAGER.reserve('parent')
    root = threads._create_run('parent', 'research')
    child = threads._create_run('sub-running', 'research', mode='child',
                               parent_thread_id='parent', parent_run_id=root.id,
                               dispatch_key='running')
    store = threads._runs()
    store.claim(child.thread_id, child.id)
    monkeypatch.setattr(threads, '_HERMES_RUNTIME', SimpleNamespace(retire=lambda tid: None))
    monkeypatch.setattr('assist.browser.manager._sandbox_generations', lambda *a: set())
    monkeypatch.setattr('assist.browser.manager._bounded_cli', lambda *a, **kw: b'')
    queue = ThreadAffinityQueue()
    with job_budget(lambda: store.job_remaining_ms(child, threads.JOB_ACTIVE_LIMIT_MS),
                    lambda elapsed: store.charge_job(child, elapsed)):
        with queue.acquire(child.thread_id):
            threads._delete_thread_and_children('parent')
            assert not (tmp_path / 'parent').exists()
            assert (tmp_path / child.thread_id).exists()
    assert queue.current_handle() is None
    with queue.acquire('unrelated'):
        pass
    completed = store.transition(child.thread_id, child.id, 'success', result='partial')
    assert threads._complete_child_handoff(completed) is None
    assert not (tmp_path / child.thread_id).exists()


@pytest.mark.parametrize('parked_state', ['interrupted', 'awaiting_approval'])
@pytest.mark.parametrize('expires_at_admission', [False, True])
def test_startup_skips_exhausted_child_resumption(monkeypatch, tmp_path, parked_state, expires_at_admission):
    from assist.egress.store import EgressRequest, EgressStore, EgressWaiter, request_key
    monkeypatch.setattr(threads.MANAGER, 'root_dir', str(tmp_path))
    monkeypatch.setattr(threads.MESSAGE_BACKLOG, '_root', str(tmp_path))
    threads.MANAGER.reserve('parent')
    root = threads._create_run('parent', 'research', origin='system')
    child = threads._create_run('sub-parked', 'research', mode='child',
                               parent_thread_id='parent', parent_run_id=root.id,
                               dispatch_key='parked')
    store = threads._runs()
    store.claim('parent', root.id)
    store.transition('parent', root.id, 'success')
    store.claim(child.thread_id, child.id)
    store.transition(child.thread_id, child.id, parked_state)
    egress = EgressStore(str(tmp_path / 'egress'))
    waiter = EgressWaiter(child.thread_id, child.id)
    if parked_state == 'awaiting_approval':
        egress.add_pending(EgressRequest('api.example.test', 443, 'research', 'parent',
                                        waiters=(waiter,), dispatch_main=False))
        egress.resolve(request_key('parent', 'api.example.test', 443), 'hour')
    monkeypatch.setattr(threads, 'EGRESS_STORE', egress)
    if expires_at_admission:
        original_create = threads._create_run
        def expire_then_create(*args, **kwargs):
            store.charge_job(root, threads.JOB_ACTIVE_LIMIT_MS)
            return original_create(*args, **kwargs)
        monkeypatch.setattr(threads, '_create_run', expire_then_create)
    else:
        store.charge_job(root, threads.JOB_ACTIVE_LIMIT_MS)
        store.stop_exhausted_job(root, threads.JOB_ACTIVE_LIMIT_MS, 'limit')
    submitted = []
    monkeypatch.setattr(threads._RESUME_SCHEDULER, 'submit', lambda rid, tid, **kw: submitted.append(rid))
    threads.queue_recovery_runs()
    assert child.id not in submitted
    assert store.list(child.thread_id) == [store.get(child.thread_id, child.id)]
    assert egress.resolved_waiters('parent') == []
    assert store.get(child.thread_id, child.id).status == parked_state


def test_old_handoff_preserves_running_successor_after_parent_deletion(monkeypatch, tmp_path):
    from types import SimpleNamespace
    monkeypatch.setattr(threads.MANAGER, 'root_dir', str(tmp_path))
    monkeypatch.setattr(threads, '_HERMES_RUNTIME', SimpleNamespace(retire=lambda tid: None))
    monkeypatch.setattr('assist.browser.manager._sandbox_generations', lambda *a: set())
    monkeypatch.setattr('assist.browser.manager._bounded_cli', lambda *a, **kw: b'')
    threads.MANAGER.reserve('parent')
    root = threads._create_run('parent', 'research')
    old = threads._create_run('sub-task', 'research', mode='child',
                             parent_thread_id='parent', parent_run_id=root.id,
                             dispatch_key='old')
    store = threads._runs()
    store.claim(old.thread_id, old.id)
    old = store.transition(old.thread_id, old.id, 'success', result='older result')
    active = threads._create_run('sub-task', None, mode='child', work_id=old.work_id,
                                parent_thread_id='parent', parent_run_id=root.id,
                                dispatch_key='resume', resume=True)
    store.claim(active.thread_id, active.id)
    threads._delete_thread_and_children('parent')
    assert threads._complete_child_handoff(old) is None
    assert store.get(active.thread_id, active.id).status == 'running'


@pytest.mark.parametrize('callback', ['_on_cap', '_on_tick'])
@pytest.mark.parametrize('rollback', [True, False])
def test_job_timer_uses_active_time_despite_wall_clock_adjustment(monkeypatch, callback, rollback):
    clock = {'wall': 10_000.0, 'active': 100.0}
    monkeypatch.setattr('assist.thread_queue.time.time', lambda: clock['wall'])
    monkeypatch.setattr('assist.thread_queue.time.monotonic', lambda: clock['active'])
    queue = ThreadAffinityQueue()
    charged = []
    with job_budget(lambda: 60_000, charged.append):
        with queue.acquire('job') as handle:
            clock['wall'] += -3600 if rollback else 3600
            clock['active'] += 61 if rollback else 1
            getattr(queue, callback)(handle)
            assert handle.expired is rollback
    assert charged == [61_000 if rollback else 1000]


def test_child_budget_stop_clears_only_its_real_fairness_projection(monkeypatch, wired):
    from types import SimpleNamespace
    tid, _calls = wired
    root = threads._create_run(tid, 'research', origin='system')
    child = threads._create_run('sub-active', 'research', mode='child',
                               parent_thread_id=tid, parent_run_id=root.id,
                               dispatch_key='active')
    threads._execute_run(root.id, tid)
    assert threads._get_status(tid)['stage'] == 'paused'
    assert threads._get_status(tid)['pending_run_id'] == root.id
    unrelated = threads._create_run(tid, 'independent scheduled request', origin='system')
    store = threads._runs()
    def finish(text):
        store.charge_job(root, threads.JOB_ACTIVE_LIMIT_MS)
        return 'partial findings'
    monkeypatch.setattr(threads.MANAGER, 'get', lambda *a, **kw: SimpleNamespace(message=finish))
    submitted = []
    monkeypatch.setattr(threads._RESUME_SCHEDULER, 'submit', lambda rid, tid, **kw: submitted.append(rid))
    threads._execute_run(child.id, child.thread_id)
    assert store.get(tid, unrelated.id).status == 'pending'
    assert threads._get_status(tid)['stage'] == 'error'
    assert unrelated.id in submitted


@pytest.mark.parametrize('foreign_projection', [False, True])
def test_budget_stop_preserves_other_or_unattributed_pause(monkeypatch, wired, foreign_projection):
    tid, _calls = wired
    root = threads._create_run(tid, 'research', origin='system')
    store = threads._runs()
    store.claim(tid, root.id)
    store.transition(tid, root.id, 'interrupted')
    threads._create_run(tid, None, work_id=root.work_id, resume=True)
    unrelated = threads._create_run(tid, 'independent scheduled request', origin='system')
    projection = {'pending_run_id': unrelated.id} if foreign_projection else {}
    threads._set_status(tid, 'paused', **projection)
    monkeypatch.setattr(threads, '_execute_deep_run',
                        lambda run, **kw: store.charge_job(run, threads.JOB_ACTIVE_LIMIT_MS))
    submitted = []
    monkeypatch.setattr(threads._RESUME_SCHEDULER, 'submit', lambda rid, tid, **kw: submitted.append(rid))
    threads._execute_run(root.id, tid)
    assert threads._get_status(tid) == {'stage': 'paused', **projection}
    assert store.get(tid, unrelated.id).status == 'pending'
    assert submitted == []



def test_child_admission_cannot_follow_completed_cancellation_sweep(monkeypatch, tmp_path):
    import threading
    monkeypatch.setattr(threads.MANAGER, 'root_dir', str(tmp_path))
    threads.MANAGER.reserve('parent')
    root = threads._create_run('parent', 'research')
    store = threads._runs()
    reached = threading.Event()
    proceed = threading.Event()
    original_create = store.create
    def staged_create(*args, **kwargs):
        reached.set()
        assert proceed.wait(2)
        return original_create(*args, **kwargs)
    monkeypatch.setattr(store, 'create', staged_create)
    outcomes = []
    def admit():
        try:
            outcomes.append(threads._create_run('sub-late', 'research', mode='child',
                parent_thread_id='parent', parent_run_id=root.id, dispatch_key='late'))
        except threads.InvalidRunTransition:
            outcomes.append('refused')
    worker = threading.Thread(target=admit)
    worker.start()
    assert reached.wait(2)
    store.charge_job(root, threads.JOB_ACTIVE_LIMIT_MS)
    store.stop_exhausted_job(root, threads.JOB_ACTIVE_LIMIT_MS, 'limit')
    proceed.set()
    worker.join(2)
    assert not worker.is_alive()
    assert outcomes == ['refused']
    assert not (tmp_path / 'sub-late').exists()


@pytest.mark.parametrize('decision_type', ['approve', 'reject'])
def test_exhausted_counter_refuses_approval_before_stop_flag(monkeypatch, tmp_path, decision_type):
    monkeypatch.setattr(threads.MANAGER, 'root_dir', str(tmp_path))
    threads.MANAGER.reserve('parent')
    root = threads._create_run('parent', 'prepare message')
    store = threads._runs()
    store.claim('parent', root.id)
    action = {'name': 'send_email', 'args': {'to': 'sam@example.test', 'body': 'hello'}}
    card = store.publish_approval('parent', root.id, action=action,
                                  requests=[action], proposal={}, interrupt_id='interrupt')
    store.charge_job(root, threads.JOB_ACTIVE_LIMIT_MS)
    assert not store.get('parent', root.id).job_stopped
    before = store.list('parent')
    decision = {'type': decision_type}
    with pytest.raises(threads.InvalidRunTransition):
        store.accept_approval('parent', card.id, decision, [decision])
    assert store.list('parent') == before
    assert store.approval('parent', card.id).decision is None


def test_parent_expiry_closes_owned_resources_through_real_process_message(monkeypatch, handoff_host):
    from types import SimpleNamespace
    from assist.browser.manager import BrowserManager, SandboxManager
    from assist.middleware.thread_queue_middleware import ThreadQueueMiddleware
    tid, rootdir, scheduler, stopped, notifications, faults = handoff_host
    root = threads._create_run(tid, 'Finish remaining research', user_origin=True)
    store = threads._runs()
    store.charge_job(root, threads.JOB_ACTIVE_LIMIT_MS - 60_000)
    held = []
    clock = [1000.0]
    monkeypatch.setattr('assist.thread_queue.time.monotonic', lambda: clock[0])
    def message(text):
        session = BrowserManager.current_session(tid)
        session._start()
        session.request_human(session.viewer_token, 'a' * 32)
        held.append(session)
        handle = threads.THREAD_QUEUE.current_handle()
        clock[0] += 61
        threads.THREAD_QUEUE._on_cap(handle)
        ThreadQueueMiddleware().before_model({}, None)
        pytest.fail('expired model boundary executed')
    monkeypatch.setattr(threads.MANAGER, 'get', lambda *a, **kw: SimpleNamespace(message=message, pending_reply=lambda: None))
    threads._execute_run(root.id, tid)
    assert len(held) == 1
    session = held[0]
    assert session.closed
    assert BrowserManager.current_session(tid) is None
    assert str(rootdir / tid) not in SandboxManager._containers
    assert stopped
    assert threads._get_status(tid)['stage'] == 'error'
    assert store.get(tid, root.id).status in {'error', 'timeout'}
    assert store.get(tid, root.id).job_stopped


@pytest.mark.parametrize('trigger', ['parent', 'child'])
def test_expiry_ends_actual_viewer_and_preserves_files(monkeypatch, handoff_host, trigger):
    from types import SimpleNamespace
    from assist.browser.manager import BrowserManager, BrowserUnavailable, SandboxManager
    from assist.thread_queue import ThreadPauseRequested
    from manage.web.browser_viewer import _control
    tid, rootdir, scheduler, stopped, notifications, faults = handoff_host
    partial = rootdir / tid / 'partial.txt'
    partial.write_text('Verified findings')
    if trigger == 'parent':
        test_parent_expiry_closes_owned_resources_through_real_process_message(monkeypatch, handoff_host)
    else:
        root = threads._create_run(tid, 'Synthetic research', user_origin=True)
        child = threads._create_run('sub-viewer', 'research', mode='child',
                                    parent_thread_id=tid, parent_run_id=root.id,
                                    dispatch_key='viewer-child')
        def pause(text):
            BrowserManager.current_session(tid)._start()
            raise ThreadPauseRequested('fairness')
        monkeypatch.setattr(threads.MANAGER, 'get', lambda *a, **kw: SimpleNamespace(message=pause, pending_reply=lambda: None))
        threads._execute_run(root.id, tid)
        session = BrowserManager.current_session(tid)
        assert session is not None and not session.closed
        def finish(text):
            session.request_human(session.viewer_token, 'a' * 32)
            threads._runs().charge_job(root, threads.JOB_ACTIVE_LIMIT_MS)
            return 'partial findings'
        monkeypatch.setattr(threads.MANAGER, 'get', lambda *a, **kw: SimpleNamespace(message=finish))
        threads._execute_run(child.id, child.thread_id)
        assert threads._runs().get(tid, root.id).job_stopped
        assert session.closed
        assert threads._runs().get(child.thread_id, child.id).status == 'success'
    assert BrowserManager.current_session(tid) is None
    assert str(rootdir / tid) not in SandboxManager._containers
    assert stopped
    assert partial.read_text() == 'Verified findings'
    assert threads._runs().list(tid)
    for action in ('status', 'key', 'return'):
        with pytest.raises(BrowserUnavailable, match='No live browser'):
            _control(tid, 'retired-token', {'action': action, 'client': 'a' * 32})
