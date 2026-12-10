"""Native attachment ownership and handback without a model or desktop."""
import threading
from types import SimpleNamespace

import pytest

from assist import hermes_display as display
from assist.hermes_runtime import _Turn, HermesRuntimeManager


def take_over(manager):
    pending = display.control(manager, 'thread', 'takeover', 'generation')
    assert pending['state'] == 'pending' and pending['attachment'] is None
    return display.control(manager, 'thread', 'status', 'generation', pending['viewer'])


@pytest.fixture
def owned(tmp_path, monkeypatch):
    events = []
    relay = SimpleNamespace(result=None, stopped=False, parked=True, condition=threading.Condition(),
                            human_epoch=1, handoff_epoch=0,
                            request_pause=lambda **kw: events.append(('pause', kw)))
    turn = _Turn('work', str(tmp_path), tmp_path, relay, 'run', ('root', 'thread'))
    turn.backend = SimpleNamespace(container=SimpleNamespace(id='generation'))
    turn.paused = True
    manager = HermesRuntimeManager()
    manager.turns['thread'] = turn
    def command(_turn, action, **values):
        events.append((action, values))
        if action == 'acquire':
            return {'lease': {'epoch': len(events), 'holder': 'human'}}
        if action == 'release':
            return {'lease': {'holder': 'agent'}}
        assert action == 'stream'
        return SimpleNamespace(close=lambda: events.append(('drained', values)))
    monkeypatch.setattr(display, 'native_command', command)
    return manager, turn, events


def test_return_drains_input_before_release_and_lost_ack_retry_is_safe(owned):
    manager, turn, events = owned
    first = take_over(manager)
    display.attach(manager, 'thread', first['attachment'])
    run = SimpleNamespace(id='other-run', thread_id='thread')
    assert display.defer(manager, run)
    result = display.control(manager, 'thread', 'return', 'generation', first['viewer'])
    assert result == {'state': 'returned', 'waiting': [('other-run', 'thread')]}
    assert [event[0] for event in events][-2:] == ['drained', 'release']
    assert turn.human is None
    assert turn.relay.handoff_epoch == turn.relay.human_epoch
    assert display.control(manager, 'thread', 'return', 'generation', first['viewer']) == {
        'state': 'returned', 'waiting': []}
    assert [event[0] for event in events].count('release') == 1


@pytest.mark.parametrize('reopen', [False, True])
def test_failed_acquisition_keeps_acknowledged_viewer_able_to_return(owned, monkeypatch, reopen):
    manager, turn, events = owned
    command = display.native_command
    def unavailable(turn, action, **values):
        if action == 'acquire':
            raise display.NativeDisplayUnavailable('Native browser screen is unavailable')
        return command(turn, action, **values)
    monkeypatch.setattr(display, 'native_command', unavailable)
    if reopen:
        turn.paused = False
        previous = display.control(manager, 'thread', 'takeover', 'generation')
        turn.paused = True
        with pytest.raises(display.NativeDisplayUnavailable, match='screen is unavailable'):
            display.control(manager, 'thread', 'status', 'generation', previous['viewer'])
    pending = display.control(manager, 'thread', 'takeover', 'generation')
    assert pending['state'] == 'pending' and pending['viewer'] == turn.human.viewer
    with pytest.raises(display.NativeDisplayUnavailable, match='screen is unavailable'):
        display.control(manager, 'thread', 'status', 'generation', pending['viewer'])
    assert display.control(manager, 'thread', 'return', 'generation', pending['viewer'])['state'] == 'returned'
    assert turn.human is None
    assert events[-1] == ('release', {'viewer': pending['viewer'], 'epoch': None})


def test_reopening_evicts_old_viewer_and_consumed_attachment(owned):
    manager, turn, events = owned
    first = take_over(manager)
    display.attach(manager, 'thread', first['attachment'])
    with pytest.raises(display.NativeDisplayUnavailable):
        display.attach(manager, 'thread', first['attachment'])
    second = take_over(manager)
    assert second['viewer'] != first['viewer']
    assert any(event[0] == 'drained' for event in events)
    with pytest.raises(display.NativeDisplayUnavailable):
        display.control(manager, 'thread', 'return', 'generation', first['viewer'])
    assert turn.human.viewer == second['viewer']


def test_generation_and_finished_fences_precede_native_calls(owned):
    manager, turn, events = owned
    with pytest.raises(display.NativeDisplayUnavailable):
        display.control(manager, 'thread', 'takeover', 'previous-generation')
    turn.finished.set()
    with pytest.raises(display.NativeDisplayUnavailable):
        display.control(manager, 'thread', 'takeover', 'generation')
    assert events == []


def test_expired_attachment_cannot_open_native_stream(owned, monkeypatch):
    manager, turn, events = owned
    first = take_over(manager)
    turn.human.attachment_at -= 31
    with pytest.raises(display.NativeDisplayUnavailable):
        display.attach(manager, 'thread', first['attachment'])
    assert all(event[0] != 'stream' for event in events)


def test_prepared_request_gets_handoff_context_without_mutating_native_history(monkeypatch):
    import sys
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("native_worker",
        Path(__file__).parents[1] / "assist/hermes_runtime/worker.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    monkeypatch.setitem(sys.modules, 'agent.prompt_builder', SimpleNamespace(
        steer_user_row=lambda text: {'role': 'user', 'content': '[steer] ' + text,
                                     'display_kind': 'steer'}))
    prepared = {'messages': [{'role': 'user', 'content': 'continue the existing task'}],
                'model': 'fixture'}
    unchanged, event = worker._handoff_request(prepared, 0, 'first-work')
    assert unchanged is prepared and event is None
    replacement, event = worker._handoff_request(prepared, 1, 'first-work')
    assert len(prepared['messages']) == 1
    assert replacement['messages'][:-1] == prepared['messages']
    assert replacement['messages'][-1] == {'role': 'user', 'content': '[steer] ' + event}
    assert 'Observe the current browser' in event
    assert worker._handoff_request(replacement, 1, 'first-work') == (replacement, None)
    later, event = worker._handoff_request(replacement, 2, 'first-work')
    assert len(later['messages']) == 3 and 'handoff first-work/2' in event
    # A later invocation reloads this history but restarts its human epoch.
    next_turn, event = worker._handoff_request(later, 1, 'second-work')
    assert len(next_turn['messages']) == 4 and 'handoff second-work/1' in event
    assert worker._handoff_request(next_turn, 1, 'second-work') == (next_turn, None)


def test_idle_stream_leaves_request_and_cleanup_workers_available(monkeypatch):
    import asyncio
    from manage.web import native_browser as route
    from starlette.websockets import WebSocketDisconnect, WebSocketState
    entered, closed = threading.Event(), threading.Event()
    stream = SimpleNamespace(read=lambda: (entered.set(), closed.wait(3), b'')[-1],
                             close=closed.set)
    monkeypatch.setenv('ASSIST_PHONE_API_TOKEN', 'synthetic-token')
    monkeypatch.setattr(route, '_thread_dir', lambda _tid: '/synthetic')
    monkeypatch.setattr(route.hermes_display, 'attach', lambda *_args: stream)
    monkeypatch.setattr(route.hermes_display, 'detach', lambda *_args: stream.close())

    async def scenario():
        disconnect = asyncio.Event()
        capacity = asyncio.Semaphore(1)
        async def short_work(function, *args):
            async with capacity:
                return await asyncio.to_thread(function, *args)
        monkeypatch.setattr(route, 'run_in_threadpool', short_work)
        class Socket:
            headers = {'authorization': 'Bearer synthetic-token', 'x-browser-attachment': 'token'}
            client_state = application_state = WebSocketState.CONNECTED
            async def accept(self): pass
            async def receive_bytes(self):
                await disconnect.wait()
                self.client_state = WebSocketState.DISCONNECTED
                raise WebSocketDisconnect(1000)
            async def close(self, **kwargs):
                self.application_state = WebSocketState.DISCONNECTED
        task = asyncio.create_task(route.native_stream('thread', Socket()))
        try:
            assert await asyncio.to_thread(entered.wait, 1)
            assert await asyncio.wait_for(short_work(lambda: 'healthy'), .5) == 'healthy'
            disconnect.set()
            await asyncio.wait_for(task, 2)
            assert closed.is_set()
        finally:
            closed.set()
            disconnect.set()
            await asyncio.gather(task, return_exceptions=True)
    asyncio.run(scenario())


def test_failed_retirement_revokes_offer_control_and_unredeemed_attachment(owned, monkeypatch):
    manager, turn, events = owned
    turn.relay.stopped = False
    turn.relay.stop_admission = lambda: setattr(turn.relay, 'stopped', True)
    turn.screen_path = 'retained-native-socket'
    monkeypatch.setattr(display.Path, 'is_socket', lambda _path: True)
    def unavailable_cleanup(*_args):
        raise RuntimeError('fixture stop unconfirmed')
    manager.sandboxes = SimpleNamespace(cleanup_verified=unavailable_cleanup)
    first = take_over(manager)
    assert display.offer(manager, 'thread') is not None
    with pytest.raises(RuntimeError, match='fixture stop unconfirmed'):
        manager.stop('thread')
    assert manager.turns['thread'] is turn and turn.backend is not None
    previous = list(events)
    with pytest.raises(display.NativeDisplayUnavailable):
        display.attach(manager, 'thread', first['attachment'])
    with pytest.raises(display.NativeDisplayUnavailable):
        display.control(manager, 'thread', 'status', 'generation', first['viewer'])
    assert display.offer(manager, 'thread') is None
    assert events == previous, 'A canceled retained generation cannot run another display helper'


def test_pending_viewer_return_releases_unacknowledged_native_acquisition(owned, monkeypatch):
    manager, turn, events = owned
    turn.paused = False
    pending = display.control(manager, 'thread', 'takeover', 'generation')
    turn.paused = True
    original = display.native_command
    holder = {'value': 'agent'}
    def command(turn, action, **values):
        if action == 'acquire':
            holder['value'] = 'human'
            raise display.NativeDisplayUnavailable('fixture lost acquisition acknowledgment')
        if action == 'release':
            assert values == {'viewer': pending['viewer'], 'epoch': None}
            holder['value'] = 'agent'
        return original(turn, action, **values)
    monkeypatch.setattr(display, 'native_command', command)
    with pytest.raises(display.NativeDisplayUnavailable, match='lost acquisition'):
        display.control(manager, 'thread', 'status', 'generation', pending['viewer'])
    assert turn.human.epoch is None and holder['value'] == 'human'
    display.control(manager, 'thread', 'return', 'generation', pending['viewer'])
    assert holder['value'] == 'agent', 'Return must reconcile an acquisition whose response was lost'


def test_retained_model_resume_serializes_with_native_takeover(owned):
    manager, turn, _events = owned
    container = turn.backend.container
    manager.sandboxes = SimpleNamespace(current_container=lambda _work: container)
    observed = []
    class Resumed(Exception): pass
    def resume():
        def takeover():
            if manager.lock.acquire(blocking=False):
                try:
                    display.control(manager, 'thread', 'takeover', 'generation')
                finally:
                    manager.lock.release()
        contender = threading.Thread(target=takeover)
        contender.start()
        contender.join(1)
        assert not contender.is_alive()
        observed.append(turn.human is not None)
        raise Resumed()
    turn.relay.resume = resume
    run = SimpleNamespace(thread_id='thread', work_id='work', resume=True)
    with pytest.raises(Resumed):
        manager.run_slice(run, work_dir=turn.work_dir, agent_dir='fixture',
                          thread_scope=turn.thread_scope, handle=None, admitted=lambda: True)
    assert observed == [False], 'A concurrent takeover cannot own the browser at model resume'


@pytest.mark.parametrize('retirement_fails', [False, True])
def test_failed_stream_drain_still_attempts_exact_container_retirement(owned, retirement_fails):
    manager, turn, events = owned
    def drain():
        raise display.NativeDisplayUnavailable('fixture helper drain unconfirmed')
    stream = SimpleNamespace(close=drain)
    turn.human = display.HumanControl(stream=stream)
    turn.relay.stop_admission = lambda: setattr(turn.relay, 'stopped', True)
    turn.relay.close = lambda: events.append(('relay-closed', None))
    container = turn.backend.container
    retired = []
    def cleanup(work_dir, captured):
        retired.append((work_dir, captured))
        if retirement_fails:
            raise RuntimeError('fixture container retirement unconfirmed')
    manager.sandboxes = SimpleNamespace(cleanup_verified=cleanup)
    if retirement_fails:
        with pytest.raises(RuntimeError, match='container retirement'):
            manager.stop('thread')
        assert manager.turns['thread'] is turn and turn.human.stream is stream
        assert turn.backend.container is container and turn.relay.stopped
    else:
        manager.stop('thread')
        assert 'thread' not in manager.turns and turn.human.stream is None
    assert retired == [(turn.work_dir, container)]


@pytest.mark.parametrize('cancel_accept', [False, True])
def test_failed_websocket_accept_detaches_consumed_stream(monkeypatch, cancel_accept):
    import asyncio
    from manage.web import native_browser as route
    from starlette.websockets import WebSocketState
    stream = object()
    detached = []
    monkeypatch.setenv('ASSIST_PHONE_API_TOKEN', 'synthetic-token')
    monkeypatch.setattr(route, '_thread_dir', lambda _tid: '/synthetic')
    monkeypatch.setattr(route.hermes_display, 'attach', lambda *_args: stream)
    monkeypatch.setattr(route.hermes_display, 'detach', lambda *_args: detached.append(_args[-1]))
    async def scenario():
        entered = asyncio.Event()
        class Socket:
            headers = {'authorization': 'Bearer synthetic-token', 'x-browser-attachment': 'token'}
            client_state = application_state = WebSocketState.CONNECTING
            async def accept(self):
                entered.set()
                if cancel_accept:
                    await asyncio.Event().wait()
                raise RuntimeError('fixture acceptance failed')
            async def close(self, **kwargs):
                self.application_state = WebSocketState.DISCONNECTED
        task = asyncio.create_task(route.native_stream('thread', Socket()))
        await asyncio.wait_for(entered.wait(), 1)
        if cancel_accept:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel_accept else RuntimeError):
            await task
        assert detached == [stream]
    asyncio.run(scenario())


@pytest.mark.parametrize('registered', [False, True])
def test_unheld_dispatch_does_not_wait_for_unrelated_runtime_lock(registered):
    manager = HermesRuntimeManager()
    if registered:
        manager.turns['thread'] = SimpleNamespace(human=None)
    completed = threading.Event()
    result = []
    def dispatch():
        result.append(display.defer(manager, SimpleNamespace(id='run', thread_id='thread')))
        completed.set()
    worker = threading.Thread(target=dispatch)
    try:
        with manager.lock:
            worker.start()
            assert completed.wait(1), 'Unrelated native operations must not block unheld dispatch'
    finally:
        worker.join(2)
    assert result == [False]


@pytest.mark.parametrize('replacement', [None, display.HumanControl()])
def test_defer_rechecks_current_owner_under_lock(owned, replacement):
    manager, turn, _events = owned
    previous = display.HumanControl()
    turn.human = previous
    class ChangingOwner:
        def __enter__(self): turn.human = replacement
        def __exit__(self, *_): pass
    manager.lock = ChangingOwner()
    run = SimpleNamespace(id='run', thread_id='thread')
    assert display.defer(manager, run) is (replacement is not None)
    assert not previous.held_runs
    if replacement is not None:
        assert list(replacement.held_runs) == [('run', 'thread')]


@pytest.mark.parametrize('registered', [False, True])
def test_unavailable_offer_does_not_wait_for_unrelated_runtime_lock(registered):
    manager = HermesRuntimeManager()
    if registered:
        manager.turns['thread'] = SimpleNamespace(backend=None)
    completed = threading.Event()
    result = []
    def snapshot():
        result.append(display.offer(manager, 'thread'))
        completed.set()
    worker = threading.Thread(target=snapshot)
    try:
        with manager.lock:
            worker.start()
            assert completed.wait(1), 'An unavailable offer cannot delay an unrelated snapshot'
    finally:
        worker.join(2)
    assert result == [None]


@pytest.mark.parametrize('removed', [False, True])
def test_available_offer_rechecks_generation_under_lock(owned, monkeypatch, removed):
    manager, turn, _events = owned
    turn.screen_path = 'fixture-screen'
    monkeypatch.setattr(display.Path, 'is_socket', lambda _path: True)
    class RetiringGeneration:
        def __enter__(self):
            if removed:
                manager.turns.pop('thread')
            else:
                turn.backend = None
        def __exit__(self, *_): pass
    manager.lock = RetiringGeneration()
    assert display.offer(manager, 'thread') is None


@pytest.mark.parametrize('attachment_fails', [False, True])
def test_cancel_during_attachment_drains_worker_result_despite_repeated_cancel(monkeypatch, attachment_fails):
    import asyncio
    from manage.web import native_browser as route
    from starlette.websockets import WebSocketState
    entered, release = threading.Event(), threading.Event()
    draining, drained = threading.Event(), threading.Event()
    stream = object()
    detached = []
    def attach(*_):
        entered.set()
        assert release.wait(3)
        if attachment_fails:
            raise display.NativeDisplayUnavailable('fixture attachment unavailable')
        return stream
    def detach(*args):
        detached.append(args[-1])
        draining.set()
        assert drained.wait(3)
    monkeypatch.setenv('ASSIST_PHONE_API_TOKEN', 'synthetic-token')
    monkeypatch.setattr(route, '_thread_dir', lambda _tid: '/synthetic')
    monkeypatch.setattr(route.hermes_display, 'attach', attach)
    monkeypatch.setattr(route.hermes_display, 'detach', detach)
    async def scenario():
        class Socket:
            headers = {'authorization': 'Bearer synthetic-token', 'x-browser-attachment': 'token'}
            client_state = application_state = WebSocketState.CONNECTING
            async def accept(self): pytest.fail('Cancelled acquisition cannot accept')
            async def close(self, **kwargs):
                self.application_state = WebSocketState.DISCONNECTED
        task = asyncio.create_task(route.native_stream('thread', Socket()))
        try:
            assert await asyncio.to_thread(entered.wait, 1)
            task.cancel()
            await asyncio.sleep(0)  # Deliver cancellation before the second request.
            task.cancel()
            release.set()
            if not attachment_fails:
                assert await asyncio.to_thread(draining.wait, 1)
                task.cancel()  # Cleanup itself cannot be abandoned either.
            drained.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
            assert detached == ([] if attachment_fails else [stream])
        finally:
            release.set()
            drained.set()
            await asyncio.gather(task, return_exceptions=True)
    asyncio.run(scenario())


@pytest.mark.parametrize('failed_accept', [False, True])
@pytest.mark.parametrize('cleanup_fails', [False, True])
def test_cancel_while_native_cleanup_waits_for_shared_capacity(monkeypatch, failed_accept, cleanup_fails):
    import asyncio
    import anyio
    from starlette.concurrency import run_in_threadpool
    from starlette.websockets import WebSocketDisconnect, WebSocketState
    from manage.web import native_browser as route
    detached = []
    stream = SimpleNamespace(read=lambda: b'', write=lambda _data: None)
    monkeypatch.setenv('ASSIST_PHONE_API_TOKEN', 'synthetic-token')
    monkeypatch.setattr(route, '_thread_dir', lambda _tid: '/synthetic')
    monkeypatch.setattr(route.hermes_display, 'attach', lambda *_args: stream)
    def detach(*args):
        detached.append(args[-1])
        if cleanup_fails:
            raise RuntimeError('fixture cleanup failed')
    monkeypatch.setattr(route.hermes_display, 'detach', detach)
    async def scenario():
        limiter = anyio.to_thread.current_default_thread_limiter()
        capacity = limiter.total_tokens
        limiter.total_tokens = 1
        borrower = object()
        queued = asyncio.Event()
        borrowed = False
        async def offload(function, *args):
            if function is route.hermes_display.detach:
                queued.set()
                return await run_in_threadpool(function, *args)
            return function(*args)
        monkeypatch.setattr(route, 'run_in_threadpool', offload)
        class Socket:
            headers = {'authorization': 'Bearer synthetic-token', 'x-browser-attachment': 'token'}
            client_state = application_state = WebSocketState.CONNECTING
            async def accept(self):
                nonlocal borrowed
                await limiter.acquire_on_behalf_of(borrower)
                borrowed = True
                if failed_accept:
                    raise RuntimeError('fixture acceptance failed')
                self.client_state = self.application_state = WebSocketState.CONNECTED
            async def receive_bytes(self):
                self.client_state = WebSocketState.DISCONNECTED
                raise WebSocketDisconnect(1000)
            async def close(self, **_kwargs):
                self.application_state = WebSocketState.DISCONNECTED
        task = asyncio.create_task(route.native_stream('thread', Socket()))
        try:
            await asyncio.wait_for(queued.wait(), 2)
            task.cancel()
            await asyncio.sleep(0)  # Deliver cancellation while worker admission is blocked.
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done(), 'Cancellation abandoned the registered stream cleanup'
            limiter.release_on_behalf_of(borrower)
            borrowed = False
            with pytest.raises(RuntimeError if cleanup_fails else asyncio.CancelledError):
                await asyncio.wait_for(task, 3)
            assert detached == [stream]
        finally:
            if borrowed:
                limiter.release_on_behalf_of(borrower)
            limiter.total_tokens = capacity
            await asyncio.gather(task, return_exceptions=True)
    asyncio.run(scenario())


@pytest.mark.parametrize('takeover_first', [False, True])
def test_wait_timeout_and_takeover_share_exact_generation_fence(owned, monkeypatch, takeover_first):
    manager, turn, _events = owned
    run = SimpleNamespace(thread_id='thread', work_id=turn.work_id, id='pending')
    entered, release, competing = threading.Event(), threading.Event(), threading.Event()
    outcomes = []
    command = display.native_command
    def acquire(*args, **kwargs):
        if takeover_first:
            entered.set()
            assert release.wait(2)
        return command(*args, **kwargs)
    def stop(tid):
        entered.set()
        assert release.wait(2)
        manager.turns.pop(tid)
    monkeypatch.setattr(display, 'native_command', acquire)
    monkeypatch.setattr(manager, 'stop', stop)
    def takeover():
        competing.set()
        try:
            outcomes.append(take_over(manager)['state'])
        except display.NativeDisplayUnavailable:
            outcomes.append('retired')
    def timeout():
        competing.set()
        outcomes.append(display.stop_waiting_work(manager, run))
    first = threading.Thread(target=takeover if takeover_first else timeout)
    second = threading.Thread(target=timeout if takeover_first else takeover)
    first.start()
    assert entered.wait(2)
    competing.clear()
    second.start()
    assert competing.wait(2)
    release.set()
    first.join(2)
    second.join(2)
    assert not first.is_alive() and not second.is_alive()
    assert set(outcomes) == ({'human', None} if takeover_first else {True, 'retired'})
    assert ('thread' in manager.turns) == takeover_first


def test_timeout_fence_keeps_unrelated_work_and_explicit_human_stop(owned, monkeypatch):
    manager, turn, _events = owned
    stopped = []
    monkeypatch.setattr(manager, 'stop', lambda tid: stopped.append(tid))
    assert display.stop_waiting_work(manager, SimpleNamespace(
        thread_id='thread', work_id='other', id='stale')) is False
    assert stopped == []
    display.control(manager, 'thread', 'takeover', 'generation')
    assert manager.stop_work('thread', turn.work_id) is True
    assert stopped == ['thread']
