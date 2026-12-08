"""Native attachment ownership and handback without a model or desktop."""
import threading
from types import SimpleNamespace

import pytest

from assist import hermes_display as display
from assist.hermes_runtime import _Turn, HermesRuntimeManager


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
    first = display.control(manager, 'thread', 'takeover', 'generation')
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


def test_reopening_evicts_old_viewer_and_consumed_attachment(owned):
    manager, turn, events = owned
    first = display.control(manager, 'thread', 'takeover', 'generation')
    display.attach(manager, 'thread', first['attachment'])
    with pytest.raises(display.NativeDisplayUnavailable):
        display.attach(manager, 'thread', first['attachment'])
    second = display.control(manager, 'thread', 'takeover', 'generation')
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
    first = display.control(manager, 'thread', 'takeover', 'generation')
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
    unchanged, event = worker._handoff_request(prepared, 0)
    assert unchanged is prepared and event is None
    replacement, event = worker._handoff_request(prepared, 1)
    assert len(prepared['messages']) == 1
    assert replacement['messages'][:-1] == prepared['messages']
    assert replacement['messages'][-1] == {'role': 'user', 'content': '[steer] ' + event}
    assert 'Observe the current browser' in event
    assert worker._handoff_request(replacement, 1) == (replacement, None)
    later, event = worker._handoff_request(replacement, 2)
    assert len(later['messages']) == 3 and 'handoff 2' in event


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
    first = display.control(manager, 'thread', 'takeover', 'generation')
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
