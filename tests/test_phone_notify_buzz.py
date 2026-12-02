"""Phone-only notify: durable urgent reason, exact acknowledgments and narrow tools."""
import json

import pytest
from fastapi.testclient import TestClient

from assist.events import notify as notify_mod
from assist import thread_manager
from manage.web import state, phone_api
from manage.web.app import app


@pytest.fixture
def phone_attention(tmp_path, monkeypatch):
    monkeypatch.setattr(state.MANAGER, 'root_dir', str(tmp_path))
    (tmp_path / 'thread-a').mkdir()
    state._URGENT.clear()
    state._NOTIFICATION_REVISIONS.clear()
    monkeypatch.setenv(phone_api.PHONE_API_TOKEN_ENV, 'synthetic-phone-token')
    monkeypatch.setattr(phone_api, '_APPROVAL_NOTIFICATION_FAILURES', set())
    monkeypatch.setattr(notify_mod, '_thread_id', lambda: 'thread-a')
    yield tmp_path
    state._URGENT.clear()
    state._NOTIFICATION_REVISIONS.clear()


def test_notify_queues_only_phone_reason_and_coalesces_until_open(phone_attention, monkeypatch):
    # Legacy settings must not restore a removed SMS fallback.
    monkeypatch.setenv('URGENT_SMS_RECIPIENT', '+15555550100')
    monkeypatch.setenv('URGENT_SMS_THREAD_URL_BASE', 'https://example.test')
    monkeypatch.setenv('ASSIST_SMS_OUTBOUND_URL', 'https://example.test/outbound/sms')
    monkeypatch.setenv('ASSIST_SMS_SECRET', 'synthetic-unused')
    outgoing = []
    monkeypatch.setattr('assist.events.reply.requests.post',
                        lambda *a, **k: outgoing.append((a, k)))
    notify = notify_mod.notify_tools(state._mark_urgent)[0]
    assert 'queued' in notify('Lease response needed before 4pm').lower()
    first = json.loads((phone_attention / 'thread-a' / 'urgent_response').read_text())
    assert first['reason'] == 'Lease response needed before 4pm'
    assert first['phone_ack'] is False
    assert 'pending' in notify('Lease response now needed before 3pm').lower()
    updated = json.loads((phone_attention / 'thread-a' / 'urgent_response').read_text())
    assert updated['id'] == first['id']
    assert updated['reason'] == 'Lease response now needed before 3pm'
    assert outgoing == []


def test_authenticated_attention_ack_preserves_urgent_and_rejects_old_cycle(phone_attention):
    state._mark_urgent('thread-a', 'Synthetic time-sensitive event')
    client = TestClient(app)
    assert client.get('/api/v1/phone/notifications').status_code == 401
    headers = {'Authorization': 'Bearer synthetic-phone-token'}
    response = client.get('/api/v1/phone/notifications', headers=headers)
    assert response.status_code == 200
    alert = response.json()['notifications'][0]
    assert alert['thread_id'] == 'thread-a'
    assert alert['reason'] == 'Synthetic time-sensitive event'
    path = f"/api/v1/phone/notifications/thread-a/{alert['id']}/ack"
    assert client.post(path, headers=headers).json()['acknowledged']
    assert state._has_urgent('thread-a')
    assert client.get('/api/v1/phone/notifications', headers=headers).json() == {'notifications': []}
    state._clear_urgent('thread-a')
    state._mark_urgent('thread-a', 'Another urgent cycle')
    newer = client.get('/api/v1/phone/notifications', headers=headers).json()['notifications'][0]
    assert newer['id'] != alert['id']
    assert client.post(path, headers=headers).json() == {'acknowledged': False}
    assert client.get('/api/v1/phone/notifications', headers=headers).json()['notifications'] == [newer]


def test_notify_requires_reason_and_reports_storage_failure(phone_attention, monkeypatch):
    notify = notify_mod.notify_tools(state._mark_urgent)[0]
    for reason in ('', '  ', 'x' * 201, 'bad\x1breason'):
        assert 'unavailable' in notify(reason).lower()
    assert not state._has_urgent('thread-a')
    assert not (phone_attention / 'thread-a' / 'urgent_response').exists()
    def unavailable(*args, **kwargs):
        raise OSError('synthetic private filesystem detail')
    monkeypatch.setattr(state, '_atomic_write', unavailable)
    result = notify('A useful bounded reason')
    assert 'unavailable' in result.lower()
    assert 'private filesystem' not in result
    assert not state._has_urgent('thread-a')


def test_sms_turn_only_gains_notify_not_owner_configuration_tools():
    names = {tool.__name__ for tool in thread_manager._web_triage_tools}
    assert names == {'send_reply', 'notify'}


def test_unacknowledged_first_batch_cannot_starve_later_threads(phone_attention):
    for index in range(20):
        tid = f'thread-{index:02d}'
        (phone_attention / tid).mkdir()
        state._mark_urgent(tid, 'Synthetic bounded attention')
    first = state._phone_notifications()['notifications']
    second = state._phone_notifications()['notifications']
    assert len(first) == len(second) == 16
    assert len({row['thread_id'] for row in first + second}) == 20


def test_maximum_unicode_reason_round_trips_pending_ack_and_readback(phone_attention):
    reason = '😀' * 200
    assert state._mark_urgent('thread-a', reason) == 'queued'
    pending = state._phone_notifications()['notifications']
    assert pending[0]['reason'] == reason
    alert_id = pending[0]['id']
    assert state._ack_phone_notification('thread-a', alert_id)['acknowledged']
    restored = state._phone_alert('thread-a')
    assert restored['reason'] == reason
    assert restored['id'] == alert_id and restored['phone_ack']


def test_legacy_badge_only_write_failure_remains_best_effort(phone_attention, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError('synthetic storage failure')
    monkeypatch.setattr(state, '_atomic_write', unavailable)
    state._mark_urgent('thread-a')
    assert state._has_urgent('thread-a')
    assert not (phone_attention / 'thread-a' / 'urgent_response').exists()

@pytest.mark.parametrize('unsafe', ['\x85', '\x9f', '\u2028', '\u2029'])
def test_phone_reason_rejects_c1_and_unicode_line_separators(phone_attention, unsafe):
    assert not notify_mod.valid_reason('Deadline' + unsafe + 'Act today')


def test_failed_urgent_unlink_preserves_active_cycle_and_reports_not_cleared(phone_attention, monkeypatch):
    state._mark_urgent('thread-a', 'First bounded reason')
    first = state._phone_alert('thread-a')
    state._ack_phone_notification('thread-a', first['id'])
    def unavailable(*args, **kwargs):
        raise PermissionError('synthetic transient unlink failure')
    with monkeypatch.context() as patch:
        patch.setattr(state.os, 'remove', unavailable)
        result = phone_api._open_thread('thread-a', None)
    assert result['cleared'] is False
    assert state._has_urgent('thread-a')
    assert state._phone_alert('thread-a')['id'] == first['id']
    assert state._clear_urgent('thread-a') is True
    assert state._mark_urgent('thread-a', 'Another bounded reason') == 'queued'
    assert state._phone_alert('thread-a')['id'] != first['id']


def test_approval_projection_discovers_unopened_threads_rotates_and_isolates_errors(phone_attention, monkeypatch):
    """Pending background cards coexist with notify and scan beyond the first page."""
    for index in range(40):
        (phone_attention / f'background-{index:02d}').mkdir()
    monkeypatch.setattr(phone_api, '_APPROVAL_NOTIFICATION_CURSOR', '')
    def collection(tid):
        if tid == 'background-00':
            raise phone_api.HTTPException(status_code=503)
        proposals = [] if tid == 'thread-a' else [
            {'kind': 'egress', 'state': 'pending', 'token': tid + '-token',
             'notification_id': phone_api._approval_notification_id(tid, {'kind': 'egress', 'token': tid + '-token'}),
             'created_at': '2001-01-01T00:00:00Z'}]
        return {'thread_id': tid, 'proposals': proposals}
    monkeypatch.setattr(phone_api, '_approval_collection', collection)
    state._mark_urgent('thread-a', 'Synthetic ordinary notify')
    seen = set()
    for _ in range(10):
        value = phone_api._phone_notifications()
        assert len(value['notifications']) <= 16
        for alert in value['notifications']:
            seen.add(alert['thread_id'])
            assert 'token' not in alert
            if alert.get('approval'):
                assert alert['created_at'] == '2001-01-01T00:00:00Z'
                assert alert['id'] in value['approval_ids'][alert['thread_id']]
    assert seen == {'thread-a'} | {f'background-{i:02d}' for i in range(1, 40)}


def test_many_same_thread_approvals_do_not_repeat_first_batch_forever(phone_attention, monkeypatch):
    values = [{'kind': 'egress', 'state': 'pending', 'token': f'token-{i}',
               'notification_id': f'{i:032x}'} for i in range(40)]
    monkeypatch.setattr(phone_api, '_APPROVAL_NOTIFICATION_CURSOR', '')
    monkeypatch.setattr(phone_api, '_approval_collection', lambda tid: {'proposals': values})
    seen = set()
    for _ in range(5):
        seen.update(v['id'] for v in phone_api._phone_notifications()['notifications'])
    assert seen == {v['notification_id'] for v in values}


def test_notification_discovery_wait_keeps_single_event_loop_live(phone_attention, monkeypatch):
    """A real held discovery lock must not stall an unrelated HTTP request."""
    import asyncio
    import threading
    import httpx
    entered = threading.Event()
    original = phone_api._phone_notifications
    def discover():
        entered.set()
        return original()
    monkeypatch.setattr(phone_api, '_phone_notifications', discover)
    async def probe():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            with phone_api._APPROVAL_NOTIFICATION_LOCK:
                pending = asyncio.create_task(client.get('/api/v1/phone/notifications', headers={
                    'Authorization': 'Bearer synthetic-phone-token'}))
                assert await asyncio.to_thread(entered.wait, 2)
                unrelated = await asyncio.wait_for(client.get('/openapi.json'), 2)
                assert unrelated.status_code == 200
                assert not pending.done()
            assert (await asyncio.wait_for(pending, 2)).status_code == 200
    asyncio.run(probe())


def test_discovery_failure_does_not_clear_on_an_unrelated_healthy_page(phone_attention, monkeypatch):
    for index in range(40):
        (phone_attention / f'background-{index:02d}').mkdir()
    monkeypatch.setattr(phone_api, '_APPROVAL_NOTIFICATION_CURSOR', '')
    failed = True
    def collection(tid):
        if tid == 'background-00' and failed:
            raise phone_api.RunStoreUnavailable('synthetic unreadable store')
        return {'proposals': []}
    monkeypatch.setattr(phone_api, '_approval_collection', collection)
    assert phone_api._phone_notifications()['unavailable']
    assert phone_api._phone_notifications()['unavailable']
    failed = False
    for _ in range(3):
        result = phone_api._phone_notifications()
    assert 'unavailable' not in result


def test_malformed_sms_and_checkpoint_failure_preserve_healthy_notifications(phone_attention, monkeypatch):
    from manage.web import threads
    (phone_attention / 'broken-sms').mkdir()
    (phone_attention / 'broken-sms' / 'sms-outbox.json').write_text('[{}]')
    (phone_attention / 'broken-reply').mkdir()
    original = threads.reply_approval_preview
    def reply(tid):
        if tid == 'broken-reply':
            raise RuntimeError('synthetic checkpoint unreadable')
        return original(tid)
    monkeypatch.setattr(threads, 'reply_approval_preview', reply)
    monkeypatch.setattr(phone_api, '_APPROVAL_NOTIFICATION_CURSOR', '')
    record = {'id': 'outbox_' + 'a' * 64, 'thread_id': 'thread-a',
              'number': '+15555550100', 'text': 'Synthetic pending draft',
              'created_at': '2001-01-01T00:00:00Z', 'state': 'pending'}
    (phone_attention / 'thread-a' / 'sms-outbox.json').write_text(json.dumps([record]))
    state._mark_urgent('thread-a', 'Synthetic ordinary notify')
    value = phone_api._phone_notifications()
    assert value['unavailable']
    assert phone_api._APPROVAL_NOTIFICATION_FAILURES == {'broken-sms', 'broken-reply'}
    assert {row['reason'] for row in value['notifications']} == {
        'Synthetic ordinary notify', 'Approval needs your attention'}
    assert all(row['thread_id'] == 'thread-a' for row in value['notifications'])
