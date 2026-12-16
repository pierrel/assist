"""Deterministic regressions at cached-location admission/recovery boundaries."""
from datetime import datetime, timedelta, timezone
import json

import pytest

from assist.location import LocationSnapshot
from assist.hermes_runtime import HermesRuntimeManager
from assist.thread_queue import ThreadAffinityQueue
from manage.web import phone_api, threads
from tests.test_phone_api import _real_run_admission, _client, _auth
from tests.test_hermes_steering import owner_and_followers, receipt_database
from tests.test_web_hermes import hermes_threads


@pytest.mark.parametrize("endpoint", ["/api/v1/phone/threads", "/api/v1/phone/threads/thread-a/messages"])
@pytest.mark.parametrize("location", ['{"lat":12.5,"lon":34.5}', '{"lat":NaN,"lon":34.5,"observed_at":"2026-12-16T12:00:00Z"}'])
def test_invalid_phone_location_is_422_without_coordinate_echo(tmp_path, monkeypatch, endpoint, location):
    _real_run_admission(tmp_path, monkeypatch)
    response = _client(monkeypatch).post(endpoint,
        headers={**_auth(), "Idempotency-Key": "invalid-location-review", "Content-Type": "application/json"},
        content='{"message":"hello","location":'+location+'}')
    assert response.status_code == 422
    assert "12.5" not in response.text and "34.5" not in response.text


def test_browser_same_coordinates_with_new_timestamp_still_interject(tmp_path, monkeypatch):
    service, _ = _real_run_admission(tmp_path, monkeypatch)
    first = LocationSnapshot(12.5, 34.5, datetime.now(timezone.utc)-timedelta(seconds=1))
    owner, _ = threads._accept_message_run("thread-a", "First browser message", location=first)
    owner = service.claim("thread-a", owner.id)
    monkeypatch.setattr(threads, "_get_status", lambda _: {"stage": "processing"})
    monkeypatch.setattr(threads, "_TURN_INTERJECTION", {"thread-a": {"run_id": owner.id}})
    follower, _ = threads._accept_message_run("thread-a", "Browser follow-up",
        location=LocationSnapshot(first.lat, first.lon, datetime.now(timezone.utc)))
    assert [item.id for item in threads._pending_run_records("thread-a")] == [follower.id]


def _changed_phone_follower(hermes_threads):
    tid, owner, _ = owner_and_followers(hermes_threads, count=0)
    follower, _ = threads._accept_message_run(tid, "Where am I now?",
        location=LocationSnapshot(12.5, 34.5, datetime.now(timezone.utc)),
        dispatch_key="phone:changed-location-review")
    assert threads._hermes_steering(owner) == []
    return tid, owner, follower


def test_unoffered_changed_fix_is_not_consumed_by_matching_receipt(hermes_threads):
    tid, owner, follower = _changed_phone_follower(hermes_threads)
    receipt_database(tid, owner, [follower.id])
    threads._reconcile_hermes_steering(tid)
    assert threads._runs().get(tid, follower.id).status == "pending"


def test_unoffered_changed_fix_runs_despite_unreadable_unrelated_receipts(hermes_threads, monkeypatch):
    hermes_threads.set_enabled(True)
    tid, owner, follower = _changed_phone_follower(hermes_threads)
    receipt_database(tid, owner, []).write_bytes(b"Synthetic unreadable old receipts")
    threads._runs().transition(tid, owner.id, "success", result="Original completed")
    calls=[]
    runtime = HermesRuntimeManager()
    monkeypatch.setattr(runtime, "run_slice", lambda run, **kwargs: calls.append(run.location) or "Own fix used")
    monkeypatch.setattr(threads, "_HERMES_RUNTIME", runtime)
    monkeypatch.setattr(threads, "THREAD_QUEUE", ThreadAffinityQueue())
    threads._execute_run(follower.id, tid)
    result = threads._runs().get(tid, follower.id)
    assert result.status == "success" and result.consumed_by is None
    assert calls == [follower.location]


def test_ack_without_peek_does_not_expose_new_native_tickets(hermes_threads):
    tid, owner, _ = owner_and_followers(hermes_threads, count=0)
    follower, _ = threads._accept_message_run(tid, "Not polled yet")
    assert threads._hermes_steering(owner, [follower.id], peek=False) == []
    actual = threads._runs().get(tid, follower.id)
    assert actual.status == "pending" and actual.steering_offered is False
    receipt_database(tid, owner, [follower.id])
    threads._reconcile_hermes_steering(tid)
    assert threads._runs().get(tid, follower.id).status == "pending"


def test_legacy_exposure_metadata_keeps_receipt_reconciliation(hermes_threads):
    from pathlib import Path
    tid, owner, followers = owner_and_followers(hermes_threads, count=1)
    path = Path(threads.MANAGER.thread_dir(tid)) / "runs.json"
    records = json.loads(path.read_text())
    for record in records:
        record.pop("steering_offered", None)
    path.write_text(json.dumps(records))
    receipt_database(tid, owner, [followers[0].id])
    threads._reconcile_hermes_steering(tid)
    assert threads._runs().get(tid, followers[0].id).status == "success"
