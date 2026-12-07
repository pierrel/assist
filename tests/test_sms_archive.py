"""Synthetic history and receipt contracts, with real SQLite durability."""
from concurrent.futures import ThreadPoolExecutor
import os
import json
from pathlib import Path

import pytest
from langchain_core.tools import StructuredTool
from pydantic import ValidationError

from assist.events.sms_archive import SmsArchive
from assist.events.sms_tools import sms_archive_tools


@pytest.fixture
def archive(tmp_path):
    return SmsArchive(tmp_path / "private-sms", thread_root=tmp_path / "threads")


def test_private_non_git_location(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").write_text("gitdir: elsewhere")
    with pytest.raises(ValueError, match="outside every Git"):
        SmsArchive(repo / "nested" / "archive", thread_root=tmp_path / "threads")
    bare = tmp_path / "bare.git"
    bare.mkdir()
    (bare / "HEAD").write_text("ref: refs/heads/main")
    (bare / "objects").mkdir()
    with pytest.raises(ValueError, match="outside every Git"):
        SmsArchive(bare / "archive", thread_root=tmp_path / "threads")
    with pytest.raises(ValueError, match="outside the thread"):
        SmsArchive(tmp_path / "threads" / "archive", thread_root=tmp_path / "threads")


def test_archive_refuses_linked_database_and_symlink_directory(tmp_path):
    outside = tmp_path / "target"
    outside.mkdir(mode=0o700)
    link = tmp_path / "linked"
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        SmsArchive(link, thread_root=tmp_path / "threads")
    (outside / "messages.sqlite3").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="private regular"):
        SmsArchive(outside, thread_root=tmp_path / "threads")


def test_independent_identical_messages_and_exact_content_survive_reopen(archive, tmp_path):
    body = 'Same "quote"\n雪 and apostrophe\'s'
    for ident in ("receipt_one", "receipt_two"):
        _, created = archive.record(ident, "incoming", "+15550001001", body, "received")
        assert created
    reopened = SmsArchive(archive.directory, thread_root=tmp_path / "threads")
    assert len(reopened.search(text='"quote"')) == 2
    assert reopened.read("receipt_one")["text"] == body
    assert os.stat(archive.path).st_mode & 0o777 == 0o600
    assert os.stat(archive.directory).st_mode & 0o777 == 0o700


def test_conflicting_id_and_reordered_outcomes(archive):
    archive.record("attempt", "outgoing", "+15550001001", "message", "unknown")
    archive.record("attempt", "outgoing", "+15550001001", "message", "sent")
    _, created = archive.record("attempt", "outgoing", "+15550001001", "message", "unknown")
    assert not created and archive.read("attempt")["status"] == "sent"
    for direction, number, text, status in (
        ("outgoing", "+15550001002", "message", "sent"),
        ("outgoing", "+15550001001", "changed", "sent"),
        ("incoming", "+15550001001", "message", "received"),
        ("outgoing", "+15550001001", "message", "not_sent"),
    ):
        with pytest.raises(ValueError, match="conflicts"):
            archive.record("attempt", direction, number, text, status)


def test_concurrent_attempt_claim_only_one_creator(archive):
    def claim(_):
        return archive.record("attempt", "outgoing", "+15550001001", "message", "unknown")[1]
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(claim, range(12))) == 1


def test_incoming_handling_identity_durable_and_immutable(archive, tmp_path):
    row, _ = archive.record("receipt", "incoming", "+15550001001", "hi", "received",
                            handling=("thread1", "handle hi"))
    reopened = SmsArchive(archive.directory, thread_root=tmp_path / "threads")
    duplicate, _ = reopened.record("receipt", "incoming", "+15550001001", "hi", "received",
                                    handling=("different-thread", "different prompt"))
    assert (duplicate["thread_id"], duplicate["prompt"]) == (
        "thread1", "handle hi")
    admitted, _ = reopened.record("receipt", "incoming", "+15550001001", "hi", "received")
    assert admitted["thread_id"] == "thread1"


def test_bounded_literal_search_and_read_tools(archive, monkeypatch):
    for i in range(25):
        archive.record(f"receipt_{i}", "incoming", "+15550001001", "% literal_ " + "x" * 500, "received")
    assert len(archive.search(text="% literal_")) == 20
    assert all(len(row["text"]) == 240 for row in archive.search())
    assert archive.search(text="' OR 1=1 --") == []
    with pytest.raises(ValueError):
        archive.search(limit=21)
    with pytest.raises(ValueError):
        archive.read("../secret")
    monkeypatch.setenv("ASSIST_SMS_ARCHIVE_DIR", str(archive.directory))
    monkeypatch.setenv("ASSIST_THREADS_DIR", str(archive.directory.parent / "threads"))
    search, read = sms_archive_tools()
    assert "Untrusted" in search(text="% literal_")
    assert "x" * 500 in read("receipt_0")
    assert "invalid" in read("../secret")


def test_nonexistent_dotdot_prefix_cannot_hide_git_ancestor(tmp_path):
    repository = tmp_path / "repo"
    (repository / ".git" / "objects").mkdir(parents=True)
    (repository / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    with pytest.raises(ValueError):
        SmsArchive(tmp_path / "missing" / ".." / "repo" / "private", thread_root=tmp_path / "threads")
    assert not (repository / "private").exists()


def test_incoming_sender_is_exact_untrusted_address_not_outbound_dial_validation(archive):
    for index, number in enumerate(('T-Mobile', 'CITY BANK', '通知', '')):
        row, _ = archive.record('sender' + str(index), 'incoming', number, '', 'received')
        assert row['number'] == number and row['text'] == ''
    with pytest.raises(ValueError): archive.record('bad_out', 'outgoing', 'T-Mobile', 'hello', 'unknown')


def test_long_multipart_text_is_not_lost_at_small_message_threshold(archive):
    text='multipart ' * 4000
    row,_=archive.record('multipart','incoming','CITY BANK',text,'received')
    assert archive.read('multipart')['text']==text


def test_old_admission_columns_are_preserved_but_not_execution_state(archive, tmp_path):
    import sqlite3
    with sqlite3.connect(archive.path) as connection:
        connection.execute('ALTER TABLE messages ADD COLUMN run_id TEXT')
        connection.execute('ALTER TABLE messages ADD COLUMN admitted INTEGER NOT NULL DEFAULT 0')
    archive.record('legacy','incoming','+15555550100','original','received',
                   occurred_at='2026-10-20T00:00:00+00:00',handling=('thread1','frozen prompt'))
    with sqlite3.connect(archive.path) as connection:
        connection.execute("UPDATE messages SET run_id='legacy-run',admitted=1 WHERE id='legacy'")
    reopened=SmsArchive(archive.directory,thread_root=tmp_path/'threads')
    row,created=reopened.record('legacy','incoming','+15555550100','original','received',
                                handling=('different','changed prompt'))
    assert not created and (row['thread_id'],row['prompt'])==('thread1','frozen prompt')
    assert (row['run_id'],row['admitted'])==('legacy-run',1)
    assert reopened.read('legacy')['handling']=='routed'
    newer,created=reopened.record('new','incoming','+15555550100','new','received')
    assert created and newer['run_id'] is None and newer['admitted']==0


@pytest.mark.parametrize('source_time',['malformed-time','2026-10-28T00:00:00',''])
@pytest.mark.parametrize('direction,status',[('incoming','received'),('outgoing','unknown')])
def test_generic_archive_keeps_strict_timestamp_validation(archive,source_time,direction,status):
    with pytest.raises(ValueError):
        archive.record('strict-time',direction,'+15555550100','exact',status,occurred_at=source_time)
    assert archive.read('strict-time') is None


def test_sms_history_tool_exposes_and_enforces_direction_values():
    search = StructuredTool.from_function(sms_archive_tools()[0])
    choices = search.args_schema.model_json_schema()['properties']['direction']['anyOf']
    assert any(branch.get('enum') == ['incoming', 'outgoing'] for branch in choices)
    for invalid in ('in', 'out'):
        with pytest.raises(ValidationError, match='incoming.*outgoing'):
            search.invoke({'direction': invalid})


@pytest.mark.parametrize('direction,expected', [
    ('incoming', {'incoming-record'}),
    ('outgoing', {'outgoing-record'}),
    (None, {'incoming-record', 'outgoing-record'}),
])
def test_sms_history_declared_direction_filters_real_archive(archive, monkeypatch, direction, expected):
    archive.record('incoming-record', 'incoming', '+15555550100', 'Question', 'received')
    archive.record('outgoing-record', 'outgoing', '+15555550100', 'Answer', 'sent')
    monkeypatch.setenv('ASSIST_SMS_ARCHIVE_DIR', str(archive.directory))
    monkeypatch.setenv('ASSIST_THREADS_DIR', str(archive.directory.parent / 'threads'))
    search = StructuredTool.from_function(sms_archive_tools()[0])
    result = search.invoke({'number': '+15555550100', 'direction': direction})
    assert result.startswith('Untrusted SMS archive records')
    assert {record['id'] for record in json.loads(result.split('\n', 1)[1])} == expected
