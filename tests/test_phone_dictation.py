"""PCM bounds, decoder ownership, and off-loop phone dictation."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from manage.voice import dictation


@pytest.mark.parametrize("probability,expected", [(None, "speech"), (.6, "speech"), (.61, "")])
def test_likely_no_speech_is_not_inserted(monkeypatch, probability, expected):
    monkeypatch.setenv("ASSIST_VOICE_WHISPER_MODEL", "synthetic-model")
    monkeypatch.setattr(dictation, "_speech", SimpleNamespace(
        transcribe=lambda pcm, **kw: SimpleNamespace(text="speech", no_speech_prob=probability, words=((0, .1, "speech"),), segment_ends=(.1,))))
    assert dictation._transcribe(b"xx")["text"] == expected


def client(loop_threads=None):
    app = FastAPI()
    @app.post("/dictation")
    async def route(request: Request):
        if loop_threads is not None:
            loop_threads.append(threading.get_ident())
        return await dictation.transcribe_phone_audio(request)
    return TestClient(app)


def test_audio_is_decoded_off_loop_without_retention(monkeypatch):
    handler_thread, loop_threads = [], []
    def decode(pcm):
        handler_thread.append(threading.get_ident())
        assert pcm == b"\x00\x01" * 160
        return {"text": "Synthetic speech", "words": [[0, .01, "Synthetic speech"]], "segment_ends": [.01]}
    monkeypatch.setattr(dictation, "_transcribe", decode)
    with client(loop_threads) as connection:
        response = connection.post("/dictation", content=b"\x00\x01" * 160,
                                   headers={"Content-Type": "audio/pcm"})
    assert response.json() == {"text": "Synthetic speech", "words": [[0, .01, "Synthetic speech"]], "segment_ends": [.01]}
    assert handler_thread and handler_thread[0] != loop_threads[0]


def test_rejects_bad_format_odd_empty_and_oversize_audio():
    with client() as connection:
        assert connection.post("/dictation", content=b"xx").status_code == 415
        for body in (b"", b"x"):
            assert connection.post("/dictation", content=body,
                                   headers={"Content-Type": "audio/pcm"}).status_code == 422
        assert connection.post("/dictation", content=b"x" * (dictation.MAX_PCM_BYTES + 2),
                               headers={"Content-Type": "audio/pcm"}).status_code == 413


def test_busy_decoder_is_not_queued():
    assert dictation._SLOT.acquire(blocking=False)
    try:
        with client() as connection:
            assert connection.post("/dictation", content=b"xx",
                                   headers={"Content-Type": "audio/pcm"}).status_code == 429
    finally:
        dictation._SLOT.release()


def test_decoder_failure_releases_slot(monkeypatch):
    def fail(_pcm):
        raise RuntimeError("synthetic decoder failure")
    monkeypatch.setattr(dictation, "_transcribe", fail)
    try:
        with client() as connection:
            connection.post("/dictation", content=b"xx",
                            headers={"Content-Type": "audio/pcm"})
    except RuntimeError:
        pass
    assert dictation._SLOT.acquire(blocking=False)
    dictation._SLOT.release()


def test_stalled_upload_times_out_and_releases_decoder_slot(monkeypatch):
    import anyio
    from fastapi import HTTPException

    fail_after = anyio.fail_after
    monkeypatch.setattr(dictation.anyio, "fail_after", lambda _seconds: fail_after(.01))
    monkeypatch.setattr(dictation, "_transcribe", lambda _pcm: {"text": "later"})

    async def stalled():
        await anyio.sleep_forever()
        yield b"xx"

    async def complete():
        yield b"xx"

    async def exercise():
        with pytest.raises(HTTPException) as error:
            await dictation.transcribe_phone_audio(SimpleNamespace(
                headers={"content-type": "audio/pcm"}, stream=stalled))
        assert error.value.status_code == 408
        assert await dictation.transcribe_phone_audio(SimpleNamespace(
            headers={"content-type": "audio/pcm"}, stream=complete)) == {"text": "later"}

    anyio.run(exercise)
