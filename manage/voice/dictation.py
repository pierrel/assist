"""Bounded phone dictation over the existing local CPU speech decoder.

Authentication belongs to the phone router. Audio is never retained; one
off-loop decode can run at a time and each sample spans at most 30 seconds.
"""
from __future__ import annotations

import os
import threading

import anyio
from fastapi import HTTPException, Request

MAX_PCM_BYTES = 30 * 16_000 * 2
_SLOT = threading.BoundedSemaphore(1)
_speech = None


def _transcribe(pcm: bytes) -> dict:
    global _speech
    model = os.environ.get("ASSIST_VOICE_WHISPER_MODEL")
    if not model:
        raise HTTPException(503, "Local speech model is not configured")
    if _speech is None:
        from manage.voice.speech import Speech
        _speech = Speech("", model)
    result = _speech.transcribe(pcm, word_timestamps=True)
    if (result.no_speech_prob or 0) > 0.6:
        return {"text": "", "words": [], "segment_ends": []}
    return {"text": result.text, "words": result.words,
            "segment_ends": result.segment_ends}


async def transcribe_phone_audio(request: Request) -> dict:
    """Decode raw little-endian mono signed 16-bit PCM at 16 kHz."""
    if request.headers.get("content-type", "").split(";", 1)[0] != "audio/pcm":
        raise HTTPException(415, "Expected audio/pcm at 16 kHz mono s16le")
    if not _SLOT.acquire(blocking=False):
        raise HTTPException(429, "Speech decoder is busy")
    try:
        pcm = bytearray()
        try:
            with anyio.fail_after(5):
                async for chunk in request.stream():
                    if len(pcm) + len(chunk) > MAX_PCM_BYTES:
                        raise HTTPException(413, "Dictation is limited to 30 seconds")
                    pcm.extend(chunk)
        except TimeoutError:
            raise HTTPException(408, "Audio upload timed out") from None
        if not pcm or len(pcm) % 2:
            raise HTTPException(422, "Expected whole 16-bit audio samples")
        text = await anyio.to_thread.run_sync(
            _transcribe, bytes(pcm), limiter=anyio.CapacityLimiter(1))
        return text
    finally:
        _SLOT.release()
