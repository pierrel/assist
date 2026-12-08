"""In-process speech boundary for voice calls and phone dictation.

``Speech`` wraps the one STT/TTS implementation selected by the design:
faster-whisper ``base.en`` on CPU and Piper. Both models load independently on
first use from already provisioned local artifacts. Methods are synchronous and
must be called off the uvicorn event loop; each caller owns its scheduling.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Iterator

import numpy as np
from faster_whisper import WhisperModel
from piper import PiperVoice
from scipy.signal import resample_poly

from manage.voice.flow import SAMPLE_RATE


@dataclass(frozen=True)
class Transcription:
    """Accepted text and Whisper's segment-level no-speech evidence.

    Endpointed utterances fit in one Whisper window. All segments from that
    window carry the same probability, so the first supplies it. If VAD removes
    the input, Whisper emits no segment and the probability is ``None`` rather
    than an invented model score; empty text is the discard signal. Optional
    native word and segment timing lets dictation discard confirmed audio.
    """

    text: str
    no_speech_prob: float | None
    words: tuple[tuple[float, float, str], ...] = ()
    segment_ends: tuple[float, ...] = ()


class Speech:
    """Caller-owned local Whisper/Piper models, loaded independently on demand."""

    def __init__(self, piper_model_path: str | Path,
                 whisper_model_path: str | Path):
        self._piper_model_path = Path(piper_model_path)
        self._whisper_model_path = str(whisper_model_path)
        self._whisper: WhisperModel | None = None
        self._piper: PiperVoice | None = None

    def _stt(self) -> WhisperModel:
        if self._whisper is None:
            self._whisper = WhisperModel(
                self._whisper_model_path,
                device="cpu",
                compute_type="int8",
                local_files_only=True,
            )
        return self._whisper

    def _tts(self) -> PiperVoice:
        if self._piper is None:
            self._piper = PiperVoice.load(
                self._piper_model_path, use_cuda=False
            )
        return self._piper

    def transcribe(
        self, pcm: bytes, *, initial_prompt: str | None = None,
        word_timestamps: bool = False
    ) -> Transcription:
        """Transcribe PCM; dictation can request native word/segment timing."""
        if len(pcm) % 2:
            raise ValueError("PCM must contain whole 16-bit samples")
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        segments, _ = self._stt().transcribe(
            audio,
            language="en",
            vad_filter=True,
            condition_on_previous_text=False,
            initial_prompt=initial_prompt,
            word_timestamps=word_timestamps,
        )
        decoded = list(segments)
        return Transcription(
            text="".join(segment.text for segment in decoded).strip(),
            no_speech_prob=decoded[0].no_speech_prob if decoded else None,
            words=tuple((word.start, word.end, word.word)
                        for segment in decoded for word in (segment.words or ()))
                  if word_timestamps else (),
            segment_ends=tuple(segment.end for segment in decoded)
                         if word_timestamps else (),
        )

    def synthesize(self, text: str) -> Iterator[bytes]:
        """Yield Piper sentence chunks as normalized mono s16le/16 kHz PCM."""
        for chunk in self._tts().synthesize(text):
            audio = chunk.audio_float_array
            if chunk.sample_rate != SAMPLE_RATE:
                divisor = gcd(chunk.sample_rate, SAMPLE_RATE)
                audio = resample_poly(
                    audio,
                    SAMPLE_RATE // divisor,
                    chunk.sample_rate // divisor,
                )
            normalized = np.clip(audio, -1.0, 1.0) * (0.9 * 32767)
            yield normalized.astype("<i2").tobytes()
