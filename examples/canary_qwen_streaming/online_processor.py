# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Chunked simulated-online processor for an offline ASR backend.

Accumulates audio, re-transcribes the current window every `min_chunk_s`,
commits stable tokens via LocalAgreement-2, and trims the window to
`max_buffer_s` to bound encoder cost.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from hypothesis_buffer import HypothesisBuffer


class ASRBackend(Protocol):
    def transcribe(self, audio: np.ndarray, sr: int) -> str: ...


class OnlineProcessor:
    def __init__(
        self,
        backend: ASRBackend,
        sr: int = 16000,
        min_chunk_s: float = 1.0,
        max_buffer_s: float = 25.0,
        vad=None,
    ) -> None:
        self.backend = backend
        self.sr = sr
        self.min_chunk = int(round(min_chunk_s * sr))
        self.max_buffer = int(round(max_buffer_s * sr))
        self.vad = vad
        self._audio = np.zeros(0, dtype=np.float32)
        self._unprocessed = 0  # samples added since last process()
        self._buf = HypothesisBuffer()

    def insert_audio(self, samples: np.ndarray) -> None:
        samples = samples.astype(np.float32, copy=False)
        self._audio = np.concatenate([self._audio, samples])
        self._unprocessed += len(samples)

    def buffer_seconds(self) -> float:
        return len(self._audio) / self.sr

    def _trim(self) -> None:
        if len(self._audio) > self.max_buffer:
            drop = len(self._audio) - self.max_buffer
            self._audio = self._audio[drop:]

    def process(self) -> tuple[list[str], list[str]]:
        """Re-transcribe if enough new audio; return (newly_committed, partial)."""
        if self._unprocessed < self.min_chunk:
            return [], []
        self._unprocessed = 0

        if self.vad is not None and not self.vad.is_speech(self._audio, self.sr):
            self._trim()
            return [], self._buf.partial()

        text = self.backend.transcribe(self._audio, self.sr)
        self._buf.insert(text.split())
        new_committed = self._buf.flush()
        self._trim()
        return new_committed, self._buf.partial()

    async def process_async(self, async_transcribe) -> tuple[list[str], list[str]]:
        """Like `process`, but awaits an async `transcribe(audio, sr)`."""
        if self._unprocessed < self.min_chunk:
            return [], []
        self._unprocessed = 0

        if self.vad is not None and not self.vad.is_speech(self._audio, self.sr):
            self._trim()
            return [], self._buf.partial()

        text = await async_transcribe(self._audio, self.sr)
        self._buf.insert(text.split())
        new_committed = self._buf.flush()
        self._trim()
        return new_committed, self._buf.partial()
