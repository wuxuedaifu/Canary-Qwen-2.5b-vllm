# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from online_processor import OnlineProcessor


class FakeBackend:
    """Returns the transcript of however many words of audio are buffered.

    1 word per 0.5s of audio, stable prefixes, so LocalAgreement commits as the
    window grows.
    """

    WORDS = "one two three four five six seven eight".split()

    def transcribe(self, audio, sr):
        n_words = min(len(self.WORDS), int(len(audio) / sr / 0.5))
        return " ".join(self.WORDS[:n_words])


def test_online_processor_commits_as_audio_grows():
    sr = 16000
    proc = OnlineProcessor(FakeBackend(), sr=sr, min_chunk_s=1.0, max_buffer_s=25.0)
    committed_total = []
    # Feed 5 seconds in 1s chunks.
    for _ in range(5):
        proc.insert_audio(np.zeros(sr, dtype=np.float32))
        new_committed, _partial = proc.process()
        committed_total.extend(new_committed)
    # Should have committed a stable, ordered prefix of the words.
    assert committed_total == FakeBackend.WORDS[: len(committed_total)]
    assert len(committed_total) >= 4


def test_online_processor_respects_min_chunk():
    sr = 16000
    proc = OnlineProcessor(FakeBackend(), sr=sr, min_chunk_s=1.0, max_buffer_s=25.0)
    proc.insert_audio(np.zeros(sr // 2, dtype=np.float32))  # 0.5s < min_chunk
    new_committed, partial = proc.process()
    assert new_committed == [] and partial == []


def test_online_processor_caps_buffer():
    sr = 16000
    proc = OnlineProcessor(FakeBackend(), sr=sr, min_chunk_s=1.0, max_buffer_s=3.0)
    for _ in range(10):
        proc.insert_audio(np.zeros(sr, dtype=np.float32))
        proc.process()
    assert proc.buffer_seconds() <= 3.0 + 1e-6


def test_vad_gate_noop_allows_processing():
    from vad import VADGate

    gate = VADGate(enabled=False)  # no silero dependency required
    assert gate.is_speech(np.ones(16000, dtype=np.float32), 16000) is True


def test_online_processor_advances_commits_past_buffer_cap():
    """Window-relative backend + small buffer cap: committed output must keep
    advancing past the cap (no freeze) and remain a correct ordered prefix
    (no dup, no skipped span)."""
    sr = 16000
    word_dur_s = 0.5
    WORDS = [f"w{i}" for i in range(40)]
    clock = {"fed_s": 0.0}

    class WindowBackend:
        def transcribe(self, audio, sr):
            win_s = len(audio) / sr
            end = clock["fed_s"]
            start = end - win_s
            return " ".join(
                w for i, w in enumerate(WORDS) if start <= i * word_dur_s < end
            )

    proc = OnlineProcessor(WindowBackend(), sr=sr, min_chunk_s=1.0, max_buffer_s=3.0)
    committed = []
    for _ in range(12):
        proc.insert_audio(np.zeros(sr, dtype=np.float32))
        clock["fed_s"] += 1.0
        new_c, _partial = proc.process()
        committed.extend(new_c)
    assert committed == WORDS[: len(committed)]   # ordered, no dup, no skip
    assert len(committed) >= 12                    # advanced past the 6-word window (no freeze)
