# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from longform import lcs_merge_transcripts, split_windows


def test_split_windows_covers_signal():
    sr = 16000
    wins = split_windows(num_samples=80 * sr, sr=sr, window_s=30, overlap_s=1)
    assert wins[0][0] == 0
    assert wins[-1][1] == 80 * sr
    # Consecutive windows overlap by ~1s and advance by ~29s.
    assert wins[1][0] == int((30 - 1) * sr)
    # No gaps: each window starts before the previous ends.
    for (s0, e0), (s1, _e1) in zip(wins, wins[1:]):
        assert s1 < e0


def test_split_windows_short_signal_single_window():
    sr = 16000
    wins = split_windows(num_samples=5 * sr, sr=sr, window_s=30, overlap_s=1)
    assert wins == [(0, 5 * sr)]


def test_lcs_merge_removes_overlap_duplication():
    a = "the quick brown fox jumps".split()
    b = "brown fox jumps over the lazy dog".split()
    merged = lcs_merge_transcripts([a, b])
    assert merged == "the quick brown fox jumps over the lazy dog".split()


def test_lcs_merge_single_transcript_identity():
    a = "hello world".split()
    assert lcs_merge_transcripts([a]) == a
