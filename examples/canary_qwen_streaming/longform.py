# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline long-form (>window) transcription for Canary-Qwen.

Pure helpers (`split_windows`, `lcs_merge_transcripts`) are unit-tested without
a checkpoint. `transcribe_longform` orchestrates a vLLM `LLM` over windows.
"""

from __future__ import annotations


def split_windows(
    num_samples: int,
    sr: int,
    window_s: float,
    overlap_s: float,
) -> list[tuple[int, int]]:
    """Split [0, num_samples) into overlapping windows.

    Each window is `window_s` long with `overlap_s` overlap; the hop is
    `window_s - overlap_s`. The final window is clamped to `num_samples`.
    """
    window = int(round(window_s * sr))
    overlap = int(round(overlap_s * sr))
    hop = max(1, window - overlap)

    if num_samples <= window:
        return [(0, num_samples)]

    windows: list[tuple[int, int]] = []
    start = 0
    while start < num_samples:
        end = min(start + window, num_samples)
        windows.append((start, end))
        if end == num_samples:
            break
        start += hop
    return windows


def _lcs_indices(a: list[str], b: list[str]) -> tuple[int, int]:
    """Return (i, j): split a at i and b at j so a[:i] + b[j:] joins cleanly.

    Finds the longest suffix of `a` that matches a prefix of `b` (the overlap
    region) and returns the cut points just inside that match. Falls back to
    pure concatenation when no overlap is found.
    """
    max_k = min(len(a), len(b))
    for k in range(max_k, 0, -1):
        if a[-k:] == b[:k]:
            return len(a) - k, k
    return len(a), 0


def lcs_merge_transcripts(transcripts: list[list[str]]) -> list[str]:
    """Merge per-window token lists, removing overlap-region duplication."""
    if not transcripts:
        return []
    merged = list(transcripts[0])
    for nxt in transcripts[1:]:
        cut_a, cut_b = _lcs_indices(merged, nxt)
        merged = merged + list(nxt)[cut_b:]
    return merged
