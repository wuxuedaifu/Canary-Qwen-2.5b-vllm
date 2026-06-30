# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LocalAgreement-2 hypothesis buffer (adapted from whisper_streaming).

Commits a token only once it appears, in the same position, in two consecutive
hypotheses. Operates on whitespace word tokens; no timestamps required.
"""

from __future__ import annotations


class HypothesisBuffer:
    def __init__(self) -> None:
        self.committed: list[str] = []
        self._prev_tail: list[str] = []
        self._new_tail: list[str] = []

    def insert(self, tokens: list[str]) -> None:
        """Supply the full hypothesis for the current window."""
        # Drop the portion already committed; align on committed length.
        n = len(self.committed)
        # Guard against a shorter hypothesis that cannot retract commitments.
        self._new_tail = list(tokens[n:]) if len(tokens) > n else []

    def flush(self) -> list[str]:
        """Commit the common prefix of the two most recent hypotheses."""
        committed_now: list[str] = []
        for prev_tok, new_tok in zip(self._prev_tail, self._new_tail):
            if prev_tok == new_tok:
                committed_now.append(new_tok)
            else:
                break
        self.committed.extend(committed_now)
        # Remaining uncommitted tail becomes the basis for the next agreement.
        self._prev_tail = self._new_tail[len(committed_now):]
        return committed_now

    def partial(self) -> list[str]:
        return list(self._prev_tail)
