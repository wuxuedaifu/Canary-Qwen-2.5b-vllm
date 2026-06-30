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
        """Supply the full hypothesis for the current (possibly trimmed) window.

        Align to committed history by CONTENT, not length: a trimmed audio
        window may drop the earliest committed words, so the new hypothesis
        starts only with the most-recently-committed words still in the window.
        Take the longest suffix of `committed` that prefixes `tokens` and treat
        everything after it as the new, uncommitted tail. This stops a trimmed
        window from freezing commits or skipping a span.
        """
        self._new_tail = self._strip_committed_overlap(tokens)

    def _strip_committed_overlap(self, tokens: list[str]) -> list[str]:
        max_k = min(len(self.committed), len(tokens))
        for k in range(max_k, 0, -1):
            if self.committed[-k:] == tokens[:k]:
                return list(tokens[k:])
        return list(tokens)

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
