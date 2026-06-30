# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hypothesis_buffer import HypothesisBuffer


def test_first_insert_commits_nothing():
    buf = HypothesisBuffer()
    buf.insert("the quick brown".split())
    assert buf.flush() == []
    assert buf.committed == []
    assert buf.partial() == "the quick brown".split()


def test_agreement_commits_common_prefix():
    buf = HypothesisBuffer()
    buf.insert("the quick brown".split())
    buf.flush()
    buf.insert("the quick brown fox".split())
    committed = buf.flush()
    # Both hypotheses agree on "the quick brown".
    assert committed == "the quick brown".split()
    assert buf.committed == "the quick brown".split()
    assert buf.partial() == ["fox"]


def test_divergent_tail_not_committed():
    buf = HypothesisBuffer()
    buf.insert("a b c d".split())
    buf.flush()
    buf.insert("a b X d".split())
    committed = buf.flush()
    assert committed == ["a", "b"]
    assert buf.committed == ["a", "b"]


def test_never_uncommits():
    buf = HypothesisBuffer()
    buf.insert("a b c".split())
    buf.flush()
    buf.insert("a b c".split())
    buf.flush()
    # A later, shorter/different hypothesis cannot retract committed tokens.
    buf.insert("a b".split())
    buf.flush()
    assert buf.committed == "a b c".split()


def test_commits_after_window_trims_off_committed_prefix():
    """After the audio window trims, hypotheses no longer start with the
    earliest committed words. Commit must still advance by aligning on the
    committed *tail* (content), not absolute length."""
    buf = HypothesisBuffer()
    buf.insert("a b c".split()); buf.flush()
    buf.insert("a b c d".split())
    assert buf.flush() == ["a", "b", "c"]
    # window trims: 'a' scrolls out -> hypothesis starts at 'b'
    buf.insert("b c d e".split())
    assert buf.flush() == ["d"]
    buf.insert("c d e f".split())
    assert buf.flush() == ["e"]
    assert buf.committed == ["a", "b", "c", "d", "e"]
