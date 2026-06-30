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
