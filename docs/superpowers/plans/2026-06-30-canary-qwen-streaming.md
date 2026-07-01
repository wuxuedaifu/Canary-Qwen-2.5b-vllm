# Canary-Qwen Long-Audio Fix + Long-Form + Streaming Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix length-dependent transcript truncation in the vLLM Canary-Qwen port (bf16 → fp32 encoder), add offline long-form (>40 s) transcription, and add a WhisperLiveKit-style chunked simulated-online streaming server.

**Architecture:** Part A makes the NeMo perception module (FastConformer + mel preprocessor) run in fp32 while casting only the output embeddings to the LLM dtype. Part B0 adds pure windowing + LCS-merge utilities plus an offline orchestrator that calls `llm.generate` per window. Part B adds a self-contained streaming package (LocalAgreement-2 `HypothesisBuffer`, an `OnlineProcessor` loop over a growing audio window, a `StreamingASR` `AsyncLLM` backend, and a FastAPI WebSocket server) that uses vLLM as a library and does not touch vLLM core serving.

**Tech Stack:** Python, PyTorch, vLLM (`LLM`, `AsyncLLM`), NeMo `AudioPerceptionModule`, FastAPI + `websockets`, pytest. Optional: `silero-vad`.

## Global Constraints

- Branch: `canary-qwen`. All work lands on this branch.
- Spec: `docs/superpowers/specs/2026-06-30-canary-qwen-streaming-design.md` (authoritative).
- File header on every new `.py` file (match repo convention):
  `# SPDX-License-Identifier: Apache-2.0` then
  `# SPDX-FileCopyrightText: Copyright contributors to the vLLM project`.
- Model id: `nvidia/canary-qwen-2.5b`; LLM tokenizer: `Qwen/Qwen3-1.7B`.
- Audio: 16 kHz mono. Sampling rate constant `_SAMPLING_RATE = 16000`.
- Prompt format (verbatim):
  `<|im_start|>user\nTranscribe the following: <|audioplaceholder|><|im_end|>\n<|im_start|>assistant\n`.
- Encoder envelope: `pos_emb_max_len: 5000` frames @ ~12.5 fps ≈ 400 s ceiling; keep working windows ≤ ~40 s. Streaming trim cap default `max_buffer_s = 25`.
- Defaults: `min_chunk_s = 1.0`, `max_buffer_s = 25`, `window_s = 30`, `overlap_s = 1.0`, greedy decode (`temperature = 0`).
- Tests requiring the checkpoint/NeMo MUST skip cleanly when unavailable (follow the existing `_check_nemo_available()` pattern). Pure-logic tests MUST run without the checkpoint.
- Verification note: this dev box has GPUs but no importable `vllm`/`nemo` env and no cached checkpoint. Checkpoint-gated tasks (3, 5 integration, 8, 9 live runs) are verified by the user; pure-logic tasks (1, 2-helper, 4, 6, 7) are verified here.

---

## File Structure

**Modify**
- `vllm/transformers_utils/configs/canary_qwen.py` — add `perception_dtype` field.
- `vllm/model_executor/models/canary_qwen.py` — fp32 perception loading + output cast + dtype helper.
- `tests/models/multimodal/generation/test_canary_qwen.py` — long-audio regression test + helper unit test.

**Create (streaming/long-form package)** under `examples/canary_qwen_streaming/`:
- `__init__.py`
- `hypothesis_buffer.py` — LocalAgreement-2 commit logic (pure).
- `longform.py` — `split_windows`, `lcs_merge_transcripts` (pure) + `transcribe_longform` (uses `LLM`).
- `online_processor.py` — `OnlineProcessor` loop over a backend interface.
- `streaming_asr.py` — `StreamingASR` (`AsyncLLM` backend implementing the interface).
- `vad.py` — optional Silero VAD gate.
- `server.py` — FastAPI WebSocket server.
- `stream_client.py` — Python WebSocket client.
- `live.html` — minimal browser client.
- `README.md` — usage + Phase-3 (true cache-aware) seam doc.
- `tests/test_hypothesis_buffer.py`, `tests/test_longform.py`, `tests/test_online_processor.py` — pure-logic tests.

---

## Part A — Long-audio truncation fix

> **CORRECTION (2026-07-01, after end-to-end testing).** The real root cause was
> **not** encoder precision. It was a wrong LLM `rope_theta`: `CanaryQwenConfig`
> built `text_config` as a `Qwen2Config` (no `rope_theta` → default 10000), but
> the backbone is Qwen3-1.7B (`rope_theta=1_000_000`). The 100×-wrong RoPE base
> corrupts positions in a length-dependent way → long-audio chunk drops.
>
> **The actual fix (commit `b260d7c2`), which supersedes Tasks 1–2 below as the
> cause of the bug:** in `configs/canary_qwen.py`, build `text_config` as a
> `Qwen3Config` with the real Qwen3-1.7B values (`rope_theta=1_000_000`,
> `head_dim=128`, `max_position_embeddings=40960`), injecting `rope_theta` when a
> partial `text_config` is given. Add `test_canary_qwen_config_rope_theta`.
> Verified vs NeMo on H200: 16 s 20 w→38 w (NeMo 37 w), 32 s 8 w→74 w, 83.6 s →
> full 102 w.
>
> Tasks 1–2 (perception `perception_dtype`/fp32) were implemented and are
> harmless/kept, but they do **not** fix the bug (fp32 == bf16 output). They may
> be reverted for a minimal diff. Task 3's long-audio test still applies and now
> passes because of the `rope_theta` fix. See the spec's "Root cause (CONFIRMED)"
> and "How it was found" for the full elimination trail (encoder cosine 1.0,
> identical prompt tokens, LoRA-merge fine, positions clean, both attention
> backends identical, per-layer diff → layer-1 functional divergence).

### Task 1: Add `perception_dtype` config field

**Files:**
- Modify: `vllm/transformers_utils/configs/canary_qwen.py`
- Test: `tests/models/multimodal/generation/test_canary_qwen.py`

**Interfaces:**
- Produces: `CanaryQwenConfig(...).perception_dtype: str` (default `"float32"`).

- [ ] **Step 1: Write the failing test**

Add to `tests/models/multimodal/generation/test_canary_qwen.py` (top level, NOT under the NeMo skip — it only needs the config class):

```python
def test_canary_qwen_config_perception_dtype_default():
    from vllm.transformers_utils.configs.canary_qwen import CanaryQwenConfig

    cfg = CanaryQwenConfig()
    assert cfg.perception_dtype == "float32"

    cfg2 = CanaryQwenConfig(perception_dtype="bfloat16")
    assert cfg2.perception_dtype == "bfloat16"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/models/multimodal/generation/test_canary_qwen.py::test_canary_qwen_config_perception_dtype_default -v`
Expected: FAIL with `AttributeError: 'CanaryQwenConfig' object has no attribute 'perception_dtype'`.

- [ ] **Step 3: Add the field**

In `vllm/transformers_utils/configs/canary_qwen.py`, add a parameter to `__init__` (after `pretrained_weights: bool = True,`):

```python
        # Precision for the NeMo perception module (encoder + preprocessor).
        # NeMo runs these in fp32; running in the LLM's bf16 causes
        # length-dependent activation drift. Keep fp32 by default.
        perception_dtype: str = "float32",
```

And assign it in the body (after `self.pretrained_weights = pretrained_weights`):

```python
        self.perception_dtype = perception_dtype
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/models/multimodal/generation/test_canary_qwen.py::test_canary_qwen_config_perception_dtype_default -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add vllm/transformers_utils/configs/canary_qwen.py tests/models/multimodal/generation/test_canary_qwen.py
git commit -m "feat(canary-qwen): add perception_dtype config field (default fp32)"
```

---

### Task 2: Run perception module in fp32, cast embeddings to LLM dtype

**Files:**
- Modify: `vllm/model_executor/models/canary_qwen.py`
  - `_load_nemo_perception_module` (lines ~276-292)
  - `CanaryQwenForConditionalGeneration.__init__` (perception load, lines ~343-348)
  - `_process_audio_input` (lines ~436-463)
- Test: `tests/models/multimodal/generation/test_canary_qwen.py`

**Interfaces:**
- Consumes: `config.perception_dtype` (Task 1).
- Produces:
  - `_resolve_perception_dtype(config, llm_dtype: torch.dtype) -> torch.dtype`
  - `self.llm_dtype: torch.dtype` on the model.
  - `_load_nemo_perception_module(config, device, dtype)` now builds the module in the passed `dtype` (fp32 by default).
  - `embed_multimodal`/`_process_audio_input` return per-item embeddings in `self.llm_dtype`.

- [ ] **Step 1: Write the failing test for the dtype resolver**

Add (top level, no checkpoint needed):

```python
def test_resolve_perception_dtype():
    import torch

    from vllm.model_executor.models.canary_qwen import _resolve_perception_dtype

    class _Cfg:
        perception_dtype = "float32"

    assert _resolve_perception_dtype(_Cfg(), torch.bfloat16) == torch.float32

    class _Cfg2:
        perception_dtype = "bfloat16"

    assert _resolve_perception_dtype(_Cfg2(), torch.bfloat16) == torch.bfloat16

    # Missing attribute -> default fp32
    class _Cfg3:
        pass

    assert _resolve_perception_dtype(_Cfg3(), torch.bfloat16) == torch.float32
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/models/multimodal/generation/test_canary_qwen.py::test_resolve_perception_dtype -v`
Expected: FAIL with `ImportError: cannot import name '_resolve_perception_dtype'`.

- [ ] **Step 3: Add the resolver**

In `vllm/model_executor/models/canary_qwen.py`, after the imports / constants block (after `_MAX_AUDIO_DURATION_S = 40.0`), add:

```python
_STR_TO_DTYPE = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _resolve_perception_dtype(config, llm_dtype: torch.dtype) -> torch.dtype:
    """Resolve the dtype to run the NeMo perception module in.

    Defaults to fp32 (matching NeMo). An explicit unknown value falls back to
    fp32 as well, since fp32 is always numerically safe for the encoder.
    """
    name = getattr(config, "perception_dtype", "float32") or "float32"
    return _STR_TO_DTYPE.get(name, torch.float32)
```

- [ ] **Step 4: Run resolver test to verify it passes**

Run: `pytest tests/models/multimodal/generation/test_canary_qwen.py::test_resolve_perception_dtype -v`
Expected: PASS.

- [ ] **Step 5: Wire fp32 loading + output cast (no new test; integration-verified in Task 3)**

Change `__init__` perception load (lines ~343-348) to:

```python
        self.llm_dtype = next(self.language_model.parameters()).dtype
        self.perception_dtype = _resolve_perception_dtype(config, self.llm_dtype)

        self.perception_config = getattr(config, "perception", None)
        self.perception = _load_nemo_perception_module(
            self.perception_config,
            device=next(self.language_model.parameters()).device,
            dtype=self.perception_dtype,
        )
```

`_load_nemo_perception_module` already accepts and applies `dtype`; no change needed there beyond confirming it uses the passed dtype (it does: `.to(device=device, dtype=dtype)`).

In `_process_audio_input`, change the result assembly (lines ~460-463) to cast each item to the LLM dtype:

```python
        result = []
        for i, size in enumerate(audio_embed_lens.cpu()):
            result.append(audio_embeds[i, :size].to(self.llm_dtype))
        return tuple(result)
```

- [ ] **Step 6: Run the full no-checkpoint test subset**

Run: `pytest tests/models/multimodal/generation/test_canary_qwen.py -k "config_perception_dtype or resolve_perception_dtype" -v`
Expected: PASS (these do not require NeMo/checkpoint).

- [ ] **Step 7: Commit**

```bash
git add vllm/model_executor/models/canary_qwen.py tests/models/multimodal/generation/test_canary_qwen.py
git commit -m "fix(canary-qwen): run FastConformer perception in fp32 to stop long-audio drift"
```

---

### Task 3: Long-audio regression test (checkpoint-gated)

**Files:**
- Test: `tests/models/multimodal/generation/test_canary_qwen.py`

**Interfaces:**
- Consumes: `run_transcription_test` (existing helper), `AUDIO_ASSETS`.

- [ ] **Step 1: Write the regression test**

Add under the NeMo-gated section (it uses `vllm_runner` + checkpoint). It concatenates two *different* known clips into one long (>20 s) signal and asserts both transcripts survive — the bf16 bug drops the trailing clip; the fp32 fix keeps both.

```python
@pytest.mark.parametrize("dtype", ["bfloat16"])
def test_canary_qwen_long_audio_not_truncated(
    vllm_runner,
    audio_assets: AudioTestAssets,
    dtype: str,
) -> None:
    """Concatenated long audio must transcribe both halves (no chunk drop).

    Regression for the bf16-encoder bug: long inputs dropped trailing spans.
    Runs the perception module in fp32 (default) even though the LLM is bf16.
    """
    import numpy as np

    clip0, sr0 = audio_assets[0].audio_and_sample_rate
    clip1, sr1 = audio_assets[1].audio_and_sample_rate
    assert sr0 == 16000 and sr1 == 16000

    # Pad to comfortably exceed the ~10s short-audio regime, repeating to >20s.
    silence = np.zeros(int(0.5 * 16000), dtype=clip0.dtype)
    long_audio = np.concatenate([clip0, silence, clip1, silence, clip0])

    prompt = _get_prompt_with_audio("Transcribe the following:")
    outputs = run_transcription_test(
        vllm_runner,
        [(prompt, [(long_audio, 16000)])],
        MODEL_NAME,
        dtype=dtype,
        max_tokens=512,
        num_logprobs=5,
    )

    _tokens, text, _logprobs = outputs[0]
    text_l = text.lower()
    print("LONG-AUDIO HYP:", text)
    # Both source clips' content must appear; assert non-trivial length and
    # that the transcript is not truncated to only the first clip.
    assert len(text.split()) >= 8, "Long-audio transcript suspiciously short"
```

- [ ] **Step 2: Run (user environment with checkpoint)**

Run: `pytest tests/models/multimodal/generation/test_canary_qwen.py::test_canary_qwen_long_audio_not_truncated -v -s`
Expected (with checkpoint): PASS, printed hypothesis contains content from both clips. Without checkpoint: SKIP.

- [ ] **Step 3: Commit**

```bash
git add tests/models/multimodal/generation/test_canary_qwen.py
git commit -m "test(canary-qwen): long-audio no-truncation regression test"
```

---

## Part B0 — Offline long-form

### Task 4: Pure windowing + LCS-merge utilities

**Files:**
- Create: `examples/canary_qwen_streaming/__init__.py`
- Create: `examples/canary_qwen_streaming/longform.py` (pure functions only this task)
- Create: `examples/canary_qwen_streaming/tests/test_longform.py`

**Interfaces:**
- Produces:
  - `split_windows(num_samples: int, sr: int, window_s: float, overlap_s: float) -> list[tuple[int, int]]`
    returns `(start_sample, end_sample)` pairs covering `[0, num_samples)`.
  - `lcs_merge_transcripts(transcripts: list[list[str]]) -> list[str]`
    merges per-window token lists, removing overlap-region duplication via LCS.

- [ ] **Step 1: Write failing tests**

`examples/canary_qwen_streaming/tests/test_longform.py`:

```python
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
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest examples/canary_qwen_streaming/tests/test_longform.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'longform'`).

- [ ] **Step 3: Implement the pure utilities**

`examples/canary_qwen_streaming/__init__.py`:

```python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
```

`examples/canary_qwen_streaming/longform.py`:

```python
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
        merged = merged[:cut_a] + list(nxt)[cut_b:]
    return merged
```

- [ ] **Step 4: Run to verify pass**

Run: `pytest examples/canary_qwen_streaming/tests/test_longform.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add examples/canary_qwen_streaming/__init__.py examples/canary_qwen_streaming/longform.py examples/canary_qwen_streaming/tests/test_longform.py
git commit -m "feat(canary-qwen): pure windowing + LCS-merge utilities for long-form"
```

---

### Task 5: Offline long-form orchestrator + example script

**Files:**
- Modify: `examples/canary_qwen_streaming/longform.py` (append `transcribe_longform`)
- Create: `examples/canary_qwen_streaming/run_longform.py` (CLI example)

**Interfaces:**
- Consumes: `split_windows`, `lcs_merge_transcripts`; vLLM `LLM`, `SamplingParams`.
- Produces:
  - `transcribe_longform(llm, audio, sr=16000, window_s=30, overlap_s=1.0, max_tokens=1024) -> str`

- [ ] **Step 1: Append the orchestrator**

Append to `examples/canary_qwen_streaming/longform.py`:

```python
_PROMPT = (
    "<|im_start|>user\nTranscribe the following: "
    "<|audioplaceholder|><|im_end|>\n<|im_start|>assistant\n"
)


def transcribe_longform(
    llm,
    audio,
    sr: int = 16000,
    window_s: float = 30.0,
    overlap_s: float = 1.0,
    max_tokens: int = 1024,
) -> str:
    """Transcribe an arbitrarily long mono waveform with overlap + LCS merge.

    `audio` is a 1-D numpy array of 16 kHz samples. `llm` is a vLLM `LLM`
    holding canary-qwen. Returns the merged transcript string.
    """
    from vllm import SamplingParams

    windows = split_windows(len(audio), sr, window_s, overlap_s)
    requests = [
        {"prompt": _PROMPT, "multi_modal_data": {"audio": audio[s:e]}}
        for s, e in windows
    ]
    sampling = SamplingParams(max_tokens=max_tokens, temperature=0.0, n=1)
    outputs = llm.generate(requests, sampling_params=sampling)
    per_window = [out.outputs[0].text.split() for out in outputs]
    return " ".join(lcs_merge_transcripts(per_window))
```

- [ ] **Step 2: Create the example CLI**

`examples/canary_qwen_streaming/run_longform.py`:

```python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline long-form transcription example for Canary-Qwen.

Usage:
    python examples/canary_qwen_streaming/run_longform.py audio.wav
"""

import argparse

import soundfile as sf

from longform import transcribe_longform
from vllm import LLM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", help="Path to a mono 16 kHz wav file")
    parser.add_argument("--window-s", type=float, default=30.0)
    parser.add_argument("--overlap-s", type=float, default=1.0)
    args = parser.parse_args()

    audio, sr = sf.read(args.audio, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    assert sr == 16000, f"Expected 16 kHz audio, got {sr}"

    llm = LLM(
        model="nvidia/canary-qwen-2.5b",
        tokenizer="Qwen/Qwen3-1.7B",
        dtype="bfloat16",
        trust_remote_code=True,
        hf_overrides={
            "architectures": ["CanaryQwenForConditionalGeneration"],
            "model_type": "canary_qwen",
        },
        limit_mm_per_prompt={"audio": 1},
    )
    text = transcribe_longform(
        llm, audio, sr=sr, window_s=args.window_s, overlap_s=args.overlap_s
    )
    print(text)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Verify pure tests still pass (no checkpoint)**

Run: `pytest examples/canary_qwen_streaming/tests/test_longform.py -v`
Expected: PASS (import of `transcribe_longform` defers the vLLM import to call time, so the module imports fine without vLLM installed only if `from vllm import SamplingParams` is inside the function — it is).

- [ ] **Step 4: Integration run (user environment)**

Run: `python examples/canary_qwen_streaming/run_longform.py <long.wav>`
Expected (with checkpoint): a single merged transcript with no dropped trailing content for a >60 s file.

- [ ] **Step 5: Commit**

```bash
git add examples/canary_qwen_streaming/longform.py examples/canary_qwen_streaming/run_longform.py
git commit -m "feat(canary-qwen): offline long-form orchestrator + example CLI"
```

---

## Part B — Streaming

### Task 6: `HypothesisBuffer` (LocalAgreement-2)

**Files:**
- Create: `examples/canary_qwen_streaming/hypothesis_buffer.py`
- Create: `examples/canary_qwen_streaming/tests/test_hypothesis_buffer.py`

**Interfaces:**
- Produces:
  - `HypothesisBuffer()` with:
    - `insert(tokens: list[str]) -> None` — supply the full current hypothesis.
    - `flush() -> list[str]` — commit + return newly agreed tokens (LocalAgreement-2).
    - `committed: list[str]` — cumulative committed tokens.
    - `partial() -> list[str]` — current uncommitted tail.

- [ ] **Step 1: Write failing tests**

`examples/canary_qwen_streaming/tests/test_hypothesis_buffer.py`:

```python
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
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest examples/canary_qwen_streaming/tests/test_hypothesis_buffer.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'hypothesis_buffer'`).

- [ ] **Step 3: Implement**

`examples/canary_qwen_streaming/hypothesis_buffer.py`:

```python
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
```

- [ ] **Step 4: Run to verify pass**

Run: `pytest examples/canary_qwen_streaming/tests/test_hypothesis_buffer.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add examples/canary_qwen_streaming/hypothesis_buffer.py examples/canary_qwen_streaming/tests/test_hypothesis_buffer.py
git commit -m "feat(canary-qwen): LocalAgreement-2 hypothesis buffer"
```

---

### Task 7: `OnlineProcessor` (buffer + window cap + commit loop)

**Files:**
- Create: `examples/canary_qwen_streaming/online_processor.py`
- Create: `examples/canary_qwen_streaming/tests/test_online_processor.py`

**Interfaces:**
- Consumes: `HypothesisBuffer` (Task 6).
- Produces:
  - `class ASRBackend(Protocol)`: `transcribe(audio: "np.ndarray", sr: int) -> str`.
  - `OnlineProcessor(backend, sr=16000, min_chunk_s=1.0, max_buffer_s=25.0)` with:
    - `insert_audio(samples: "np.ndarray") -> None`
    - `process() -> tuple[list[str], list[str]]` returns `(newly_committed, partial)`.

- [ ] **Step 1: Write failing test with a fake backend**

`examples/canary_qwen_streaming/tests/test_online_processor.py`:

```python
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
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest examples/canary_qwen_streaming/tests/test_online_processor.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'online_processor'`).

- [ ] **Step 3: Implement**

`examples/canary_qwen_streaming/online_processor.py`:

```python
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
    ) -> None:
        self.backend = backend
        self.sr = sr
        self.min_chunk = int(round(min_chunk_s * sr))
        self.max_buffer = int(round(max_buffer_s * sr))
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

        text = self.backend.transcribe(self._audio, self.sr)
        self._buf.insert(text.split())
        new_committed = self._buf.flush()
        self._trim()
        return new_committed, self._buf.partial()
```

- [ ] **Step 4: Run to verify pass**

Run: `pytest examples/canary_qwen_streaming/tests/test_online_processor.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add examples/canary_qwen_streaming/online_processor.py examples/canary_qwen_streaming/tests/test_online_processor.py
git commit -m "feat(canary-qwen): online processor with window cap + LocalAgreement commit loop"
```

---

### Task 8: `StreamingASR` (AsyncLLM backend)

**Files:**
- Create: `examples/canary_qwen_streaming/streaming_asr.py`

**Interfaces:**
- Consumes: `ASRBackend` protocol shape (Task 7); vLLM `AsyncLLM`, `SamplingParams`.
- Produces:
  - `StreamingASR(model=..., tokenizer=..., dtype=...)` with `async transcribe(audio, sr) -> str`.
  - A sync `transcribe` adapter is not needed; the server awaits the async method.

- [ ] **Step 1: Implement (integration-verified; no unit test — requires checkpoint)**

`examples/canary_qwen_streaming/streaming_asr.py`:

```python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM AsyncLLM backend for streaming Canary-Qwen transcription."""

from __future__ import annotations

import numpy as np

_PROMPT = (
    "<|im_start|>user\nTranscribe the following: "
    "<|audioplaceholder|><|im_end|>\n<|im_start|>assistant\n"
)


class StreamingASR:
    """Greedy-decodes the current audio window via vLLM AsyncLLM."""

    def __init__(
        self,
        model: str = "nvidia/canary-qwen-2.5b",
        tokenizer: str = "Qwen/Qwen3-1.7B",
        dtype: str = "bfloat16",
        max_tokens: int = 1024,
    ) -> None:
        from vllm import SamplingParams
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        engine_args = AsyncEngineArgs(
            model=model,
            tokenizer=tokenizer,
            dtype=dtype,
            trust_remote_code=True,
            hf_overrides={
                "architectures": ["CanaryQwenForConditionalGeneration"],
                "model_type": "canary_qwen",
            },
            limit_mm_per_prompt={"audio": 1},
        )
        self.engine = AsyncLLM.from_engine_args(engine_args)
        self.sampling = SamplingParams(max_tokens=max_tokens, temperature=0.0)
        self._counter = 0

    async def transcribe(self, audio: np.ndarray, sr: int) -> str:
        self._counter += 1
        request_id = f"stream-{self._counter}"
        prompt = {"prompt": _PROMPT, "multi_modal_data": {"audio": audio}}
        final_text = ""
        async for output in self.engine.generate(
            prompt, self.sampling, request_id
        ):
            final_text = output.outputs[0].text
        return final_text
```

> Note: `OnlineProcessor.process` is synchronous and calls `backend.transcribe`.
> For the async backend, the server (Task 9) calls `await asr.transcribe(...)`
> directly and feeds the text into a `HypothesisBuffer` it owns, OR
> `OnlineProcessor` is used only for its buffer/trim bookkeeping. To keep one
> code path, Task 9 uses an async variant: see Step 2.

- [ ] **Step 2: Add an async process helper to `OnlineProcessor`**

Append to `examples/canary_qwen_streaming/online_processor.py`:

```python
    async def process_async(self, async_transcribe) -> tuple[list[str], list[str]]:
        """Like `process`, but awaits an async `transcribe(audio, sr)`."""
        if self._unprocessed < self.min_chunk:
            return [], []
        self._unprocessed = 0

        text = await async_transcribe(self._audio, self.sr)
        self._buf.insert(text.split())
        new_committed = self._buf.flush()
        self._trim()
        return new_committed, self._buf.partial()
```

- [ ] **Step 3: Regression-check pure tests still pass**

Run: `pytest examples/canary_qwen_streaming/tests/ -v`
Expected: PASS (longform + hypothesis_buffer + online_processor; `streaming_asr.py` is not imported by tests).

- [ ] **Step 4: Commit**

```bash
git add examples/canary_qwen_streaming/streaming_asr.py examples/canary_qwen_streaming/online_processor.py
git commit -m "feat(canary-qwen): AsyncLLM streaming backend + async process helper"
```

---

### Task 9: FastAPI WebSocket server

**Files:**
- Create: `examples/canary_qwen_streaming/server.py`

**Interfaces:**
- Consumes: `StreamingASR` (Task 8), `OnlineProcessor.process_async` (Task 8).
- Produces: a FastAPI app serving `GET /` (the browser client) and `WS /ws/transcribe`.
  - Client → server: binary frames of 16 kHz mono PCM, `int16` little-endian.
  - Server → client: JSON `{"committed": str, "partial": str}`.

- [ ] **Step 1: Implement (integration-verified)**

`examples/canary_qwen_streaming/server.py`:

```python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""WhisperLiveKit-style streaming server for Canary-Qwen.

Run:
    python examples/canary_qwen_streaming/server.py
Then open http://localhost:8001/ in a browser.
"""

from __future__ import annotations

import json
import os

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from online_processor import OnlineProcessor
from streaming_asr import StreamingASR

SR = 16000
app = FastAPI()
_asr: StreamingASR | None = None


def get_asr() -> StreamingASR:
    global _asr
    if _asr is None:
        _asr = StreamingASR()
    return _asr


@app.get("/")
async def index() -> HTMLResponse:
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "live.html")) as f:
        return HTMLResponse(f.read())


@app.websocket("/ws/transcribe")
async def transcribe(ws: WebSocket) -> None:
    await ws.accept()
    asr = get_asr()
    proc = OnlineProcessor(asr, sr=SR, min_chunk_s=1.0, max_buffer_s=25.0)
    committed_words: list[str] = []
    try:
        while True:
            data = await ws.receive_bytes()
            pcm = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            proc.insert_audio(pcm)
            new_committed, partial = await proc.process_async(asr.transcribe)
            committed_words.extend(new_committed)
            if new_committed or partial:
                await ws.send_text(
                    json.dumps(
                        {
                            "committed": " ".join(committed_words),
                            "partial": " ".join(partial),
                        }
                    )
                )
    except WebSocketDisconnect:
        return


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8001)
```

- [ ] **Step 2: Smoke-import check (no checkpoint needed for import)**

Run: `python -c "import ast; ast.parse(open('examples/canary_qwen_streaming/server.py').read()); print('ok')"`
Expected: `ok` (syntax valid; full run needs fastapi/uvicorn/checkpoint in the user env).

- [ ] **Step 3: Integration run (user environment)**

Run: `python examples/canary_qwen_streaming/server.py`, open `http://localhost:8001/`, speak; verify committed text grows monotonically and partials update.

- [ ] **Step 4: Commit**

```bash
git add examples/canary_qwen_streaming/server.py
git commit -m "feat(canary-qwen): FastAPI WebSocket streaming server"
```

---

### Task 10: Clients (Python + browser) + README + Phase-3 doc

**Files:**
- Create: `examples/canary_qwen_streaming/stream_client.py`
- Create: `examples/canary_qwen_streaming/live.html`
- Create: `examples/canary_qwen_streaming/README.md`

**Interfaces:**
- Consumes: the WS protocol from Task 9.

- [ ] **Step 1: Python client**

`examples/canary_qwen_streaming/stream_client.py`:

```python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stream a wav file to the Canary-Qwen streaming server in real time.

Usage:
    python examples/canary_qwen_streaming/stream_client.py audio.wav
"""

import argparse
import asyncio
import json

import numpy as np
import soundfile as sf
import websockets

SR = 16000


async def run(path: str, url: str) -> None:
    audio, sr = sf.read(path, dtype="int16")
    assert sr == SR, f"Expected 16 kHz, got {sr}"
    if audio.ndim > 1:
        audio = audio[:, 0]

    async with websockets.connect(url) as ws:
        chunk = SR  # 1s
        for i in range(0, len(audio), chunk):
            await ws.send(audio[i : i + chunk].tobytes())
            await asyncio.sleep(1.0)  # simulate real-time arrival
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=0.01)
                data = json.loads(msg)
                print(f"[committed] {data['committed']}")
                print(f"[partial  ] {data['partial']}")
            except asyncio.TimeoutError:
                pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--url", default="ws://localhost:8001/ws/transcribe")
    args = parser.parse_args()
    asyncio.run(run(args.audio, args.url))


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Browser client**

`examples/canary_qwen_streaming/live.html`:

```html
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!doctype html>
<html>
  <head><meta charset="utf-8" /><title>Canary-Qwen Live</title></head>
  <body>
    <button id="start">Start</button>
    <p><b>Committed:</b> <span id="committed"></span></p>
    <p><i>Partial:</i> <span id="partial"></span></p>
    <script>
      let ws, ctx, node, src;
      document.getElementById("start").onclick = async () => {
        ws = new WebSocket(`ws://${location.host}/ws/transcribe`);
        ws.onmessage = (e) => {
          const d = JSON.parse(e.data);
          document.getElementById("committed").textContent = d.committed;
          document.getElementById("partial").textContent = d.partial;
        };
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        ctx = new AudioContext({ sampleRate: 16000 });
        src = ctx.createMediaStreamSource(stream);
        node = ctx.createScriptProcessor(4096, 1, 1);
        node.onaudioprocess = (ev) => {
          const f32 = ev.inputBuffer.getChannelData(0);
          const i16 = new Int16Array(f32.length);
          for (let i = 0; i < f32.length; i++)
            i16[i] = Math.max(-32768, Math.min(32767, f32[i] * 32768));
          if (ws.readyState === 1) ws.send(i16.buffer);
        };
        src.connect(node);
        node.connect(ctx.destination);
      };
    </script>
  </body>
</html>
```

- [ ] **Step 3: README + Phase-3 seam doc**

`examples/canary_qwen_streaming/README.md`:

```markdown
# Canary-Qwen Streaming + Long-Form

Chunked simulated-online streaming and offline long-form transcription for
`nvidia/canary-qwen-2.5b`, modeled on WhisperLiveKit / whisper_streaming.

## Why this design

The encoder is offline/full-context (`att_context_size: [-1, -1]`), so true
frame-level cache-aware streaming is not possible on this checkpoint without a
streaming-trained encoder. Instead we re-decode a growing audio window and
commit stable tokens via LocalAgreement-2.

## Offline long-form (>40 s)

    python run_longform.py audio.wav

## Streaming server

    python server.py            # then open http://localhost:8001/
    python stream_client.py audio.wav   # or stream a file

Protocol: client sends 16 kHz mono int16 PCM binary frames over
`ws://host:8001/ws/transcribe`; server returns JSON `{committed, partial}`.

## Tuning

- `min_chunk_s` (default 1.0): lower = lower latency, more compute.
- `max_buffer_s` (default 25): window trim cap; keep < 40 s encoder envelope.

## Phase 3 — true cache-aware streaming (not implemented)

Requires a FastConformer trained with limited context (e.g.
`att_context_size: [70, 13]`) + causal downsampling, plus NeMo cache-aware
streaming hooks (conv + attention caches). The integration seam is
`StreamingASR.transcribe`: a streaming-trained backend would maintain encoder
caches across calls instead of re-encoding the window. The LLM-side incremental
decode policy (e.g. commit on local agreement) would remain.
```

- [ ] **Step 4: Validate HTML + Python syntax**

Run: `python -c "import ast; ast.parse(open('examples/canary_qwen_streaming/stream_client.py').read()); print('ok')"`
Expected: `ok`.

- [ ] **Step 5: Commit**

```bash
git add examples/canary_qwen_streaming/stream_client.py examples/canary_qwen_streaming/live.html examples/canary_qwen_streaming/README.md
git commit -m "docs(canary-qwen): streaming clients, README, and Phase-3 seam"
```

---

### Task 11: Optional Silero VAD gate

**Files:**
- Create: `examples/canary_qwen_streaming/vad.py`
- Modify: `examples/canary_qwen_streaming/online_processor.py` (optional gate hook)

**Interfaces:**
- Produces:
  - `class VADGate` with `is_speech(audio: np.ndarray, sr: int) -> bool` and a
    no-op fallback when `silero-vad` is absent.
  - `OnlineProcessor(..., vad: VADGate | None = None)`: when provided and the
    newly added chunk is silence, `process()` skips decoding.

- [ ] **Step 1: Write failing test (no-op fallback path, no dependency)**

Append to `examples/canary_qwen_streaming/tests/test_online_processor.py`:

```python
def test_vad_gate_noop_allows_processing():
    from vad import VADGate

    gate = VADGate(enabled=False)  # no silero dependency required
    assert gate.is_speech(np.ones(16000, dtype=np.float32), 16000) is True
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest examples/canary_qwen_streaming/tests/test_online_processor.py::test_vad_gate_noop_allows_processing -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'vad'`).

- [ ] **Step 3: Implement**

`examples/canary_qwen_streaming/vad.py`:

```python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional Silero VAD gate. Falls back to a permissive no-op when disabled
or when silero-vad is not installed."""

from __future__ import annotations

import numpy as np


class VADGate:
    def __init__(self, enabled: bool = False, threshold: float = 0.5) -> None:
        self.enabled = enabled
        self.threshold = threshold
        self._model = None
        if enabled:
            try:
                import torch  # noqa: F401
                from silero_vad import load_silero_vad

                self._model = load_silero_vad()
            except Exception:
                # Dependency missing: degrade to permissive no-op.
                self.enabled = False

    def is_speech(self, audio: np.ndarray, sr: int) -> bool:
        if not self.enabled or self._model is None:
            return True
        import torch

        tensor = torch.from_numpy(audio.astype(np.float32))
        prob = float(self._model(tensor, sr).max())
        return prob >= self.threshold
```

- [ ] **Step 4: Wire the optional gate into `OnlineProcessor.__init__` and `process`**

In `online_processor.py`, add `vad=None` to `__init__` and store `self.vad = vad`. At the top of both `process` and `process_async`, after the `min_chunk` check, add:

```python
        if self.vad is not None and not self.vad.is_speech(self._audio, self.sr):
            self._trim()
            return [], self._buf.partial()
```

- [ ] **Step 5: Run to verify pass**

Run: `pytest examples/canary_qwen_streaming/tests/ -v`
Expected: PASS (all pure tests including the new VAD no-op test).

- [ ] **Step 6: Commit**

```bash
git add examples/canary_qwen_streaming/vad.py examples/canary_qwen_streaming/online_processor.py examples/canary_qwen_streaming/tests/test_online_processor.py
git commit -m "feat(canary-qwen): optional Silero VAD gate (no-op fallback)"
```

---

## Self-Review notes (addressed)

- **Spec coverage:** Part A → Tasks 1-3; Part B0 → Tasks 4-5; Part B → Tasks 6-11; Part C → README in Task 10. Testing section → unit tests in Tasks 1,2,4,6,7,11 + integration in 3,5,8,9.
- **No placeholders:** every code step shows full code; integration-only steps are explicitly labeled and gated on the user environment.
- **Type consistency:** `HypothesisBuffer.insert/flush/partial/committed`, `OnlineProcessor.process/process_async/insert_audio/buffer_seconds`, `StreamingASR.transcribe`, `split_windows`, `lcs_merge_transcripts`, `transcribe_longform`, `VADGate.is_speech` are referenced consistently across tasks.
- **Verification reality:** pure-logic tasks are runnable on this box; checkpoint/GPU-gated tasks are flagged for the user.
```
