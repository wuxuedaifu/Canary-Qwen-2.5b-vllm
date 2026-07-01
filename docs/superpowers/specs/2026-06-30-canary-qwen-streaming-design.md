# Canary-Qwen vLLM: Long-Audio Fix + Long-Form + WhisperLiveKit-Style Streaming

Date: 2026-06-30
Branch: `canary-qwen`
Status: Approved design (pending written-spec review)

## Background

`nvidia/canary-qwen-2.5b` is a Speech-Augmented Language Model (SALM):

- **Encoder:** NeMo FastConformer (`ConformerEncoder`), loaded via NeMo's
  `AudioPerceptionModule`. Config from the checkpoint:
  `self_attention_model: rel_pos`, `att_context_size: [-1, -1]` (full
  bidirectional context), `causal_downsampling: false`,
  `conv_norm_type: batch_norm`, `conv_kernel_size: 9`, `n_layers: 32`,
  `d_model: 1024`, `subsampling_factor: 8`, `pos_emb_max_len: 5000`.
- **Decoder:** Qwen3-1.7B with merged LoRA, served by vLLM's `Qwen3ForCausalLM`.
- **Connector:** perception module projects encoder frames into the LLM
  embedding space; the projected frames replace `<|audioplaceholder|>`
  placeholder tokens in the prompt.

The vLLM port lives in:
- `vllm/model_executor/models/canary_qwen.py`
- `vllm/transformers_utils/configs/canary_qwen.py`
- `tests/models/multimodal/generation/test_canary_qwen.py`

## Problem statement

Transcription is correct for short audio (< ~10 s) but for longer audio the
model "removes big chunks of transcripts." The original author observed that
the encoder's intermediate activations diverge from a pure-NeMo run, with the
divergence growing with input length.

## Root cause (CONFIRMED — corrected 2026-07-01)

> This section was rewritten after an end-to-end investigation on an H200 with
> the real checkpoint + NeMo. The original hypothesis in this spec (bf16
> precision in the perception encoder) was **wrong** — see "Investigation" below.

**The LLM's `rope_theta` was 100× too small.** `CanaryQwenConfig` built the LLM
`text_config` as a **`Qwen2Config` with no `rope_theta`**, which defaults to
**10000**. The backbone is **Qwen3-1.7B, which uses `rope_theta = 1_000_000`**.
A 100×-wrong RoPE base frequency corrupts positional encoding in a
**length-dependent** way: at small positions (short audio) the phase error is
negligible, but it accumulates with position, so long audio's later tokens get
badly wrong RoPE and attention collapses — the model drops increasingly large
transcript chunks. Short audio (<~10 s) transcribes fine; longer audio degrades.
This matches every reported symptom, and it is deterministic (fp32 == bf16).

**Fix:** `configs/canary_qwen.py` now builds `text_config` as a `Qwen3Config`
with the real Qwen3-1.7B values (`rope_theta=1_000_000`, `head_dim=128`,
`max_position_embeddings=40960`), and injects `rope_theta` when a partial
`text_config` is supplied. Verified vs NeMo: 16 s 20 w → **38 w** (NeMo 37 w),
32 s 8 w → **74 w**, 83.6 s → full 102 w. Regression test
`test_canary_qwen_config_rope_theta`.

### How it was found (per-layer hidden-state diff)

Feeding vLLM's exact layer-0 input into HF-transformers Qwen3 and diffing every
decoder layer showed divergence starting at **layer 1** and compounding to a
cosine-0.46 collapse at the final layer — and it was **identical in fp32 and
bf16** (deterministic → functional, not numerical). A functional layer-1
divergence in standard Qwen3 pointed at a config/RoPE mismatch, which traced to
`rope_theta`.

### Ruled out (each with direct evidence on the real model)

- **bf16 precision (the original hypothesis in this spec).** fp32 and bf16
  perception — and fp32 vs bf16 for the whole model — give **byte-identical**
  truncated output. Not the cause. (The encoder-fp32 change was kept only as a
  harmless correctness nicety; it does **not** fix the bug.)
- **Encoder feed/weights.** vLLM's perception output vs NeMo's on the same
  waveform: **cosine 1.0000**, 0.13 % rel diff. The audio embeddings are correct.
- **Token-count / `masked_scatter` misalignment.** `_estimate_audio_tokens`
  equals the encoder's actual frame count exactly at runtime (est == actual for
  every clip). Not the bug.
- **Prompt tokens.** Byte-identical to NeMo's `PromptFormatter("qwen")`.
- **LoRA merge.** Merging LoRA in HF (`merge_and_unload`) still transcribes
  fully — merge is fine.
- **Positions, chunked prefill, attention backend.** position_ids are a clean
  0→213 monotonic; disabling chunked prefill and switching FlashAttention↔Triton
  all leave the truncation unchanged.

## Goals

1. **A — Precision fix:** long audio transcribes correctly (parity with NeMo).
2. **B0 — Offline long-form:** transcribe files longer than the ~40 s encoder
   envelope in a single `generate()` call.
3. **B — Streaming:** WhisperLiveKit-style chunked simulated-online streaming
   with low-latency partial + committed transcripts over WebSocket.
4. **C — Phase 3 seam (doc only):** document where true cache-aware streaming
   would attach; do not build it (requires a streaming-trained encoder).

## Non-goals

- Retraining or fine-tuning the encoder for limited-context streaming.
- True frame-level cache-aware streaming on this checkpoint (infeasible without
  a streaming-trained encoder; see Part C).
- Changes to vLLM's OpenAI-compatible server. The streaming layer is a separate
  process that uses vLLM as a library.

---

## Part A — The actual fix: correct `rope_theta` (commit `b260d7c2`)

**File:** `vllm/transformers_utils/configs/canary_qwen.py`.

Build the LLM `text_config` as a **`Qwen3Config`** with the real Qwen3-1.7B
values instead of a `Qwen2Config` with defaulted `rope_theta`:

- default `text_config`: `Qwen3Config(rope_theta=1_000_000.0, head_dim=128,
  max_position_embeddings=40960, hidden_size=2048, intermediate_size=6144,
  num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8,
  rms_norm_eps=1e-6, vocab_size=151936, tie_word_embeddings=True)`;
- when a partial `text_config` dict is supplied, `setdefault("rope_theta",
  1_000_000.0)` before constructing `Qwen3Config(**text_config)`.

**Test:** `test_canary_qwen_config_rope_theta` asserts `rope_theta == 1e6` and
`model_type == "qwen3"` for both the default and a partial `text_config`.

### Part A′ — perception fp32 (kept, but NOT the fix)

The `perception_dtype`/fp32-encoder change (running the NeMo perception module
in fp32, casting only outputs to the LLM dtype) is retained as a harmless
correctness nicety that matches NeMo, but empirically it does **not** change the
transcript (fp32 == bf16). It can be reverted for a minimal diff without
affecting the fix. It is NOT required for correctness.

---

## Part B0 — Offline long-form (>40 s)

**File:** new helper in `canary_qwen.py` (or a small sibling module), invoked
when a single audio is longer than `window_s` (default 30 s).

Algorithm (overlapping windows + merge), following the paper's long-form recipe:

1. Split the waveform into windows of `window_s` (default 30 s) with `overlap_s`
   overlap (default 1 s).
2. Run the perception encoder on each window (batched) to get per-window audio
   embeddings; decode each window's transcript via the LLM.
3. Merge adjacent window transcripts by **Longest Common Subsequence** alignment
   over the overlap region (drop duplicated tokens in the seam), matching the
   paper's LCS merge.

This is exposed as an offline utility (used by the example/eval script and by
batch `llm.generate`), independent of the streaming server.

**Defaults:** `window_s=30`, `overlap_s=1`, configurable. NOTE: with the
`rope_theta` fix (Part A), single-shot `llm.generate` now transcribes long audio
correctly (verified to 83.6 s), so this offline windowing is no longer required
for correctness — it remains useful only for audio beyond the model's position
envelope. Before the fix, a ≤8 s window was needed to stay under the truncation
threshold; that workaround is now unnecessary.

---

## Part B — Streaming layer (WhisperLiveKit-style)

A self-contained streaming server that wraps the fixed model via vLLM's
`AsyncLLM`. Modeled on WhisperLiveKit / whisper_streaming. Lives under
`examples/canary_qwen_streaming/` (does not modify vLLM core serving).

### Components

- **`StreamingASR`** — holds one canary-qwen `AsyncLLM`. `transcribe(window)`
  builds the standard prompt
  (`<|im_start|>user\nTranscribe the following: <|audioplaceholder|><|im_end|>\n<|im_start|>assistant\n`)
  with `multi_modal_data={"audio": window}` and greedy-decodes the current
  audio window to text.
- **`HypothesisBuffer`** — compact port of whisper_streaming's LocalAgreement-2:
  tracks `committed`, `buffer`, `new`; on `insert(tokens)` commits the longest
  prefix that the last two hypotheses agree on; returns `(committed, partial)`.
  Operates on token/word sequences (no timestamps needed).
- **`OnlineProcessor`** — accumulates incoming PCM; every `min_chunk_s` of new
  audio, calls `StreamingASR.transcribe(window)`, feeds the result to
  `HypothesisBuffer`, emits newly committed + current partial, and trims the
  audio buffer.
- **WebSocket server** (FastAPI, `/ws/transcribe`) — client streams 16 kHz mono
  PCM (int16 or float32) frames; server returns JSON
  `{"committed": str, "partial": str}` per update.
- **VAD gate (optional, default off)** — pluggable Silero VAD to skip silence
  and provide safe trim points; degrades gracefully if the dependency is
  absent.
- **Clients** — a minimal browser page (`live.html`) and a Python WebSocket
  client (`stream_client.py`).

### Key adaptation vs WhisperLiveKit

Canary-qwen emits text **without word timestamps**, so WhisperLiveKit's
timestamp-based buffer trimming is unavailable. LocalAgreement itself only needs
the token sequence, so commitment is unaffected. For trimming we substitute:

- a **window cap** `max_buffer_s` (default **25 s**, safely under the 40 s /
  `pos_emb_max_len` envelope); when exceeded, drop the oldest audio and advance
  the committed anchor, and
- optional **VAD-silence** trim points when the VAD gate is enabled.

### Data flow

```
client PCM ─▶ AudioBuffer ─▶ (VAD?) ─▶ AsyncLLM.transcribe(window)
          ─▶ HypothesisBuffer.insert ─▶ commit stable prefix
          ─▶ WS {committed, partial} ─▶ trim buffer
```

### Defaults (tunable)

- `min_chunk_s = 1.0` (latency vs compute)
- `max_buffer_s = 25` (trim cap)
- `window_s = 30`, `overlap_s = 1` (offline long-form)
- greedy decode (`temperature=0`)

### Error handling

- **Backpressure:** if decode is slower than audio arrival, coalesce buffered
  audio and decode only the latest window (drop intermediate decodes, never drop
  audio).
- **Reconnect:** per-connection `OnlineProcessor` state; clean teardown on
  disconnect.
- **Window cap:** hard-enforced so the encoder never exceeds its envelope.
- **Missing deps:** VAD optional; server runs without it.

---

## Part C — Phase 3 seam (documented, not built)

True frame-level cache-aware streaming (constant-latency conv + attention
caches) requires a FastConformer trained with **limited** context
(`att_context_size` like `[70, 13]`) and causal downsampling. This checkpoint is
full-context (`[-1, -1]`), so forcing limited context at inference would cause a
train/test mismatch and degrade accuracy. We document the integration seam (a
`StreamingASR` backend interface where NeMo cache-aware streaming hooks would
attach) so a future streaming-trained encoder can drop in, but we do not
implement it.

---

## Testing

**Part A**
- `test_canary_qwen_config_rope_theta` (pure config, no checkpoint): asserts the
  default and partial `text_config` resolve `rope_theta == 1_000_000.0` and
  `model_type == "qwen3"`. This is the real regression guard.
- `test_canary_qwen_long_audio_not_truncated` (checkpoint-gated): a >20 s clip
  must not truncate. With the `rope_theta` fix this now passes; before it, long
  audio dropped chunks.

**Part B0**
- Unit test for the LCS overlap merge (deterministic token lists).
- A >40 s clip transcribed via the long-form path ≈ ground truth (WER
  threshold).

**Part B**
- Unit tests for `HypothesisBuffer` LocalAgreement-2 commit logic with crafted
  hypothesis sequences (commit only on agreement; never un-commit).
- Offline simulation: feed a known wav to `OnlineProcessor` in `min_chunk_s`
  slices; assert the final committed transcript ≈ the one-shot transcript
  (WER threshold).

## Verification environment note

The dev box has 8× H200 GPUs but no activated env with `vllm`/`nemo` importable
and no cached `nvidia/canary-qwen-2.5b` checkpoint was found. End-to-end runs
(server + real audio) require the user to provide the environment + checkpoint.
Unit tests that do not require the checkpoint (HypothesisBuffer, LCS merge,
`_estimate_audio_tokens`) run without it.

## Rollout order

1. Part A (precision fix) — smallest, highest value, unblocks correct output.
2. Part B0 (offline long-form) — reuses the fixed encoder, enables batch eval.
3. Part B (streaming server) — builds on A.
4. Part C — documentation only.
