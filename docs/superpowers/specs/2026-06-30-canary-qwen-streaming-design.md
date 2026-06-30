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

## Root cause (diagnosed)

The encoder is NeMo's own module, so identical code should give identical
activations — *if the inputs and precision match*. They do not match on
**precision**:

`canary_qwen.py` loads the perception module as

```python
AudioPerceptionModule(perception_config).to(device=device, dtype=dtype).eval()
```

where `dtype` is the **LLM's bfloat16**. This casts the entire FastConformer
encoder (and the mel-spectrogram preprocessor's buffers) to bf16.

- NeMo's reference inference runs the encoder in **fp32**, and
  `FilterbankFeatures.forward` explicitly forces fp32 for the STFT and mel
  filterbank via `torch.autocast(enabled=False)`.
- bf16 carries ~3 significant decimal digits. Each of the 32 Conformer blocks
  (rel-pos self-attention + depthwise conv + 2 FFNs) adds rounding error. The
  error **compounds with sequence length** (more time steps, more attention
  interactions), so short audio stays within tolerance while long audio drifts
  until the LLM's audio-conditioning embeddings are wrong enough that decoding
  skips spans.

### Ruled out

- **Token-count / `masked_scatter` misalignment.** `_estimate_audio_tokens`
  was checked against NeMo's `get_seq_len` and `calc_length`. They match
  exactly: NeMo computes `floor((L + add_pad)/stride + 1.0)` and the port
  computes `floor((L + add_pad)/stride) + 1.0`, which are equal because
  `floor(x + 1.0) == floor(x) + 1`. The mel-length `floor((L + pad - n_fft)/hop)`
  also matches (no `+1` in either). So placeholder count == encoder frame count;
  this is not the bug.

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

## Part A — Precision fix

**Files:** `vllm/model_executor/models/canary_qwen.py`,
`vllm/transformers_utils/configs/canary_qwen.py`.

1. `_load_nemo_perception_module(config, device, dtype)` — build the module in
   `torch.float32` regardless of the LLM dtype. Accept an explicit
   `perception_dtype` argument.
2. `CanaryQwenForConditionalGeneration.__init__` — read
   `perception_dtype` from the HF config (default `"float32"`), resolve to a
   `torch.dtype`, and pass it to the loader. Keep a record of the LLM dtype for
   the output cast.
3. `_process_audio_input` — keep `audio_signal` in fp32 (already the case), run
   the encoder in fp32, then cast the returned per-item embeddings to the LLM
   dtype before returning. (`_merge_multimodal_embeddings`'s `masked_scatter_`
   already casts to the text-embedding dtype, so this is belt-and-suspenders and
   keeps `embed_multimodal` outputs in the expected dtype.)
4. `load_weights` — unchanged in logic; perception weights now load into fp32
   params (values upcast cleanly).

**Config:** add `perception_dtype: str = "float32"` to `CanaryQwenConfig`.

**Risk:** fp32 encoder uses more memory and is slower than bf16. Acceptable:
the encoder is small relative to the LLM, runs once per request under
`no_grad`, and correctness is the priority. The knob allows opting back into
bf16 for experiments.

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
batch `llm.generate`), independent of the streaming server. It reuses the same
fixed fp32 encoder path from Part A.

**Defaults:** `window_s=30`, `overlap_s=1`, configurable.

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
- Extend `tests/models/multimodal/generation/test_canary_qwen.py`:
  - Long-audio (>20 s) test asserting the fp32 path does not truncate the
    transcript and matches expected reference text (WER threshold).
  - Numerical guard: encoder embeddings for a long clip match a saved/NeMo
    reference within fp32 tolerance. Skipped if NeMo unavailable.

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
