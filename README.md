# Canary-Qwen-2.5B on vLLM

Fast, high-throughput inference for NVIDIA
[**canary-qwen-2.5b**](https://huggingface.co/nvidia/canary-qwen-2.5b) — a
Speech-Augmented Language Model (SALM: FastConformer encoder + Qwen3-1.7B LLM) —
running on [vLLM](https://github.com/vllm-project/vllm).

This is a fork of vLLM that adds the `canary_qwen` model, **fixes the long-audio
transcript-truncation bug** in the original WIP port, and includes a
WhisperLiveKit-style streaming server. (Upstream vLLM's README is preserved as
[`README.vllm.md`](README.vllm.md).)

---

## The fix (why long audio now works)

The original port only worked for short audio (< ~10 s); longer inputs "removed
big chunks of transcripts." **Root cause: a wrong RoPE base frequency.**

`CanaryQwenConfig` built the LLM's `text_config` as a `Qwen2Config` with no
`rope_theta`, which defaults to **10 000** — but the Qwen3-1.7B backbone uses
**`rope_theta = 1 000 000`**. A 100×-wrong RoPE base corrupts positional encoding
in a *length-dependent* way: short audio is fine, long audio's later positions
drift until attention collapses and whole spans are dropped.

The fix builds `text_config` as a `Qwen3Config` with the real Qwen3-1.7B values
(`rope_theta=1e6`, `head_dim=128`, `max_position_embeddings=40960`).

| Audio length | Before (rope_theta=10000) | After (rope_theta=1e6) | NeMo reference |
|---|---|---|---|
| 16 s | 20 words (middle dropped) | **38 words — full** | 37 words |
| 32 s | 8 words (destroyed) | **74 words — full** | — |
| 83.6 s | ~8 words | **102 words — full** | — |

Verified end-to-end against NeMo's own `SALM.generate` on an H200.

---

## Install

Requires an NVIDIA GPU, and [NeMo](https://github.com/NVIDIA/NeMo) for the
FastConformer perception module.

```bash
# 1) PyTorch (match your CUDA; cu129 shown)
pip install torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu129

# 2) This fork (precompiled kernels — no local CUDA compile needed)
git clone https://github.com/wuxuedaifu/Canary-Qwen-2.5b-vllm.git
cd Canary-Qwen-2.5b-vllm
VLLM_USE_PRECOMPILED=1 pip install -e . --no-build-isolation

# 3) NeMo (provides the FastConformer AudioPerceptionModule)
pip install "nemo_toolkit[asr,tts]"
```

The model's tokenizer on the Hub is an audio-codec tokenizer, so always pass the
**LLM tokenizer** `Qwen/Qwen3-1.7B`. The Hub `config.json` is in NeMo format;
supply `model_type` / `architectures` via `hf_overrides` (below) or add them to
`config.json`.

---

## Quickstart

### Offline (Python)

```python
from vllm import LLM, SamplingParams

PROMPT = ("<|im_start|>user\nTranscribe the following: "
          "<|audioplaceholder|><|im_end|>\n<|im_start|>assistant\n")

llm = LLM(
    model="nvidia/canary-qwen-2.5b",
    tokenizer="Qwen/Qwen3-1.7B",
    dtype="bfloat16",
    trust_remote_code=True,
    hf_overrides={"architectures": ["CanaryQwenForConditionalGeneration"],
                  "model_type": "canary_qwen"},
    limit_mm_per_prompt={"audio": 1},
    max_model_len=2048,
)

# `audio` is a 16 kHz mono numpy array (resample first if needed)
out = llm.generate(
    [{"prompt": PROMPT, "multi_modal_data": {"audio": audio}}],
    SamplingParams(max_tokens=1024, temperature=0.0),
)
print(out[0].outputs[0].text)
```

### OpenAI-compatible server

```bash
vllm serve nvidia/canary-qwen-2.5b \
  --tokenizer Qwen/Qwen3-1.7B \
  --hf-overrides '{"architectures":["CanaryQwenForConditionalGeneration"],"model_type":"canary_qwen"}' \
  --max-model-len 2048 --max-num-seqs 512
```

Then POST an `audio_url` chat completion with the text
`Transcribe the following: <|audioplaceholder|>`.

### Streaming (real-time partials)

A WhisperLiveKit-style streaming server (LocalAgreement-2 + WebSocket) lives in
[`examples/canary_qwen_streaming/`](examples/canary_qwen_streaming/) — see its
README for the server, browser/Python clients, and offline long-form utility.

---

## Transcription examples

`nvidia/canary-qwen-2.5b`, greedy decoding, single H200, this fork:

| Audio | Duration | Orig. SR | Latency | Words | Transcription (verbatim) |
|---|---:|---:|---:|---:|---|
| `mary_had_lamb` | 15.9 s | 16 kHz | 0.81 s | 38 | "The first words I spoke in the original corn graph. A little piece of practical poetry. Mary had a little lamb, its feet was white as snow, and everywhere that Mary went the lamb was sure to go" |
| `winning_call` | 25.4 s | 44.1 kHz | 1.03 s | 57 | "And the old one pitcher on the way to Edgar Martinez ... down the left field line for a base hit, here comes Joy, here is Junior to third base, they're gonna wave it in, the throw to the plate will be late, the Mariners are going to play for the American League Championship" |
| `mary+winning` ×2 (concat) | 83.6 s | 16 kHz | 1.80 s | 102 | "The first words I spoke in the original ... Mary had a little lamb ... And the old one pitcher on the way to Edgar Martinez ... the Mariners are going to play for the American League Championship, I don't believe it, it just continues" |

(Word errors like "corn graph" ↔ "phonograph" are the model's own; the point is
that no spans are dropped at any length.)

---

## Performance: concurrency & latency

Same 15.9 s clip per request, greedy, `max_tokens=128`, single H200, `bfloat16`,
`enforce_eager` (CUDA graphs off — vLLM is even faster with them on).

### vLLM concurrency scaling (this fork)

| Concurrent requests | Batch latency | Throughput | Real-time factor |
|---:|---:|---:|---:|
| 1 | 0.62 s | 1.6 req/s | 26× |
| 8 | 0.66 s | 12.1 req/s | 193× |
| 16 | 0.67 s | 24.0 req/s | 383× |
| 32 | 0.70 s | 45.9 req/s | 731× |
| 64 | 0.79 s | 80.6 req/s | 1286× |

Latency stays nearly flat as concurrency rises (continuous batching), so
throughput scales almost linearly to **~80 req/s (~1300× real-time) on one GPU**.

### vLLM vs HuggingFace Transformers (NeMo `SALM.generate`)

Identical audio, identical output quality (both full transcripts after the fix):

| Concurrent requests | vLLM (this fork) | HF Transformers | vLLM speedup |
|---:|---:|---:|---:|
| 1 | 1.6 req/s | 0.54 req/s | **3.0×** |
| 8 | 12.1 req/s | 3.9 req/s | **3.1×** |
| 32 | 45.9 req/s | 10.8 req/s | **4.2×** |

HF's static batching makes wall time grow with concurrency (1.86 s → 2.95 s at
N=1→32), while vLLM's stays ~flat — so vLLM's advantage widens under load, from
~3× at N=1 to **~4.2× at N=32**.

---

## Credits

- Built on [vLLM](https://github.com/vllm-project/vllm).
- Speech encoder + reference inference from [NVIDIA NeMo](https://github.com/NVIDIA/NeMo).
- Original WIP Canary-Qwen vLLM port by
  [@pzelasko](https://github.com/pzelasko/vllm/tree/canary-qwen); this fork
  finishes it (long-audio fix + streaming).
- Streaming design adapted from
  [WhisperLiveKit](https://github.com/QuentinFuxa/WhisperLiveKit) /
  whisper_streaming (LocalAgreement-2).
