# Canary-Qwen Concurrency Benchmark: vLLM vs HuggingFace Transformers

**Date:** 2026-07-01
**Model:** `nvidia/canary-qwen-2.5b` (FastConformer encoder + Qwen3-1.7B LLM)
**Hardware:** 1× NVIDIA H200 (per engine)
**vLLM:** this `canary-qwen` branch @ `b260d7c2` (with the `rope_theta` fix), editable + precompiled kernels, `dtype=bfloat16`, `enforce_eager=True`
**HF path:** NeMo `SALM.from_pretrained(...).generate(...)` — the reference stack, which runs Qwen3 via **HuggingFace transformers 4.57.6** with live LoRA

## Workload

- Each request transcribes the same **15.9 s** clip (`mary_had_lamb`, 16 kHz).
- Greedy decoding, output capped at **128 tokens** (natural stop ≈ 40–50 tokens).
- Concurrency `N` = number of requests submitted together; wall time = time to
  finish all `N`. Best of 2 timed runs after a warm-up. Model-load time excluded.
- Metrics: `req/s` (throughput), `×RT` (audio-seconds transcribed per wall-second),
  `out_tok/s` (aggregate generated tokens/second).

## Results

### vLLM (this branch, rope_theta fixed)

| N | wall (s) | req/s | ×RT | out_tok/s |
|---:|---:|---:|---:|---:|
| 1 | 0.61 | 1.64 | 26.1 | 64 |
| 8 | 0.65 | 12.29 | 195.9 | 479 |
| 32 | 0.70 | 45.49 | 725.5 | 1774 |
| 64 | 0.78 | 81.70 | 1303.0 | 3186 |

### HuggingFace transformers (NeMo SALM.generate)

| N | wall (s) | req/s | ×RT | out_tok/s |
|---:|---:|---:|---:|---:|
| 1 | 1.86 | 0.54 | 8.6 | 21 |
| 8 | 2.05 | 3.90 | 62.1 | 152 |
| 32 | 2.95 | 10.84 | 172.9 | 423 |

### Head-to-head (throughput)

| N | vLLM req/s | HF req/s | vLLM speedup |
|---:|---:|---:|---:|
| 1 | 1.64 | 0.54 | **3.0×** |
| 8 | 12.29 | 3.90 | **3.2×** |
| 32 | 45.49 | 10.84 | **4.2×** |

## Analysis

- **vLLM scales far better under concurrency.** Its wall time is nearly flat as
  `N` grows (0.61 s → 0.78 s from N=1 → 64) thanks to continuous batching, so
  throughput rises almost linearly (1.6 → 81.7 req/s). HF's static batching makes
  wall time grow with `N` (1.86 s → 2.95 s from N=1 → 32), so throughput saturates
  much sooner.
- **The advantage widens with load:** ~3× at N=1, ~4.2× at N=32. At N=64 vLLM
  sustains 81.7 req/s (~1300× real-time on one GPU).
- **Single-request latency also favors vLLM** (0.61 s vs 1.86 s, ~3×), partly
  because the HF path re-runs Python-level generation per step.
- **Conservative for vLLM:** these numbers use `enforce_eager=True` (CUDA graphs
  disabled). Enabling CUDA graphs would increase vLLM's decode throughput further.
- **Correctness parity:** with the `rope_theta` fix, vLLM's transcripts match the
  HF/NeMo reference (verified separately: 16 s → 38 words vs NeMo 37; 83.6 s →
  full 102 words). So the speed comparison is at equal output quality.

## Caveats

- Same-clip workload (fixed 15.9 s, ~50 output tokens); mixed lengths would shift
  absolute numbers but not the batching-scalability conclusion.
- One H200 per engine; no tensor/pipeline parallelism.
- HF path is NeMo's `SALM.generate` (the intended reference), not a hand-tuned HF
  batching loop; it represents the realistic "run it the documented way" baseline.

## Reproduce

Scripts: `/data/dai_fu/canary-test/bench_vllm.py`, `bench_hf.py`
(venv `/data/dai_fu/canary-test/venv`, checkpoint `/data/dai_fu/canary-test/ckpt`).
