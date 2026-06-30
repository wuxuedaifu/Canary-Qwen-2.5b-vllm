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
