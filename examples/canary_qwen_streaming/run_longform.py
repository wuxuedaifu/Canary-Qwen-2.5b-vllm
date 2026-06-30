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
