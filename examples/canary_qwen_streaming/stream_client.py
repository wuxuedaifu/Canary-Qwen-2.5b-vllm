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
