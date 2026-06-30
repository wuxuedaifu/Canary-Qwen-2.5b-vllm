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
