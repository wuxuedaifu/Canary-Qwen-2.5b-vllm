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
