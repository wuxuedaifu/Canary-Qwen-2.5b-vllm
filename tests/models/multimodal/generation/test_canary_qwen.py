# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for NVIDIA Canary-Qwen speech recognition model.

This model requires NeMo toolkit to be installed:
    pip install nemo_toolkit[asr]
"""

import json

import numpy as np
import pytest
import pytest_asyncio

from ....conftest import AUDIO_ASSETS, AudioTestAssets, VllmRunner
from ....utils import RemoteOpenAIServer
from ...registry import HF_EXAMPLE_MODELS

MODEL_NAME = "nvidia/canary-qwen-2.5b"

# Audio placeholder token used by Canary-Qwen
AUDIO_PLACEHOLDER = "<|audioplaceholder|>"

# Test prompts for ASR
AUDIO_PROMPTS = AUDIO_ASSETS.prompts(
    {
        "mary_had_lamb": "Transcribe the following:",
        "winning_call": "Transcribe the following:",
    }
)

AudioTuple = tuple[np.ndarray, int]

CHUNKED_PREFILL_KWARGS = {
    "enable_chunked_prefill": True,
    "max_num_seqs": 2,
    "max_num_batched_tokens": 16,
}


def _check_nemo_available():
    """Check if NeMo is available."""
    try:
        import nemo.collections.speechlm2  # noqa: F401

        return True
    except ImportError:
        return False


def test_canary_qwen_config_perception_dtype_default():
    from vllm.transformers_utils.configs.canary_qwen import CanaryQwenConfig

    cfg = CanaryQwenConfig()
    assert cfg.perception_dtype == "float32"

    cfg2 = CanaryQwenConfig(perception_dtype="bfloat16")
    assert cfg2.perception_dtype == "bfloat16"


def test_canary_qwen_config_rope_theta():
    # Regression: the LLM is Qwen3-1.7B (rope_theta=1e6). Using the Qwen2
    # default (1e4) silently corrupts RoPE and truncates long-audio transcripts.
    from vllm.transformers_utils.configs.canary_qwen import CanaryQwenConfig

    cfg = CanaryQwenConfig()
    assert cfg.text_config.rope_theta == 1000000.0
    assert cfg.text_config.model_type == "qwen3"
    # An explicit text_config without rope_theta must still get the Qwen3 value.
    cfg2 = CanaryQwenConfig(text_config={"hidden_size": 2048})
    assert cfg2.text_config.rope_theta == 1000000.0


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


# Decorator for tests requiring NeMo
requires_nemo = pytest.mark.skipif(
    not _check_nemo_available(),
    reason="NeMo toolkit is required for Canary-Qwen model. "
    "Install with: pip install nemo_toolkit[asr,tts]",
)


def _get_prompt_with_audio(question: str) -> str:
    """Create a prompt with audio placeholder for Canary-Qwen.

    Canary-Qwen uses a simple prompt format with the audio placeholder.
    """
    return f"{question} {AUDIO_PLACEHOLDER}"


def run_transcription_test(
    vllm_runner: type[VllmRunner],
    prompts_and_audios: list[tuple[str, list[AudioTuple]]],
    model: str,
    *,
    dtype: str,
    max_tokens: int,
    num_logprobs: int,
    **kwargs,
):
    """Run transcription test with Canary-Qwen model."""
    model_info = HF_EXAMPLE_MODELS.find_hf_info(model)
    model_info.check_available_online(on_fail="skip")
    model_info.check_transformers_version(on_fail="skip")

    # The model's config.json is in NeMo format and doesn't have architectures
    # or model_type. We need to override them to tell vLLM which model/config to use.
    hf_overrides = {
        "architectures": ["CanaryQwenForConditionalGeneration"],
        "model_type": "canary_qwen",
    }

    # The model on HuggingFace has an incorrect tokenizer (audio codec tokenizer)
    # We need to use the LLM's tokenizer. The model will automatically add
    # <|audioplaceholder|> during initialization.
    llm_tokenizer = "Qwen/Qwen3-1.7B"

    with vllm_runner(
        model,
        dtype=dtype,
        enforce_eager=True,
        trust_remote_code=True,
        limit_mm_per_prompt={"audio": 1},
        hf_overrides=hf_overrides,
        tokenizer_name=llm_tokenizer,
        **kwargs,
    ) as vllm_model:
        vllm_outputs = vllm_model.generate_greedy_logprobs(
            [prompt for prompt, _ in prompts_and_audios],
            max_tokens,
            num_logprobs=num_logprobs,
            audios=[audios for _, audios in prompts_and_audios],
        )

    # Verify that tokens were generated
    assert all(tokens for tokens, *_ in vllm_outputs), (
        "No tokens generated for some inputs"
    )

    # Return outputs for further inspection if needed
    return vllm_outputs


@requires_nemo
@pytest.mark.parametrize("dtype", ["bfloat16"])
@pytest.mark.parametrize("max_tokens", [128])
@pytest.mark.parametrize("num_logprobs", [5])
def test_canary_qwen_transcription(
    vllm_runner,
    audio_assets: AudioTestAssets,
    dtype: str,
    max_tokens: int,
    num_logprobs: int,
) -> None:
    """Test basic ASR transcription with Canary-Qwen."""
    # Use the first audio asset for testing
    audio, sr = audio_assets[0].audio_and_sample_rate

    # Canary-Qwen expects 16kHz audio
    assert sr == 16000, f"Expected 16kHz audio, got {sr}Hz"

    prompt = _get_prompt_with_audio("Transcribe the following:")

    outputs = run_transcription_test(
        vllm_runner,
        [(prompt, [audio])],
        MODEL_NAME,
        dtype=dtype,
        max_tokens=max_tokens,
        num_logprobs=num_logprobs,
    )

    # Check that we got some transcription output
    tokens, text, logprobs = outputs[0]
    print(text)
    assert len(tokens) > 0, "No tokens generated"
    assert len(text) > 0, "No text generated"


@requires_nemo
@pytest.mark.parametrize("dtype", ["bfloat16"])
@pytest.mark.parametrize("max_tokens", [64])
@pytest.mark.parametrize("num_logprobs", [5])
@pytest.mark.parametrize(
    "vllm_kwargs",
    [
        pytest.param({}, id="default"),
        pytest.param(CHUNKED_PREFILL_KWARGS, id="chunked_prefill"),
    ],
)
def test_canary_qwen_with_different_configs(
    vllm_runner,
    audio_assets: AudioTestAssets,
    dtype: str,
    max_tokens: int,
    num_logprobs: int,
    vllm_kwargs: dict,
) -> None:
    """Test Canary-Qwen with different vLLM configurations."""
    audio, sr = audio_assets[0].audio_and_sample_rate
    assert sr == 16000, f"Expected 16kHz audio, got {sr}Hz"

    prompt = _get_prompt_with_audio("Transcribe the following:")

    outputs = run_transcription_test(
        vllm_runner,
        [(prompt, [audio])],
        MODEL_NAME,
        dtype=dtype,
        max_tokens=max_tokens,
        num_logprobs=num_logprobs,
        **vllm_kwargs,
    )

    # Verify output
    tokens, text, logprobs = outputs[0]
    print(text)
    assert len(tokens) > 0, "No tokens generated"


@requires_nemo
@pytest.mark.parametrize("dtype", ["bfloat16"])
def test_canary_qwen_long_audio_not_truncated(
    vllm_runner,
    audio_assets: AudioTestAssets,
    dtype: str,
) -> None:
    """Long concatenated audio must not be truncated (fp32 perception).

    Regression for the bf16-encoder bug: long inputs dropped trailing spans.
    The perception module runs in fp32 (default) even though the LLM is bf16.
    `long_audio` ~= clip0 + clip1 + clip0, so it must yield clearly more words
    than clip0 alone; the bf16 bug truncated long audio toward the short length.
    """
    import numpy as np

    clip0, sr0 = audio_assets[0].audio_and_sample_rate
    clip1, sr1 = audio_assets[1].audio_and_sample_rate
    assert sr0 == 16000 and sr1 == 16000

    silence = np.zeros(int(0.5 * 16000), dtype=clip0.dtype)
    long_audio = np.concatenate([clip0, silence, clip1, silence, clip0])

    prompt = _get_prompt_with_audio("Transcribe the following:")
    outputs = run_transcription_test(
        vllm_runner,
        [
            (prompt, [(clip0, 16000)]),
            (prompt, [(long_audio, 16000)]),
        ],
        MODEL_NAME,
        dtype=dtype,
        max_tokens=512,
        num_logprobs=5,
    )
    short_words = len(outputs[0][1].split())
    long_words = len(outputs[1][1].split())
    print("SHORT:", outputs[0][1])
    print("LONG :", outputs[1][1])
    assert long_words >= 1.5 * short_words, (
        f"Long audio truncated: {long_words} words vs short {short_words}"
    )


# Online serving tests
@requires_nemo
@pytest.fixture
def server(audio_assets: AudioTestAssets):
    """Start vLLM server for online serving tests."""
    # The model's config.json is in NeMo format and doesn't have architectures
    # or model_type. We need to override them.
    hf_overrides = {
        "architectures": ["CanaryQwenForConditionalGeneration"],
        "model_type": "canary_qwen",
    }
    # The model on HuggingFace has an incorrect tokenizer (audio codec tokenizer)
    # We need to use the LLM's tokenizer. The model will automatically add
    # <|audioplaceholder|> during initialization.
    llm_tokenizer = "Qwen/Qwen3-1.7B"
    args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--enforce-eager",
        "--limit-mm-per-prompt",
        json.dumps({"audio": 1}),
        "--trust-remote-code",
        "--hf-overrides",
        json.dumps(hf_overrides),
        "--tokenizer",
        llm_tokenizer,
    ]

    with RemoteOpenAIServer(
        MODEL_NAME, args, env_dict={"VLLM_AUDIO_FETCH_TIMEOUT": "30"}
    ) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def client(server):
    """Get async client for online serving tests."""
    async with server.get_async_client() as async_client:
        yield async_client


@requires_nemo
@pytest.mark.asyncio
async def test_canary_qwen_online_serving(
    client, audio_assets: AudioTestAssets
) -> None:
    """Test Canary-Qwen with online serving API."""
    # Use the first audio asset
    audio_asset = audio_assets[0]

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "audio_url", "audio_url": {"url": audio_asset.url}},
                {"type": "text", "text": "Transcribe the following:"},
            ],
        }
    ]

    chat_completion = await client.chat.completions.create(
        model=MODEL_NAME, messages=messages, max_tokens=128
    )

    assert len(chat_completion.choices) == 1
    choice = chat_completion.choices[0]
    # Should either complete or hit length limit
    assert choice.finish_reason in ("stop", "length")
    # Should have some content
    assert choice.message.content is not None
    assert len(choice.message.content) > 0

