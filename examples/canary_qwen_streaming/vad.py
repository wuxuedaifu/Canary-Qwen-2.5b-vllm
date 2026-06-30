# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional Silero VAD gate. Falls back to a permissive no-op when disabled
or when silero-vad is not installed."""

from __future__ import annotations

import numpy as np


class VADGate:
    def __init__(self, enabled: bool = False, threshold: float = 0.5) -> None:
        self.enabled = enabled
        self.threshold = threshold
        self._model = None
        if enabled:
            try:
                import torch  # noqa: F401
                from silero_vad import load_silero_vad

                self._model = load_silero_vad()
            except Exception:
                # Dependency missing: degrade to permissive no-op.
                self.enabled = False

    def is_speech(self, audio: np.ndarray, sr: int) -> bool:
        if not self.enabled or self._model is None:
            return True
        import torch

        tensor = torch.from_numpy(audio.astype(np.float32))
        prob = float(self._model(tensor, sr).max())
        return prob >= self.threshold
