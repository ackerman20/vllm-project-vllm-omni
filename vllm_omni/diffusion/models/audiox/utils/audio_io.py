# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Upstream: https://github.com/ZeyueT/AudioX/blob/main/audiox/data/utils.py (load_and_process_audio)

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def load_audiox_reference_from_path(
    path: str,
    sample_rate: int,
    seconds_start: float,
    seconds_total: float,
) -> torch.Tensor:
    """Load and crop/pad waveform like upstream ``load_and_process_audio`` (requires ``torchaudio``)."""
    import torchaudio

    audio_tensor, _sr = torchaudio.load(path)
    start_index = int(sample_rate * seconds_start)
    target_length = int(sample_rate * seconds_total)
    end_index = start_index + target_length
    audio_tensor = audio_tensor[:, start_index:end_index]
    if audio_tensor.shape[1] < target_length:
        pad_length = target_length - audio_tensor.shape[1]
        audio_tensor = F.pad(audio_tensor, (pad_length, 0))
    return audio_tensor


def tensor_to_reference_audio(
    wav: torch.Tensor,
    *,
    model_sample_rate: int,
    seconds_start: float,
    seconds_total: float,
    device: torch.device,
) -> torch.Tensor:
    """Coerce in-memory audio to ``[2, T]`` float32 with length ``seconds_total`` at ``model_sample_rate``."""
    x = wav.float()
    if x.dim() == 1:
        x = x.unsqueeze(0)
    if x.shape[0] == 1:
        x = x.repeat(2, 1)
    elif x.shape[0] > 2:
        x = x[:2]

    target = int(model_sample_rate * seconds_total)
    start = int(model_sample_rate * seconds_start)
    end = start + target
    x = x[:, start:end]
    if x.shape[1] < target:
        x = F.pad(x, (target - x.shape[1], 0))
    elif x.shape[1] > target:
        x = x[:, :target]
    return x.to(device=device, dtype=torch.float32)


def coerce_audio_reference(
    source: Any,
    *,
    model_sample_rate: int,
    seconds_start: float,
    seconds_total: float,
    device: torch.device,
) -> torch.Tensor:
    """Path (file) or ``[C, T]`` / ``[T]`` tensor reference for AudioX ``audio_prompt`` conditioning."""
    if isinstance(source, str):
        t = load_audiox_reference_from_path(source, model_sample_rate, seconds_start, seconds_total)
        return t.to(device=device, dtype=torch.float32)
    if isinstance(source, torch.Tensor):
        return tensor_to_reference_audio(
            source,
            model_sample_rate=model_sample_rate,
            seconds_start=seconds_start,
            seconds_total=seconds_total,
            device=device,
        )
    try:
        import numpy as np

        if isinstance(source, np.ndarray):
            return tensor_to_reference_audio(
                torch.from_numpy(source),
                model_sample_rate=model_sample_rate,
                seconds_start=seconds_start,
                seconds_total=seconds_total,
                device=device,
            )
    except ImportError:
        pass
    raise TypeError(f"Unsupported audio reference type: {type(source)!r}")
