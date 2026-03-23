# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Patch AudioX ``AudioAutoencoderConditioner.empty_audio_feat`` hard-coded length.

Upstream: https://github.com/ZeyueT/AudioX (``audiox/models/conditioners.py`` — ``AudioAutoencoderConditioner``)

``empty_audio_feat`` is created as ``torch.zeros(1, 215, out_features)``. The latent sequence length
after ``pretransform.encode`` + ``permute`` + ``proj_out`` depends on the waveform length passed for
reference audio conditioning. When that length does not match the hard-coded 215, substitution with
``torch.where`` raises (e.g. ``The size of tensor a (215) must match the size of tensor b (236)``).
MAF checkpoints use ``AudioAutoencoderConditionerv2``, which does not use this parameter.

This patch resizes ``empty_audio_feat`` per loaded model to match a probe encode at
``audio_conditioning_samples`` (aligned with vLLM-Omni ``AudioXPipeline`` conditioning).
"""

from __future__ import annotations

import torch
from torch import nn


def patch_audio_autoencoder_empty_features(
    model: nn.Module,
    *,
    audio_conditioning_samples: int,
    device: torch.device,
) -> None:
    """Resize ``empty_audio_feat`` on each ``AudioAutoencoderConditioner`` to match encoded latents."""
    from vllm_omni.diffusion.models.audiox.inference.utils import set_audio_channels
    from vllm_omni.diffusion.models.audiox.models.conditioners import AudioAutoencoderConditioner

    for module in model.modules():
        if not isinstance(module, AudioAutoencoderConditioner):
            continue
        with torch.inference_mode():
            audio = torch.zeros(
                1,
                2,
                int(audio_conditioning_samples),
                device=device,
                dtype=torch.float32,
            )
            audio = set_audio_channels(audio, module.pretransform.io_channels)
            latents = module.pretransform.encode(audio)
            latents = latents.permute(0, 2, 1)
            latents = module.proj_out(latents)
            seq_len = latents.shape[1]
            out_features = latents.shape[2]
        new_empty = torch.zeros(1, seq_len, out_features, device=device, dtype=torch.float32)
        if "empty_audio_feat" in module._parameters:
            del module._parameters["empty_audio_feat"]
        module.register_parameter("empty_audio_feat", nn.Parameter(new_empty))
