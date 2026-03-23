# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Third-party / upstream workarounds for AudioX inference in vLLM-Omni.

Each submodule documents the upstream bug or limitation. Remove or narrow these patches
once the corresponding upstream project ships a fix (good candidates for GitHub issues).
"""

from vllm_omni.diffusion.models.audiox.patch.audio_autoencoder_conditioner_patch import (
    patch_audio_autoencoder_empty_features,
)
from vllm_omni.diffusion.models.audiox.patch.k_diffusion_patch import (
    patch_k_diffusion_sample_dpmpp_3m_sde,
)

__all__ = [
    "patch_audio_autoencoder_empty_features",
    "patch_k_diffusion_sample_dpmpp_3m_sde",
]
