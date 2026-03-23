# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared helpers for AudioX integration (paths, audio/video I/O)."""

from vllm_omni.diffusion.models.audiox.utils.audio_io import (
    coerce_audio_reference,
    load_audiox_reference_from_path,
    tensor_to_reference_audio,
)
from vllm_omni.diffusion.models.audiox.utils.paths import (
    AUDIOX_SRC_ENV,
    audiox_src_root,
    insert_audiox_repo_path,
)
from vllm_omni.diffusion.models.audiox.utils.video_io import (
    adjust_video_duration,
    coerce_video_source,
    normalize_video_spatial,
    read_audiox_video_from_path,
    tensor_to_audiox_video,
)

__all__ = [
    "AUDIOX_SRC_ENV",
    "adjust_video_duration",
    "audiox_src_root",
    "coerce_audio_reference",
    "coerce_video_source",
    "insert_audiox_repo_path",
    "load_audiox_reference_from_path",
    "normalize_video_spatial",
    "read_audiox_video_from_path",
    "tensor_to_audiox_video",
    "tensor_to_reference_audio",
]
