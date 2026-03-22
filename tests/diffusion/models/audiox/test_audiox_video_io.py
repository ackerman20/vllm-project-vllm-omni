# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm_omni.diffusion.models.audiox.video_io import (
    adjust_video_duration,
    tensor_to_audiox_video,
)


def test_adjust_video_duration_pad_and_trim():
    x = torch.zeros(3, 3, 224, 224)
    out = adjust_video_duration(x, duration=2.0, target_fps=2)
    assert out.shape[0] == 4
    out2 = adjust_video_duration(out, duration=1.0, target_fps=2)
    assert out2.shape[0] == 2


def test_tensor_to_audiox_video_resize_and_fps():
    t = torch.zeros(10, 3, 64, 64)
    out = tensor_to_audiox_video(t, duration=1.0, target_fps=5)
    assert out.shape == (5, 3, 224, 224)
