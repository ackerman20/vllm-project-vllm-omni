# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Upstream: https://github.com/ZeyueT/AudioX/blob/main/audiox/data/utils.py (read_video, adjust_video_duration)

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def adjust_video_duration(video_tensor: torch.Tensor, duration: float, target_fps: int) -> torch.Tensor:
    current_duration = video_tensor.shape[0]
    target_duration = int(duration * target_fps)
    if current_duration > target_duration:
        return video_tensor[:target_duration]
    if current_duration < target_duration:
        last_frame = video_tensor[-1:]
        repeat_times = target_duration - current_duration
        return torch.cat((video_tensor, last_frame.repeat(repeat_times, 1, 1, 1)), dim=0)
    return video_tensor


def normalize_video_spatial(frames: torch.Tensor, size: int = 224) -> torch.Tensor:
    """Resize [T, C, H, W] to square ``size`` if needed."""
    if frames.dim() != 4:
        raise ValueError(f"Expected video [T, C, H, W], got shape {tuple(frames.shape)}")
    _, _, h, w = frames.shape
    if h == size and w == size:
        return frames
    return F.interpolate(frames, size=(size, size), mode="bicubic", align_corners=False)


def tensor_to_audiox_video(frames: torch.Tensor, *, duration: float, target_fps: int) -> torch.Tensor:
    """Coerce an in-memory tensor to upstream ``read_video`` output layout."""
    if frames.dtype != torch.float32:
        frames = frames.float()
    if frames.max() > 1.5:
        frames = frames / 255.0
    frames = normalize_video_spatial(frames)
    out = adjust_video_duration(frames, duration, target_fps)
    expected_t = int(duration * target_fps)
    if out.shape[0] != expected_t:
        raise ValueError(
            f"Video length mismatch after resample: got {out.shape[0]} frames, expected {expected_t} "
            f"(duration={duration}, target_fps={target_fps})."
        )
    return out


def read_audiox_video_from_path(path: str, *, seek_time: float, duration: float, target_fps: int) -> torch.Tensor:
    """Load video from disk; matches AudioX ``read_video`` (requires ``decord``)."""
    import os
    import sys

    audiox_src = os.environ.get("AUDIOX_SRC", "").strip()
    if audiox_src and audiox_src not in sys.path:
        sys.path.insert(0, audiox_src)
    from audiox.data.utils import read_video

    return read_video(path, seek_time=seek_time, duration=duration, target_fps=target_fps)


def coerce_video_source(
    source: Any,
    *,
    seek_time: float,
    duration: float,
    target_fps: int,
) -> torch.Tensor:
    """Return ``[T, 3, 224, 224]`` float video for AudioX conditioning."""
    if isinstance(source, str):
        return read_audiox_video_from_path(source, seek_time=seek_time, duration=duration, target_fps=target_fps)
    if isinstance(source, torch.Tensor):
        return tensor_to_audiox_video(source, duration=duration, target_fps=target_fps)
    try:
        import numpy as np

        if isinstance(source, np.ndarray):
            t = torch.from_numpy(source)
            if t.dim() == 4 and t.shape[-1] == 3:
                t = t.permute(0, 3, 1, 2)
            return tensor_to_audiox_video(t, duration=duration, target_fps=target_fps)
    except ImportError:
        pass
    raise TypeError(f"Unsupported video source type: {type(source)!r}")
