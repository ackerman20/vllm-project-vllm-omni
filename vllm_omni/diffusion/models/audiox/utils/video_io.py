# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Upstream: https://github.com/ZeyueT/AudioX/blob/main/audiox/data/utils.py (read_video, adjust_video_duration)

from __future__ import annotations

import json
import math
import os
import subprocess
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


def _video_frame_ids(
    fps: float,
    *,
    seek_time: float,
    duration: float,
    target_fps: int,
    total_frames: int | None,
) -> list[int]:
    """Match decord sampling: indices into a CFR stream (same logic as previous VideoReader path)."""
    seek_frame = int(seek_time * fps)
    if duration > 0:
        total_frames_to_read = int(target_fps * duration)
        frame_interval = int(math.ceil(fps / target_fps))
        end_frame = seek_frame + total_frames_to_read * frame_interval
        if total_frames is not None:
            end_frame = min(end_frame, total_frames)
        return list(range(seek_frame, end_frame, frame_interval))
    frame_interval = int(math.ceil(fps / target_fps))
    if total_frames is None:
        raise ValueError(
            "duration<=0 full-scan requires a known frame count; install decord or use a positive duration."
        )
    return list(range(0, total_frames, frame_interval))


def _ffprobe_video_stream(path: str) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=r_frame_rate,nb_frames,duration",
        "-of",
        "json",
        path,
    ]
    raw = subprocess.check_output(cmd, text=True)
    streams = json.loads(raw).get("streams") or []
    if not streams:
        raise RuntimeError(f"ffprobe: no video stream in {path!r}")
    return streams[0]


def _fps_from_ffprobe_stream(st: dict[str, Any]) -> float:
    rate = st.get("r_frame_rate") or "30/1"
    num_s, _, den_s = rate.partition("/")
    den = float(den_s) if den_s else 1.0
    return float(num_s) / den


def _read_audiox_video_torchvision_ffmpeg(
    path: str, *, seek_time: float, duration: float, target_fps: int
) -> torch.Tensor:
    """Decode with torchvision + ffprobe when decord is not installed (requires ffprobe on PATH)."""
    from torchvision.io import read_video

    st = _ffprobe_video_stream(path)
    fps = _fps_from_ffprobe_stream(st)
    nb = st.get("nb_frames")
    total_frames = int(nb) if nb and str(nb).isdigit() else None

    frame_ids = _video_frame_ids(
        fps, seek_time=seek_time, duration=duration, target_fps=target_fps, total_frames=total_frames
    )
    if not frame_ids:
        raise ValueError(f"No frames selected from {path!r} (seek_time={seek_time}, duration={duration}).")

    last_idx = frame_ids[-1]
    t_end = (last_idx + 2) / float(fps) + 0.05
    video, _, _info = read_video(path, start_pts=0.0, end_pts=t_end, pts_unit="sec", output_format="TCHW")
    if video.shape[0] <= frame_ids[-1]:
        frame_ids = [i for i in frame_ids if i < video.shape[0]]
        if not frame_ids:
            raise RuntimeError(
                f"torchvision read_video returned {video.shape[0]} frames but needed index up to {last_idx}; "
                "try installing decord for more reliable seeking."
            )

    frames = video[frame_ids].float()
    if frames.max() > 1.5:
        frames = frames / 255.0
    frames = normalize_video_spatial(frames, size=224)
    if duration > 0:
        out = adjust_video_duration(frames, duration, target_fps)
        expected_t = int(duration * target_fps)
        if out.shape[0] != expected_t:
            raise ValueError(
                f"Video length mismatch after resample: got {out.shape[0]} frames, expected {expected_t} "
                f"(duration={duration}, target_fps={target_fps})."
            )
        return out
    return frames


def read_audiox_video_from_path(path: str, *, seek_time: float, duration: float, target_fps: int) -> torch.Tensor:
    """Load video from disk; aligned with AudioX ``read_video`` but uses integer frame counts.

    Upstream AudioX ``adjust_video_duration`` uses ``duration * target_fps`` as a float, so
    ``repeat_times`` can be ``1.0`` and ``tensor.repeat(1.0, 1, 1, 1)`` raises a PyTorch
    ``TypeError``. We sample with decord (preferred) or torchvision+ffprobe and run local
    :func:`adjust_video_duration` instead.
    """
    import torchvision.transforms as transforms
    from PIL import Image

    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg", ".png"):
        resize_transform = transforms.Resize((224, 224))
        image = Image.open(path).convert("RGB")
        frame = resize_transform(transforms.ToTensor()(image).unsqueeze(0))
        target_frames = int(duration * target_fps)
        frame = frame.repeat(int(math.ceil(target_frames / frame.shape[0])), 1, 1, 1)[:target_frames]
        if frame.shape[0] != target_frames:
            raise ValueError(f"Image tiling length mismatch: got {frame.shape[0]}, expected {target_frames}")
        return frame

    try:
        from decord import VideoReader
        from decord import cpu as decord_cpu

        vr = VideoReader(path, ctx=decord_cpu(0))
        fps = float(vr.get_avg_fps())
        total_frames = len(vr)
        seek_frame = int(seek_time * fps)
        if duration > 0:
            total_frames_to_read = int(target_fps * duration)
            frame_interval = int(math.ceil(fps / target_fps))
            end_frame = min(seek_frame + total_frames_to_read * frame_interval, total_frames)
            frame_ids = list(range(seek_frame, end_frame, frame_interval))
        else:
            frame_interval = int(math.ceil(fps / target_fps))
            frame_ids = list(range(0, total_frames, frame_interval))

        frames = torch.from_numpy(vr.get_batch(frame_ids).asnumpy()).permute(0, 3, 1, 2)
    except ImportError:
        return _read_audiox_video_torchvision_ffmpeg(
            path, seek_time=seek_time, duration=duration, target_fps=target_fps
        )

    if frames.dtype != torch.float32:
        frames = frames.float()
    if frames.max() > 1.5:
        frames = frames / 255.0
    frames = normalize_video_spatial(frames, size=224)
    if duration > 0:
        out = adjust_video_duration(frames, duration, target_fps)
        expected_t = int(duration * target_fps)
        if out.shape[0] != expected_t:
            raise ValueError(
                f"Video length mismatch after resample: got {out.shape[0]} frames, expected {expected_t} "
                f"(duration={duration}, target_fps={target_fps})."
            )
        return out
    return frames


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
