# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Offline multimodal-to-audio generation with AudioX via vLLM-Omni.

Requires a local weight directory produced by ``download_audiox.py`` (with
``model_index.json`` and ``config.json`` + ``model.ckpt``) and a clone of the
upstream AudioX repo; by default we expect ``AUDIOX_SRC`` (or ``--audiox-src``)
to point at ``~/AudioX``.

Tasks (``--task``):

- ``t2a`` / ``t2m`` — text only (music vs general audio is prompt/style).
- ``v2a`` / ``v2m`` — video only (use an empty ``--prompt`` or omit it).
- ``tv2a`` / ``tv2m`` — text + video.

Optional reference audio: ``--reference-audio-path`` or ``Omni(..., audiox_reference_audio_path=...)``.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.platforms import current_omni_platform

VIDEO_TASKS = frozenset({"v2a", "v2m", "tv2a", "tv2m"})
TEXT_VIDEO_TASKS = frozenset({"tv2a", "tv2m"})
TEXT_TASKS = frozenset({"t2a", "t2m", "tv2a", "tv2m"})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AudioX multimodal-to-audio (offline Omni).")
    p.add_argument(
        "--model",
        type=str,
        required=True,
        help="Local directory with AudioX weights (from download_audiox.py).",
    )
    p.add_argument(
        "--audiox-src",
        type=str,
        default="",
        help="Root of the AudioX git clone (directory containing the `audiox` package). "
        "Default: env AUDIOX_SRC or ~/AudioX.",
    )
    p.add_argument(
        "--task",
        type=str,
        required=True,
        choices=sorted(VIDEO_TASKS | TEXT_TASKS),
        help="AudioX task (t2a, t2m, v2a, v2m, tv2a, tv2m).",
    )
    p.add_argument("--prompt", type=str, default="", help="Text prompt (required for text-conditioned tasks).")
    p.add_argument("--negative-prompt", type=str, default="", help="Negative prompt for CFG (optional).")
    p.add_argument("--video-path", type=str, default="", help="Video file for video-conditioned tasks.")
    p.add_argument(
        "--reference-audio-path",
        type=str,
        default="",
        help="Optional reference / control audio (WAV or other formats supported by AudioX loaders).",
    )
    p.add_argument("--output", type=str, default="audiox_out.wav", help="Output WAV path.")
    p.add_argument(
        "--sample-rate", type=int, default=48000, help="Sample rate for saving WAV (model default is often 48 kHz)."
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-inference-steps", type=int, default=100)
    p.add_argument("--guidance-scale", type=float, default=6.0)
    p.add_argument("--seconds-start", type=float, default=0.0)
    p.add_argument(
        "--seconds-total", type=float, default=None, help="Audio length in seconds (default: from model config)."
    )
    p.add_argument(
        "--enable-diffusion-pipeline-profiler",
        action="store_true",
        help="Print diffusion stage timing breakdown.",
    )
    p.add_argument(
        "--enable-cpu-offload",
        action="store_true",
        help="Offload diffusion weights to CPU between steps (lower VRAM, slower).",
    )
    return p.parse_args()


def save_audio(audio_data: np.ndarray, output_path: str, sample_rate: int) -> None:
    try:
        import soundfile as sf

        sf.write(output_path, audio_data, sample_rate)
    except ImportError:
        import scipy.io.wavfile as wav

        if audio_data.dtype == np.float32 or audio_data.dtype == np.float64:
            audio_data = np.clip(audio_data, -1.0, 1.0)
            audio_data = (audio_data * 32767).astype(np.int16)
        wav.write(output_path, sample_rate, audio_data)


def validate_args(args: argparse.Namespace) -> None:
    task = args.task.lower()
    if task in TEXT_TASKS and not str(args.prompt).strip():
        raise SystemExit(f"--task {task} requires a non-empty --prompt.")
    if task in VIDEO_TASKS and not str(args.video_path).strip():
        raise SystemExit(f"--task {task} requires --video-path.")


def resolve_audiox_src(cli_value: str) -> str:
    if cli_value.strip():
        return os.path.abspath(os.path.expanduser(cli_value.strip()))
    env = os.environ.get("AUDIOX_SRC", "").strip()
    if env:
        return os.path.abspath(os.path.expanduser(env))
    return os.path.expanduser("~/AudioX")


def main() -> None:
    args = parse_args()
    validate_args(args)

    src = resolve_audiox_src(args.audiox_src)
    os.environ["AUDIOX_SRC"] = src
    if not os.path.isdir(src):
        raise SystemExit(
            f"AudioX source directory not found: {src!r}\n"
            "Clone https://github.com/ZeyueT/AudioX and pass --audiox-src or set AUDIOX_SRC."
        )

    generator = torch.Generator(device=current_omni_platform.device_type).manual_seed(args.seed)
    task = args.task.lower()
    prompt_text = args.prompt if task in TEXT_TASKS else ""

    omni = Omni(
        model=os.path.abspath(os.path.expanduser(args.model)),
        model_class_name="AudioXPipeline",
        enable_diffusion_pipeline_profiler=args.enable_diffusion_pipeline_profiler,
        enable_cpu_offload=args.enable_cpu_offload,
    )

    extra: dict = {
        "seconds_start": args.seconds_start,
    }
    if args.seconds_total is not None:
        extra["seconds_total"] = float(args.seconds_total)
    if args.video_path.strip():
        extra["video_path"] = os.path.abspath(os.path.expanduser(args.video_path))

    sampling = OmniDiffusionSamplingParams(
        generator=generator,
        guidance_scale=args.guidance_scale,
        num_inference_steps=args.num_inference_steps,
        seed=args.seed,
        audiox_task=task,
        audiox_audio_path=os.path.abspath(os.path.expanduser(args.reference_audio_path))
        if args.reference_audio_path.strip()
        else None,
        extra_args=extra,
    )

    user_prompt: str | dict
    if args.negative_prompt.strip():
        user_prompt = {"prompt": prompt_text, "negative_prompt": args.negative_prompt}
    else:
        user_prompt = prompt_text

    t0 = time.perf_counter()
    outputs = omni.generate(user_prompt, sampling)
    elapsed = time.perf_counter() - t0
    omni.close()

    if not outputs:
        raise RuntimeError("No output from omni.generate().")

    out = outputs[0]
    ro = out.request_output
    mm = getattr(ro, "multimodal_output", None) if ro is not None else None
    if mm is None:
        mm = out.multimodal_output
    audio = mm.get("audio") if isinstance(mm, dict) else None
    if audio is None:
        raise RuntimeError("No audio in multimodal_output; check pipeline and stage configuration.")

    if isinstance(audio, torch.Tensor):
        audio = audio.detach().cpu().float().numpy()

    if audio.ndim == 3:
        audio = audio[0]
    if audio.ndim == 2:
        audio = audio.T
    elif audio.ndim != 2:
        raise RuntimeError(f"Unexpected audio shape {audio.shape}; expected [C, T] or [B, C, T].")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_audio(audio, str(out_path), args.sample_rate)
    print(f"Saved {out_path} (generation {elapsed:.2f}s)")


if __name__ == "__main__":
    main()
