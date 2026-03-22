# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Upstream: https://github.com/ZeyueT/AudioX/tree/main/audiox/models

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterable
from typing import Any, ClassVar

import torch
from torch import nn

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.models.audiox.video_io import coerce_video_source
from vllm_omni.diffusion.models.interface import SupportAudioOutput
from vllm_omni.diffusion.request import OmniDiffusionRequest

_AUDIOX_ENV_SRC = "AUDIOX_SRC"

_VIDEO_ONLY_TASKS = frozenset({"v2a", "v2m"})
_TEXT_VIDEO_TASKS = frozenset({"tv2a", "tv2m"})
_VIDEO_CONDITIONED_TASKS = _VIDEO_ONLY_TASKS | _TEXT_VIDEO_TASKS


def _audiox_repository_root() -> str:
    root = os.environ.get(_AUDIOX_ENV_SRC, "").strip()
    if not root:
        raise RuntimeError(
            f"Set {_AUDIOX_ENV_SRC} to the root of a clone of "
            "https://github.com/ZeyueT/AudioX (directory that contains the `audiox` package)."
        )
    return os.path.abspath(root)


def _ensure_audiox_on_path() -> None:
    root = _audiox_repository_root()
    if root not in sys.path:
        sys.path.insert(0, root)


def _resolve_model_paths(model_root: str) -> tuple[str, str, str | None]:
    model_root = os.path.abspath(model_root)
    index_path = os.path.join(model_root, "model_index.json")
    if os.path.isfile(index_path):
        with open(index_path, encoding="utf-8") as f:
            idx: dict[str, Any] = json.load(f)
        cfg_name = idx.get("config", "config.json")
        ckpt_name = idx.get("checkpoint", "model.ckpt")
        pre_name = idx.get("pretransform_checkpoint")
        cfg = cfg_name if os.path.isabs(cfg_name) else os.path.join(model_root, cfg_name)
        ckpt = ckpt_name if os.path.isabs(ckpt_name) else os.path.join(model_root, ckpt_name)
        pre = os.path.join(model_root, pre_name) if pre_name else None
        return cfg, ckpt, pre if pre and os.path.isfile(pre) else None

    cfg = os.path.join(model_root, "config.json")
    ckpt = os.path.join(model_root, "model.ckpt")
    return cfg, ckpt, None


class AudioXPipeline(nn.Module, SupportAudioOutput):
    """AudioX conditional diffusion.

    Tasks (``audiox_task`` or ``extra_args["audiox_task"]``):

    - ``t2a`` / ``t2m``: text-to-audio / text-to-music — zero video and zero reference audio.
    - ``v2a`` / ``v2m``: video-to-audio / video-to-music — real video, **empty** text (same as upstream
      when only video is provided).
    - ``tv2a`` / ``tv2m``: text + video — same video inputs as above, **non-empty** text per batch item;
      MAF sees both modalities via the shared ``video_prompt`` / ``text_prompt`` conditioning dict.

    Video is supplied via ``extra_args["video_path"]``, ``extra_args["video_paths"]``, or
    ``multi_modal_data["video"]`` (path string or ``[T, 3, H, W]`` tensor).

    Requires ``AUDIOX_SRC`` (clone of https://github.com/ZeyueT/AudioX) and ``od_config.model``
    pointing at a directory containing ``config.json`` and ``model.ckpt``, or a ``model_index.json``
    with ``config``, ``checkpoint``, and optional ``pretransform_checkpoint`` paths.
    """

    support_audio_output: ClassVar[bool] = True

    def __init__(
        self,
        *,
        od_config: OmniDiffusionConfig,
        prefix: str = "",
    ):
        super().__init__()
        del prefix
        self.od_config = od_config
        self.device = get_local_device()
        if od_config.model is None:
            raise ValueError("AudioXPipeline requires od_config.model (directory with config.json and model.ckpt).")

        self._model_root = os.path.abspath(od_config.model)
        config_path, ckpt_path, pretransform_path = _resolve_model_paths(self._model_root)
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"AudioX config not found: {config_path}")
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"AudioX checkpoint not found: {ckpt_path}")

        with open(config_path, encoding="utf-8") as f:
            self._model_config: dict[str, Any] = json.load(f)

        _ensure_audiox_on_path()
        try:
            from audiox.inference.generation import generate_diffusion_cond
            from audiox.models.factory import create_model_from_config
            from audiox.models.utils import load_ckpt_state_dict
            from audiox.training.utils import copy_state_dict
        except ImportError as e:
            raise RuntimeError(
                f"Failed to import AudioX Python package (is {_AUDIOX_ENV_SRC} correct and is AudioX installed?)."
            ) from e

        self._generate_diffusion_cond = generate_diffusion_cond
        model = create_model_from_config(self._model_config)
        copy_state_dict(model, load_ckpt_state_dict(ckpt_path))
        if pretransform_path is not None and getattr(model, "pretransform", None) is not None:
            model.pretransform.load_state_dict(load_ckpt_state_dict(pretransform_path), strict=False)

        model.to(self.device).eval().requires_grad_(False)
        self._model = model
        self._sample_rate = int(self._model_config.get("sample_rate", 48000))
        self._sample_size = int(self._model_config.get("sample_size", self._sample_rate * 10))
        self._target_fps = int(self._model_config.get("video_fps", 5))
        self._model_type = self._model_config.get("model_type", "diffusion_cond")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        del weights
        return set()

    @staticmethod
    def _normalize_task(task: str | None) -> str | None:
        if task is None:
            return None
        t = str(task).strip().lower()
        return t or None

    @staticmethod
    def _text_for_task(task_norm: str | None, prompt: str) -> str:
        if task_norm in _VIDEO_ONLY_TASKS:
            return ""
        return prompt

    @staticmethod
    def _ensure_text_video_prompts(task_norm: str | None, prompts: list[str]) -> None:
        if task_norm not in _TEXT_VIDEO_TASKS:
            return
        for i, p in enumerate(prompts):
            if not str(p).strip():
                raise ValueError(
                    f"audiox_task={task_norm!r} requires a non-empty text prompt for item {i}; "
                    "use v2a/v2m for video-only generation."
                )

    def _resolve_video_source(self, raw_prompt: Any, extra: dict[str, Any], batch_index: int) -> Any:
        if isinstance(raw_prompt, dict):
            mm = raw_prompt.get("multi_modal_data") or {}
            v = mm.get("video")
            if v is not None:
                return v
        paths = extra.get("video_paths")
        if isinstance(paths, (list, tuple)) and batch_index < len(paths):
            return paths[batch_index]
        return extra.get("video_path")

    def _video_feature_tensors(
        self,
        *,
        task_norm: str | None,
        raw_prompts: list[Any],
        extra: dict[str, Any],
        seconds_start: float,
        user_seconds_total: float,
        target_fps: int,
        device: torch.device,
    ) -> list[torch.Tensor]:
        if task_norm not in _VIDEO_CONDITIONED_TASKS:
            n_frames = int(target_fps * user_seconds_total)
            empty = torch.zeros(n_frames, 3, 224, 224, device=device, dtype=torch.float32)
            return [empty for _ in raw_prompts]

        tensors: list[torch.Tensor] = []
        for i, _raw in enumerate(raw_prompts):
            src = self._resolve_video_source(_raw, extra, i)
            if src is None:
                raise ValueError(
                    f"audiox_task={task_norm!r} requires video input: set extra_args['video_path'], "
                    "extra_args['video_paths'], or multi_modal_data['video'] on the prompt dict."
                )
            vt = coerce_video_source(
                src,
                seek_time=seconds_start,
                duration=user_seconds_total,
                target_fps=target_fps,
            )
            tensors.append(vt.to(device=device, dtype=torch.float32))
        return tensors

    def forward(
        self,
        req: OmniDiffusionRequest,
        **kwargs: Any,
    ) -> DiffusionOutput:
        del kwargs
        prompts = [p if isinstance(p, str) else (p.get("prompt") or "") for p in req.prompts]
        if not prompts:
            raise ValueError("AudioXPipeline requires at least one prompt.")

        sp = req.sampling_params
        task = sp.audiox_task or (sp.extra_args.get("audiox_task") if sp.extra_args else None)
        task_norm = self._normalize_task(task)
        self._ensure_text_video_prompts(task_norm, prompts)

        neg: list[str] | None = None
        if req.prompts and not all(isinstance(p, str) or p.get("negative_prompt") is None for p in req.prompts):
            neg = ["" if isinstance(p, str) else (p.get("negative_prompt") or "") for p in req.prompts]

        steps = sp.num_inference_steps if sp.num_inference_steps is not None else 100
        ex = sp.extra_args or {}
        if sp.guidance_scale_provided:
            guidance_scale = sp.guidance_scale
        else:
            guidance_scale = float(ex.get("cfg_scale", 6.0))
        batch_size = len(prompts)

        seconds_start = float(sp.extra_args.get("seconds_start", 0.0)) if sp.extra_args else 0.0
        user_seconds_total = sp.extra_args.get("seconds_total") if sp.extra_args else None
        if user_seconds_total is None:
            user_seconds_total = self._sample_size / self._sample_rate
        user_seconds_total = float(user_seconds_total)

        seconds_model = self._sample_size / self._sample_rate
        sampler_type = ex.get("sampler_type", "dpmpp-3m-sde")
        sigma_min = float(ex.get("sigma_min", 0.03))
        sigma_max = float(ex.get("sigma_max", 1000.0))
        cfg_rescale = float(ex.get("cfg_rescale", 0.0))
        seed = int(sp.seed) if sp.seed is not None else -1

        device = self.device
        target_fps = self._target_fps
        sample_rate = self._sample_rate

        sync_features = torch.zeros(1, 240, 768, device=device, dtype=torch.float32)
        audio_prompt = torch.zeros(2, int(sample_rate * user_seconds_total), device=device, dtype=torch.float32)

        video_tensors_list = self._video_feature_tensors(
            task_norm=task_norm,
            raw_prompts=list(req.prompts),
            extra=ex,
            seconds_start=seconds_start,
            user_seconds_total=user_seconds_total,
            target_fps=target_fps,
            device=device,
        )

        conditioning: list[dict[str, Any]] = []
        for i, prompt in enumerate(prompts):
            text = self._text_for_task(task_norm, prompt)
            vt = video_tensors_list[i]
            conditioning.append(
                {
                    "video_prompt": {
                        "video_tensors": vt.unsqueeze(0),
                        "video_sync_frames": sync_features,
                    },
                    "text_prompt": text,
                    "audio_prompt": audio_prompt.unsqueeze(0),
                    "seconds_start": seconds_start,
                    "seconds_total": seconds_model,
                }
            )

        negative_conditioning: list[dict[str, Any]] | None = None
        if neg is not None and guidance_scale > 1.0:
            negative_conditioning = []
            for i, nprompt in enumerate(neg):
                vt = video_tensors_list[i]
                negative_conditioning.append(
                    {
                        "video_prompt": {
                            "video_tensors": vt.unsqueeze(0),
                            "video_sync_frames": sync_features,
                        },
                        "text_prompt": nprompt,
                        "audio_prompt": audio_prompt.unsqueeze(0),
                        "seconds_start": seconds_start,
                        "seconds_total": seconds_model,
                    }
                )

        if self._model_type != "diffusion_cond":
            raise NotImplementedError(f"AudioXPipeline only supports diffusion_cond for now, got {self._model_type}")

        audio = self._generate_diffusion_cond(
            self._model,
            steps=steps,
            cfg_scale=guidance_scale,
            conditioning=conditioning,
            negative_conditioning=negative_conditioning,
            batch_size=batch_size,
            sample_size=self._sample_size,
            sample_rate=sample_rate,
            seed=seed,
            device=device,
            sampler_type=sampler_type,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            init_audio=None,
            mask_args=None,
            scale_phi=cfg_rescale,
        )

        return DiffusionOutput(output=audio, custom_output={"audiox_task": task_norm or task})
