# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Upstream: https://github.com/ZeyueT/AudioX/tree/main/audiox/models

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from typing import Any, ClassVar

import torch
from torch import nn
from vllm.model_executor.models.utils import AutoWeightsLoader

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.profiler.diffusion_pipeline_profiler import DiffusionPipelineProfilerMixin
from vllm_omni.diffusion.models.audiox.patch import (
    patch_audio_autoencoder_empty_features,
    patch_k_diffusion_sample_dpmpp_3m_sde,
)
from vllm_omni.diffusion.models.audiox.models.transformer import AUDIOX_LAYERNORM_WEIGHTS_MAPPER
from vllm_omni.diffusion.models.audiox.utils import coerce_audio_reference, coerce_video_source
from vllm_omni.diffusion.models.interface import SupportAudioOutput
from vllm_omni.diffusion.request import OmniDiffusionRequest

_VIDEO_ONLY_TASKS = frozenset({"v2a", "v2m"})
_TEXT_VIDEO_TASKS = frozenset({"tv2a", "tv2m"})
_VIDEO_CONDITIONED_TASKS = _VIDEO_ONLY_TASKS | _TEXT_VIDEO_TASKS


def get_audiox_post_process_func(_od_config: OmniDiffusionConfig):
    """Post-process AudioX waveforms for the diffusion engine (CPU float numpy, like Stable Audio)."""

    def post_process_func(audio: torch.Tensor, output_type: str = "np"):
        if output_type in ("latent", "pt"):
            return audio
        return audio.detach().cpu().float().numpy()

    return post_process_func


def _resolve_audiox_rel_ckpt_paths(obj: Any, model_root: str) -> None:
    """Turn relative ``pretransform_ckpt_path`` entries in bundle config into absolute paths.

    Upstream configs often use ``./model/VAE.ckpt`` (cwd-dependent); diffusion workers may
    not run with the bundle as cwd.
    """
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "pretransform_ckpt_path" and isinstance(v, str) and v.strip() and not os.path.isabs(v):
                rel = v.strip()
                cand = os.path.normpath(os.path.join(model_root, rel))
                if os.path.isfile(cand):
                    obj[k] = cand
                else:
                    base = os.path.basename(rel)
                    alt = os.path.join(model_root, base)
                    if os.path.isfile(alt):
                        obj[k] = alt
            else:
                _resolve_audiox_rel_ckpt_paths(v, model_root)
    elif isinstance(obj, list):
        for item in obj:
            _resolve_audiox_rel_ckpt_paths(item, model_root)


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


def _audio_conditioning_input_samples(model_config: dict[str, Any]) -> int | None:
    """Waveform length (per channel) so ``AudioAutoencoderConditionerv2`` encode matches ``latent_seq_len``.

    Upstream ties ``proj_features_128`` to ``latent_seq_len``; input length must match
    ``latent_seq_len * pretransform.downsampling_ratio`` (see ``audiox/models/conditioners.py``).
    """
    try:
        m = model_config.get("model")
        if not isinstance(m, dict):
            return None
        cond = m.get("conditioning")
        if not isinstance(cond, dict):
            return None
        for item in cond.get("configs", []):
            if not isinstance(item, dict) or item.get("id") != "audio_prompt":
                continue
            c = item.get("config")
            if not isinstance(c, dict):
                continue
            ls = c.get("latent_seq_len")
            pt = c.get("pretransform_config")
            ds = None
            if isinstance(pt, dict):
                ptc = pt.get("config")
                if isinstance(ptc, dict):
                    ds = ptc.get("downsampling_ratio")
            if ls is not None and ds is not None:
                return int(ls) * int(ds)
    except (TypeError, ValueError):
        return None
    return None


def _conditioning_item(
    *,
    text: str,
    video_tensor: torch.Tensor,
    audio_tensor: torch.Tensor,
    sync_features: torch.Tensor,
    seconds_start: float,
    seconds_model: float,
) -> dict[str, Any]:
    return {
        "video_prompt": {
            "video_tensors": video_tensor.unsqueeze(0),
            "video_sync_frames": sync_features,
        },
        "text_prompt": text,
        "audio_prompt": audio_tensor.unsqueeze(0),
        "seconds_start": seconds_start,
        "seconds_total": seconds_model,
    }


def _mm_path_lookup(
    raw_prompt: Any,
    extra: dict[str, Any],
    batch_index: int,
    *,
    mm_key: str,
    paths_key: str,
    single_key: str,
) -> Any:
    if isinstance(raw_prompt, dict):
        mm = raw_prompt.get("multi_modal_data") or {}
        v = mm.get(mm_key)
        if v is not None:
            return v
    paths = extra.get(paths_key)
    if isinstance(paths, (list, tuple)) and batch_index < len(paths):
        return paths[batch_index]
    return extra.get(single_key)


class AudioXPipeline(nn.Module, SupportAudioOutput, DiffusionPipelineProfilerMixin):
    """AudioX conditional diffusion (registry pipeline; weights via ``weights_sources`` + ``load_weights``).

    Tasks (``audiox_task`` on sampling params):

    - ``t2a`` / ``t2m``: text — zero video and zero reference audio.
    - ``v2a`` / ``v2m``: video — empty text.
    - ``tv2a`` / ``tv2m``: text + video — non-empty text per item.

    Video: ``extra_args["video_path"]`` / ``["video_paths"]`` or ``multi_modal_data["video"]``.

    Reference audio: ``extra_args["audio_path"]`` / ``["audio_paths"]``, ``audiox_audio_path`` on sampling
    params, or ``OmniDiffusionConfig.audiox_reference_audio_path`` (CLI ``--audiox-reference-audio-path``).

    Requires ``od_config.model`` (``config.json`` + ``model.ckpt`` or ``model_index.json``) and
    third-party Python deps used by the inlined AudioX modules under this package
    (``inference/``, ``models/``, ``data/``).
    """

    support_audio_output: ClassVar[bool] = True
    _PROFILER_TARGETS: ClassVar[list[str]] = ["diffuse"]
    # ``CLIPWithSyncWithEmptyFeatureConditioner`` hard-codes ``duration = 10`` (seconds) and a positional
    # embedding of length ``duration * video_fps`` (see ``audiox/models/conditioners.py``). Video tensors
    # must match that length or forward fails (e.g. ``video_hidden += Temp_pos_embedding``).
    # If future checkpoints use a different duration, read from model config.
    _CLIP_SYNC_DURATION_SEC: ClassVar[float] = 10.0
    # Sync placeholder shape is fixed in AudioX: ``proj_sync = Linear(240, out_features)`` and
    # ``video_sync_frames.view(-1, 240)`` (see ``conditioners.py``). The middle dim must be 240, not
    # ``duration * video_fps``; otherwise the view yields the wrong last dim (e.g. 160 vs 768) when added
    # to ``video_hidden``. Matches upstream Gradio ``torch.zeros(1, 240, 768)``.
    _VIDEO_SYNC_FRAME_COUNT: ClassVar[int] = 240

    def __init__(
        self,
        *,
        od_config: OmniDiffusionConfig,
        prefix: str = "",
    ):
        super().__init__()
        del prefix
        self.od_config = od_config
        self.parallel_config = od_config.parallel_config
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
        _resolve_audiox_rel_ckpt_paths(self._model_config, self._model_root)

        try:
            from vllm_omni.diffusion.models.audiox.inference.generation import generate_diffusion_cond
            from vllm_omni.diffusion.models.audiox.models.factory import create_model_from_config
        except ImportError as e:
            raise RuntimeError(
                "Failed to import inlined AudioX modules under vllm_omni.diffusion.models.audiox "
                "(missing files or unsatisfied optional dependencies?)."
            ) from e

        patch_k_diffusion_sample_dpmpp_3m_sde()
        self._generate_diffusion_cond = generate_diffusion_cond
        self._model = create_model_from_config(self._model_config)

        rev = getattr(od_config, "revision", None)
        ckpt_name = os.path.basename(ckpt_path)
        sources: list[DiffusersPipelineLoader.ComponentSource] = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=od_config.model,
                subfolder=None,
                revision=rev,
                prefix="_model.",
                fall_back_to_pt=True,
                allow_patterns_overrides=[ckpt_name],
            ),
        ]
        if pretransform_path is not None and getattr(self._model, "pretransform", None) is not None:
            sources.append(
                DiffusersPipelineLoader.ComponentSource(
                    model_or_path=od_config.model,
                    subfolder=None,
                    revision=rev,
                    prefix="_model.pretransform.",
                    fall_back_to_pt=True,
                    allow_patterns_overrides=[os.path.basename(pretransform_path)],
                ),
            )
        self.weights_sources = sources
        sample_rate = int(self._model_config.get("sample_rate", 48000))
        sample_size = int(self._model_config.get("sample_size", sample_rate * 10))
        ac_samples = _audio_conditioning_input_samples(self._model_config)
        audio_conditioning_samples = ac_samples if ac_samples is not None else sample_size
        self._sample_rate = sample_rate
        self._sample_size = sample_size
        self._target_fps = int(self._model_config.get("video_fps", 5))
        self._model_type = self._model_config.get("model_type", "diffusion_cond")
        self._audio_conditioning_samples = audio_conditioning_samples

        self.setup_diffusion_pipeline_profiler(
            profiler_targets=list(self._PROFILER_TARGETS),
            enable_diffusion_pipeline_profiler=od_config.enable_diffusion_pipeline_profiler,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load AudioX checkpoint shards from ``weights`` (from ``DiffusersPipelineLoader.get_all_weights``)."""
        loader = AutoWeightsLoader(self)
        loader.load_weights(weights, mapper=AUDIOX_LAYERNORM_WEIGHTS_MAPPER)

        # Upstream AudioX inference is effectively float32 (e.g. T5 ``proj_out(embeddings.float())``).
        self._model.to(torch.float32)
        patch_device = next(self._model.parameters()).device
        patch_audio_autoencoder_empty_features(
            self._model,
            audio_conditioning_samples=self._audio_conditioning_samples,
            device=patch_device,
        )
        self._model.eval().requires_grad_(False)

        # ``AutoWeightsLoader`` only reports tensors present in the iterator; ``DiffusersPipelineLoader``
        # strict check expects every parameter/buffer under ``weights_sources`` prefixes. Treat init
        # defaults as satisfying coverage (same as the pre-shard ``copy_state_dict`` path).
        names = {n for n, _ in self.named_parameters()}
        names.update(n for n, _ in self.named_buffers())
        return names

    def _conditioning_dtype(self) -> torch.dtype:
        """Dtype of the inner model's floating-point parameters (forced to float32 after ``load_weights``)."""
        model = getattr(self, "_model", None)
        if model is None:
            return torch.float32
        try:
            p = next(model.parameters())
        except StopIteration:
            return torch.float32
        return p.dtype if p.dtype.is_floating_point else torch.float32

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

    def _resolve_audio_source(self, raw_prompt: Any, extra: dict[str, Any], sp: Any, batch_index: int) -> Any:
        src = _mm_path_lookup(
            raw_prompt, extra, batch_index, mm_key="audio", paths_key="audio_paths", single_key="audio_path"
        )
        if src is not None:
            return src
        ap = getattr(sp, "audiox_audio_path", None)
        if ap:
            return ap
        return self.od_config.audiox_reference_audio_path

    def _audio_prompt_tensors(
        self,
        *,
        raw_prompts: list[Any],
        extra: dict[str, Any],
        sp: Any,
        seconds_start: float,
        sample_rate: int,
        device: torch.device,
        cond_dtype: torch.dtype = torch.float32,
        conditioning_audio_samples: int | None = None,
    ) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        if conditioning_audio_samples is not None:
            target_len = int(conditioning_audio_samples)
        else:
            target_len = self._audio_conditioning_samples
        cond_seconds = float(target_len) / float(sample_rate)
        for i, _raw in enumerate(raw_prompts):
            src = self._resolve_audio_source(_raw, extra, sp, i)
            if src is None:
                out.append(torch.zeros(2, target_len, device=device, dtype=cond_dtype))
                continue
            try:
                out.append(
                    coerce_audio_reference(
                        src,
                        model_sample_rate=sample_rate,
                        seconds_start=seconds_start,
                        seconds_total=cond_seconds,
                        device=device,
                    ).to(dtype=cond_dtype)
                )
            except (OSError, TypeError, ValueError) as e:
                raise ValueError(f"Failed to load AudioX reference audio for batch item {i}: {e}") from e
        return out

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
        cond_dtype: torch.dtype = torch.float32,
    ) -> list[torch.Tensor]:
        clip_frames = int(round(self._CLIP_SYNC_DURATION_SEC * target_fps))
        if task_norm not in _VIDEO_CONDITIONED_TASKS:
            empty = torch.zeros(clip_frames, 3, 224, 224, device=device, dtype=cond_dtype)
            return [empty for _ in raw_prompts]

        tensors: list[torch.Tensor] = []
        for i, _raw in enumerate(raw_prompts):
            src = _mm_path_lookup(_raw, extra, i, mm_key="video", paths_key="video_paths", single_key="video_path")
            if src is None:
                raise ValueError(
                    f"audiox_task={task_norm!r} requires video input: set extra_args['video_path'], "
                    "extra_args['video_paths'], or multi_modal_data['video'] on the prompt dict."
                )
            vt = coerce_video_source(
                src,
                seek_time=seconds_start,
                duration=float(self._CLIP_SYNC_DURATION_SEC),
                target_fps=target_fps,
            )
            tensors.append(vt.to(device=device, dtype=cond_dtype))
        return tensors

    def diffuse(
        self,
        *,
        steps: int,
        guidance_scale: float,
        conditioning: list[dict[str, Any]],
        negative_conditioning: list[dict[str, Any]] | None,
        batch_size: int,
        sampler_type: str,
        sigma_min: float,
        sigma_max: float,
        seed: int,
        cfg_rescale: float,
    ) -> torch.Tensor:
        """Run k-diffusion sampling (profiled when ``enable_diffusion_pipeline_profiler`` is set)."""
        return self._generate_diffusion_cond(
            self._model,
            steps=steps,
            cfg_scale=guidance_scale,
            conditioning=conditioning,
            negative_conditioning=negative_conditioning,
            batch_size=batch_size,
            sample_size=self._sample_size,
            sample_rate=self._sample_rate,
            seed=seed,
            device=self.device,
            sampler_type=sampler_type,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            init_audio=None,
            mask_args=None,
            scale_phi=cfg_rescale,
        )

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
        task_norm = self._normalize_task(sp.audiox_task)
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

        seconds_start = float(ex.get("seconds_start", 0.0))
        user_seconds_total = ex.get("seconds_total")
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
        cond_dtype = self._conditioning_dtype()

        sync_features = torch.zeros(1, self._VIDEO_SYNC_FRAME_COUNT, 768, device=device, dtype=cond_dtype)

        audio_prompt_list = self._audio_prompt_tensors(
            raw_prompts=list(req.prompts),
            extra=ex,
            sp=sp,
            seconds_start=seconds_start,
            sample_rate=sample_rate,
            device=device,
            cond_dtype=cond_dtype,
        )

        video_tensors_list = self._video_feature_tensors(
            task_norm=task_norm,
            raw_prompts=list(req.prompts),
            extra=ex,
            seconds_start=seconds_start,
            user_seconds_total=user_seconds_total,
            target_fps=target_fps,
            device=device,
            cond_dtype=cond_dtype,
        )

        conditioning: list[dict[str, Any]] = []
        for i, prompt in enumerate(prompts):
            conditioning.append(
                _conditioning_item(
                    text=self._text_for_task(task_norm, prompt),
                    video_tensor=video_tensors_list[i],
                    audio_tensor=audio_prompt_list[i],
                    sync_features=sync_features,
                    seconds_start=seconds_start,
                    seconds_model=seconds_model,
                )
            )

        negative_conditioning: list[dict[str, Any]] | None = None
        if neg is not None and guidance_scale > 1.0:
            negative_conditioning = [
                _conditioning_item(
                    text=nprompt,
                    video_tensor=video_tensors_list[i],
                    audio_tensor=audio_prompt_list[i],
                    sync_features=sync_features,
                    seconds_start=seconds_start,
                    seconds_model=seconds_model,
                )
                for i, nprompt in enumerate(neg)
            ]

        if self._model_type != "diffusion_cond":
            raise NotImplementedError(f"AudioXPipeline only supports diffusion_cond for now, got {self._model_type}")

        audio = self.diffuse(
            steps=steps,
            guidance_scale=guidance_scale,
            conditioning=conditioning,
            negative_conditioning=negative_conditioning,
            batch_size=batch_size,
            sampler_type=sampler_type,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            seed=seed,
            cfg_rescale=cfg_rescale,
        )

        return DiffusionOutput(
            output=audio,
            custom_output={"audiox_task": task_norm},
            stage_durations=self.stage_durations if getattr(self, "enable_diffusion_pipeline_profiler", False) else None,
        )
