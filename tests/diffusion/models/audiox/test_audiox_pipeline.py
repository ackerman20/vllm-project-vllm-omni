# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from unittest import mock

import pytest
import torch

from vllm_omni.diffusion.registry import DiffusionModelRegistry


def test_diffusion_registry_loads_audiox_pipeline_class():
    cls = DiffusionModelRegistry._try_load_model_cls("AudioXPipeline")
    assert cls is not None
    assert cls.__name__ == "AudioXPipeline"


def test_audiox_pipeline_requires_model_files(tmp_path):
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    cfg = OmniDiffusionConfig(model=str(tmp_path), model_class_name="AudioXPipeline")
    with pytest.raises(FileNotFoundError):
        from vllm_omni.diffusion.models.audiox.pipeline_audiox import AudioXPipeline

        AudioXPipeline(od_config=cfg)


def test_audiox_pipeline_normalize_task_and_v2_requires_video():
    from vllm_omni.diffusion.models.audiox.pipeline_audiox import AudioXPipeline

    assert AudioXPipeline._normalize_task(" V2A ") == "v2a"
    assert AudioXPipeline._text_for_task("v2a", "hello") == ""
    assert AudioXPipeline._text_for_task("tv2a", "hello") == "hello"
    assert AudioXPipeline._text_for_task("tv2m", "") == ""

    with pytest.raises(ValueError, match="non-empty text prompt"):
        AudioXPipeline._ensure_text_video_prompts("tv2a", ["  ", "ok"])

    raw = AudioXPipeline.__new__(AudioXPipeline)
    with pytest.raises(ValueError, match="requires video"):
        AudioXPipeline._video_feature_tensors(
            raw,
            task_norm="v2a",
            raw_prompts=[{"prompt": ""}],
            extra={},
            seconds_start=0.0,
            user_seconds_total=1.0,
            target_fps=2,
            device=torch.device("cpu"),
        )


def test_audiox_pipeline_v2_accepts_tensor_video():
    from vllm_omni.diffusion.models.audiox.pipeline_audiox import AudioXPipeline

    raw = AudioXPipeline.__new__(AudioXPipeline)
    vt = torch.zeros(4, 3, 224, 224)
    tensors = AudioXPipeline._video_feature_tensors(
        raw,
        task_norm="v2m",
        raw_prompts=[{"prompt": "", "multi_modal_data": {"video": vt}}],
        extra={},
        seconds_start=0.0,
        user_seconds_total=1.0,
        target_fps=4,
        device=torch.device("cpu"),
    )
    assert len(tensors) == 1
    assert tensors[0].shape == (4, 3, 224, 224)


def test_audiox_pipeline_tv2_loads_video_like_v2():
    from vllm_omni.diffusion.models.audiox.pipeline_audiox import AudioXPipeline

    raw = AudioXPipeline.__new__(AudioXPipeline)
    vt = torch.zeros(4, 3, 224, 224)
    tensors = AudioXPipeline._video_feature_tensors(
        raw,
        task_norm="tv2a",
        raw_prompts=[{"prompt": "ocean waves", "multi_modal_data": {"video": vt}}],
        extra={},
        seconds_start=0.0,
        user_seconds_total=1.0,
        target_fps=4,
        device=torch.device("cpu"),
    )
    assert tensors[0].shape == (4, 3, 224, 224)


def test_audiox_pipeline_tv2_requires_video():
    from vllm_omni.diffusion.models.audiox.pipeline_audiox import AudioXPipeline

    raw = AudioXPipeline.__new__(AudioXPipeline)
    with pytest.raises(ValueError, match="requires video"):
        AudioXPipeline._video_feature_tensors(
            raw,
            task_norm="tv2m",
            raw_prompts=[{"prompt": "music"}],
            extra={},
            seconds_start=0.0,
            user_seconds_total=1.0,
            target_fps=2,
            device=torch.device("cpu"),
        )


def test_audiox_pipeline_requires_audiox_src(tmp_path):
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.ckpt").write_bytes(b"")

    cfg = OmniDiffusionConfig(model=str(tmp_path), model_class_name="AudioXPipeline")
    with mock.patch.dict(os.environ, {"AUDIOX_SRC": ""}):
        with pytest.raises(RuntimeError, match="AUDIOX_SRC"):
            from vllm_omni.diffusion.models.audiox.pipeline_audiox import AudioXPipeline

            AudioXPipeline(od_config=cfg)
