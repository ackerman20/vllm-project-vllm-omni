# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from unittest import mock

import pytest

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


def test_audiox_pipeline_requires_audiox_src(tmp_path):
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.ckpt").write_bytes(b"")

    cfg = OmniDiffusionConfig(model=str(tmp_path), model_class_name="AudioXPipeline")
    with mock.patch.dict(os.environ, {"AUDIOX_SRC": ""}):
        with pytest.raises(RuntimeError, match="AUDIOX_SRC"):
            from vllm_omni.diffusion.models.audiox.pipeline_audiox import AudioXPipeline

            AudioXPipeline(od_config=cfg)
