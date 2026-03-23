# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Tests for the DiffusersPipelineLoader.
"""

from unittest.mock import MagicMock, patch

import pytest
from vllm.config.load import LoadConfig

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.helios import HeliosPipeline

model_path = "hf-internal-testing/tiny-helios-modular-pipe"

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(scope="function", autouse=True)
def mock_tp_group():
    """Mocks the tensor parallel group; this is needed to initialize the Helios model."""
    with (
        patch("vllm.model_executor.layers.linear.get_tensor_model_parallel_world_size", return_value=1),
        patch("vllm.model_executor.layers.linear.get_tensor_model_parallel_rank", return_value=0),
        patch("vllm.distributed.parallel_state.get_tp_group") as mock_get_tp_group,
    ):
        mock_tp_group = MagicMock()
        mock_tp_group.world_size = 1
        mock_tp_group.rank_in_group = 0
        mock_get_tp_group.return_value = mock_tp_group
        yield


def test_get_all_weights():
    """Ensure that get all weights on a tiny model resolves to nonempty weights."""
    od_config = OmniDiffusionConfig(
        model_class_name="HeliosPipeline",
        model=model_path,
    )
    loader = DiffusersPipelineLoader(
        load_config=LoadConfig(),
        od_config=od_config,
    )
    pipeline = HeliosPipeline(od_config=od_config)

    weight_iter = loader.get_all_weights(pipeline)
    # Ensure that the Helios model has nonempty weights
    next(weight_iter)


def test_load_model():
    """Ensure that load model creates an instance of the expected pipeline class."""
    od_config = OmniDiffusionConfig(
        model_class_name="HeliosPipeline",
        model=model_path,
    )
    loader = DiffusersPipelineLoader(
        load_config=LoadConfig(),
        od_config=od_config,
    )
    model = loader.load_model(load_device="cpu")
    assert isinstance(model, HeliosPipeline)
