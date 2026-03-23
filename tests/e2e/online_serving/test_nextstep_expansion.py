"""
Online serving E2E for NextStep-1.1 text-to-image (RFC #1832).

Mirrors the structure of ``test_flux2_expansion.py`` on main: ``OmniServer`` +
``OpenAIClientHandler.send_diffusion_request`` + ``assert_diffusion_response``.

NextStep does not support Cache-DiT / Ulysses / FP8 like FLUX.2-klein; we use
tensor parallel (TP=2) and VAE memory flags so the server fits multi-L4 hosts.
"""

import os

import pytest

from tests.conftest import (
    OmniServer,
    OmniServerParams,
    OpenAIClientHandler,
)
from tests.utils import hardware_marks

# Same host class as FLUX.2-klein expansion (g6.12xlarge / gpu_4_queue); TP=2 needs 2 devices.
TWO_CARD_L4_MARKS = hardware_marks(res={"cuda": "L4"}, num_cards=2)

POSITIVE_PROMPT = "A small red barn in a snowy field, simple illustration."
NEGATIVE_PROMPT = "blurry, low quality"

_DEFAULT_MODEL = "stepfun-ai/NextStep-1.1"


def _get_diffusion_feature_cases(model: str):
    """Single lightweight server config for an "other model" (RFC #1832)."""
    return [
        pytest.param(
            OmniServerParams(
                model=model,
                server_args=[
                    "--tensor-parallel-size",
                    "2",
                    "--vae-use-slicing",
                    "--vae-use-tiling",
                    "--model-class-name",
                    "NextStep11Pipeline",
                ],
            ),
            marks=TWO_CARD_L4_MARKS,
        ),
    ]


@pytest.mark.advanced_model
@pytest.mark.diffusion
@pytest.mark.parametrize(
    "omni_server",
    _get_diffusion_feature_cases(model=os.environ.get("VLLM_TEST_NEXTSTEP_MODEL", _DEFAULT_MODEL)),
    indirect=True,
)
def test_nextstep_11(omni_server: OmniServer, openai_client: OpenAIClientHandler):
    request_config = {
        "model": omni_server.model,
        "messages": [{"role": "user", "content": POSITIVE_PROMPT}],
        "extra_body": {
            "height": 256,
            "width": 256,
            "num_inference_steps": 2,
            "guidance_scale": 7.5,
            "guidance_scale_2": 1.0,
            "negative_prompt": NEGATIVE_PROMPT,
            "seed": 42,
        },
    }

    openai_client.send_diffusion_request(request_config)
