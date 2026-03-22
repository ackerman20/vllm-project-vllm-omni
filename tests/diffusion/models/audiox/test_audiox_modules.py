# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm_omni.diffusion.models.audiox import MAF_Block, MMDiT


def test_maf_block_shapes():
    dim = 64
    b = MAF_Block(
        dim=dim,
        num_experts_per_modality=2,
        num_heads=4,
        num_fusion_layers=1,
    )
    video = torch.randn(2, 5, dim)
    text = torch.randn(2, 3, dim)
    audio = torch.randn(2, 4, dim)
    out = b(video, text, audio)
    assert out["video"].shape == video.shape
    assert out["text"].shape == text.shape
    assert out["audio"].shape == audio.shape


def test_mmdit_forward_no_time_cond():
    dim_text, dim_image = 32, 48
    m = MMDiT(
        depth=2,
        dim_image=dim_image,
        dim_text=dim_text,
        num_residual_streams=1,
        dim_head=8,
        heads=4,
    )
    text = torch.randn(2, 3, dim_text)
    image = torch.randn(2, 10, dim_image)
    text_out, image_out = m(
        text_tokens=text,
        image_tokens=image,
        text_mask=None,
        time_cond=None,
        should_skip_last_feedforward=True,
    )
    assert text_out.shape == text.shape
    assert image_out.shape == image.shape


def test_mmdit_forward_with_time_cond():
    dim_text, dim_image, dim_cond = 32, 48, 16
    m = MMDiT(
        depth=1,
        dim_image=dim_image,
        dim_text=dim_text,
        dim_cond=dim_cond,
        num_residual_streams=1,
        dim_head=8,
        heads=4,
    )
    text = torch.randn(2, 3, dim_text)
    image = torch.randn(2, 10, dim_image)
    tcond = torch.randn(2, dim_cond)
    text_out, image_out = m(
        text_tokens=text,
        image_tokens=image,
        time_cond=tcond,
        should_skip_last_feedforward=False,
    )
    assert text_out.shape == text.shape
    assert image_out.shape == image.shape
