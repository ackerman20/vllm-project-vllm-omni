# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Upstream: https://github.com/ZeyueT/AudioX/tree/main/audiox/models (mmdit.py)

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import pack, rearrange, repeat, unpack
from einops.layers.torch import Rearrange
from torch import Tensor
from torch.nn import Module, ModuleList

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.layer import Attention as DiffusionAttention


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.g = nn.Parameter(torch.ones(dim))
        self.scale = dim**0.5

    def forward(self, x: Tensor) -> Tensor:
        return F.normalize(x, dim=-1) * self.g * self.scale


class FeedForward(nn.Module):
    def __init__(self, dim: int, **_kwargs: object):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class Attend(nn.Module):
    """Explicit einsum attention for the logit-softclamp path (no Flash/Sage; those use ``DiffusionAttention``)."""

    def __init__(
        self,
        softclamp_logits: bool = False,
        logit_softclamp_value: float = 50.0,
    ):
        super().__init__()
        self.softclamp_logits = softclamp_logits
        self.logit_softclamp_value = logit_softclamp_value

    def forward(self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None):
        scale = q.shape[-1] ** -0.5
        sim = torch.einsum("b h i d, b h j d -> b h i j", q, k) * scale

        if self.softclamp_logits:
            sim = softclamp(sim, self.logit_softclamp_value)

        if mask is not None:
            mask = rearrange(mask, "b j -> b 1 1 j")
            mask_value = -torch.finfo(sim.dtype).max
            sim = sim.masked_fill(~mask, mask_value)

        attn = sim.softmax(dim=-1)
        out = torch.einsum("b h i j, b h j d -> b h i d", attn, v)

        return out, attn


class Residual(Module):
    def __init__(self, num_streams: int, dim: int):
        super().__init__()

    def forward(self, x: Tensor) -> tuple[Tensor, Callable[[Tensor], Tensor]]:
        def apply_residual(output: Tensor) -> Tensor:
            return output + x

        return x, apply_residual


class HyperConnections(Module):
    def __init__(self, num_streams: int, dim: int):
        super().__init__()

    def forward(self, x: Tensor) -> tuple[Tensor, Callable[[Tensor], Tensor]]:
        def apply_residual(output: Tensor) -> Tensor:
            return output + x

        return x, apply_residual

    @staticmethod
    def get_expand_reduce_stream_functions(num_streams: int, disable: bool = False) -> tuple[Callable, Callable]:
        if disable or num_streams <= 1:
            return nn.Identity(), nn.Identity()

        def expand_streams(x: Tensor) -> Tensor:
            return x.unsqueeze(-1).repeat(1, 1, 1, num_streams)

        def reduce_streams(x: Tensor) -> Tensor:
            return x.mean(dim=-1)

        return expand_streams, reduce_streams


def exists(v):
    return v is not None


def default(v, d):
    return v if exists(v) else d


def softclamp(t: Tensor, value: float) -> Tensor:
    return (t / value).tanh() * value


class MultiHeadRMSNorm(Module):
    def __init__(self, dim: int, heads: int = 1):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(heads, 1, dim))

    def forward(self, x: Tensor) -> Tensor:
        return F.normalize(x, dim=-1) * self.gamma * self.scale


class JointAttention(Module):
    def __init__(
        self,
        *,
        dim_inputs: tuple[int, ...],
        dim_head: int = 64,
        heads: int = 8,
        qk_rmsnorm: bool = False,
        softclamp: bool = False,
        softclamp_value: float = 50.0,
        attend_kwargs: dict | None = None,
    ):
        super().__init__()
        attend_kwargs = attend_kwargs or {}

        dim_inner = dim_head * heads

        num_inputs = len(dim_inputs)
        self.num_inputs = num_inputs

        self.to_qkv = ModuleList([nn.Linear(dim_input, dim_inner * 3, bias=False) for dim_input in dim_inputs])

        self.split_heads = Rearrange("b n (qkv h d) -> qkv b h n d", h=heads, qkv=3)

        # Logit soft-clamp is not implemented in diffusion attention backends; keep the upstream path.
        self._use_legacy_attend = softclamp
        if softclamp:
            _allowed_attend = {"softclamp_logits", "logit_softclamp_value"}
            _ak = {k: v for k, v in attend_kwargs.items() if k in _allowed_attend}
            self.attend = Attend(
                **_ak,
                softclamp_logits=True,
                logit_softclamp_value=softclamp_value,
            )
            self.diffusion_attn = None
        else:
            self.attend = None
            self.diffusion_attn = DiffusionAttention(
                num_heads=heads,
                head_size=dim_head,
                softmax_scale=dim_head**-0.5,
                causal=False,
            )

        self.merge_heads = Rearrange("b h n d -> b n (h d)")

        self.to_out = ModuleList([nn.Linear(dim_inner, dim_input, bias=False) for dim_input in dim_inputs])

        self.qk_rmsnorm = qk_rmsnorm
        self.q_rmsnorms: tuple | ModuleList = (None,) * num_inputs
        self.k_rmsnorms: tuple | ModuleList = (None,) * num_inputs

        if qk_rmsnorm:
            self.q_rmsnorms = ModuleList([MultiHeadRMSNorm(dim_head, heads=heads) for _ in range(num_inputs)])
            self.k_rmsnorms = ModuleList([MultiHeadRMSNorm(dim_head, heads=heads) for _ in range(num_inputs)])

        self.register_buffer("dummy", torch.tensor(0), persistent=False)

    def forward(
        self,
        inputs: tuple[Tensor, ...],
        masks: tuple[Tensor | None] | None = None,
    ):
        device = self.dummy.device

        assert len(inputs) == self.num_inputs

        masks = default(masks, (None,) * self.num_inputs)

        all_qkvs = []
        all_masks = []

        for x, mask, to_qkv, q_rmsnorm, k_rmsnorm in zip(inputs, masks, self.to_qkv, self.q_rmsnorms, self.k_rmsnorms):
            qkv = to_qkv(x)
            qkv = self.split_heads(qkv)

            if self.qk_rmsnorm:
                q, k, v = qkv
                q = q_rmsnorm(q)
                k = k_rmsnorm(k)
                qkv = torch.stack((q, k, v))

            all_qkvs.append(qkv)

            if not exists(mask):
                mask = torch.ones(x.shape[:2], device=device, dtype=torch.bool)

            all_masks.append(mask)

        all_qkvs, packed_shape = pack(all_qkvs, "qkv b h * d")
        all_masks, _ = pack(all_masks, "b *")

        q, k, v = all_qkvs

        if self._use_legacy_attend:
            outs, *_ = self.attend(q, k, v, mask=all_masks)
        else:
            # DiffusionAttention expects (batch, seq, heads, head_dim); packed mask [B, seq_k] matches SDPA broadcast_k.
            q_bsn = q.transpose(1, 2)
            k_bsn = k.transpose(1, 2)
            v_bsn = v.transpose(1, 2)
            attn_metadata = None
            if all_masks is not None and not bool(torch.all(all_masks)):
                attn_metadata = AttentionMetadata(attn_mask=all_masks)
            outs = self.diffusion_attn(q_bsn, k_bsn, v_bsn, attn_metadata=attn_metadata)
            outs = outs.transpose(1, 2)

        outs = self.merge_heads(outs)
        outs = unpack(outs, packed_shape, "b * d")

        all_outs = []
        for out, to_out in zip(outs, self.to_out):
            out = to_out(out)
            all_outs.append(out)

        return tuple(all_outs)


class MMDiTBlock(Module):
    def __init__(
        self,
        *,
        dim_text: int,
        dim_image: int,
        dim_cond: int | None = None,
        dim_head: int = 64,
        heads: int = 8,
        qk_rmsnorm: bool = False,
        num_residual_streams: int = 1,
        ff_kwargs: dict | None = None,
    ):
        super().__init__()
        ff_kwargs = ff_kwargs or {}

        residual_klass = Residual if num_residual_streams == 1 else HyperConnections

        self.text_attn_residual_fn = residual_klass(num_residual_streams, dim=dim_text)
        self.text_ff_residual_fn = residual_klass(num_residual_streams, dim=dim_text)

        self.image_attn_residual_fn = residual_klass(num_residual_streams, dim=dim_image)
        self.image_ff_residual_fn = residual_klass(num_residual_streams, dim=dim_image)

        has_cond = exists(dim_cond)
        self.has_cond = has_cond

        if has_cond:
            dim_gammas = (*((dim_text,) * 4), *((dim_image,) * 4))

            dim_betas = (*((dim_text,) * 2), *((dim_image,) * 2))

            self.cond_dims = (*dim_gammas, *dim_betas)

            to_cond_linear = nn.Linear(dim_cond, sum(self.cond_dims))

            self.to_cond = nn.Sequential(
                Rearrange("b d -> b 1 d"),
                nn.SiLU(),
                to_cond_linear,
            )

            nn.init.zeros_(to_cond_linear.weight)
            nn.init.zeros_(to_cond_linear.bias)
            nn.init.constant_(to_cond_linear.bias[: sum(dim_gammas)], 1.0)

        self.text_attn_layernorm = nn.LayerNorm(dim_text, elementwise_affine=not has_cond)
        self.image_attn_layernorm = nn.LayerNorm(dim_image, elementwise_affine=not has_cond)

        self.text_ff_layernorm = nn.LayerNorm(dim_text, elementwise_affine=not has_cond)
        self.image_ff_layernorm = nn.LayerNorm(dim_image, elementwise_affine=not has_cond)

        self.joint_attn = JointAttention(
            dim_inputs=(dim_text, dim_image),
            dim_head=dim_head,
            heads=heads,
        )

        self.text_ff = FeedForward(dim_text, **ff_kwargs)
        self.image_ff = FeedForward(dim_image, **ff_kwargs)

    def forward(
        self,
        *,
        text_tokens: Tensor,
        image_tokens: Tensor,
        text_mask: Tensor | None = None,
        time_cond: Tensor | None = None,
        skip_feedforward_text_tokens: bool = True,
    ):
        assert not (exists(time_cond) ^ self.has_cond), (
            "time condition must be passed in if dim_cond is set at init. it should not be passed in if not set"
        )

        if self.has_cond:
            (
                text_pre_attn_gamma,
                text_post_attn_gamma,
                text_pre_ff_gamma,
                text_post_ff_gamma,
                image_pre_attn_gamma,
                image_post_attn_gamma,
                image_pre_ff_gamma,
                image_post_ff_gamma,
                text_pre_attn_beta,
                text_pre_ff_beta,
                image_pre_attn_beta,
                image_pre_ff_beta,
            ) = self.to_cond(time_cond).split(self.cond_dims, dim=-1)

        text_tokens, add_text_residual = self.text_attn_residual_fn(text_tokens)
        image_tokens, add_image_residual = self.image_attn_residual_fn(image_tokens)

        text_tokens = self.text_attn_layernorm(text_tokens)
        image_tokens = self.image_attn_layernorm(image_tokens)

        if self.has_cond:
            text_tokens = text_tokens * text_pre_attn_gamma + text_pre_attn_beta
            image_tokens = image_tokens * image_pre_attn_gamma + image_pre_attn_beta

        text_tokens, image_tokens = self.joint_attn(
            inputs=(text_tokens, image_tokens),
            masks=(text_mask, None),
        )

        if self.has_cond:
            text_tokens = text_tokens * text_post_attn_gamma
            image_tokens = image_tokens * image_post_attn_gamma

        text_tokens = add_text_residual(text_tokens)
        image_tokens = add_image_residual(image_tokens)

        if not skip_feedforward_text_tokens:
            text_tokens, add_text_residual = self.text_ff_residual_fn(text_tokens)
            text_tokens = self.text_ff_layernorm(text_tokens)

            if self.has_cond:
                text_tokens = text_tokens * text_pre_ff_gamma + text_pre_ff_beta

        image_tokens, add_image_residual = self.image_ff_residual_fn(image_tokens)
        image_tokens = self.image_ff_layernorm(image_tokens)

        if self.has_cond:
            image_tokens = image_tokens * image_pre_ff_gamma + image_pre_ff_beta

        image_tokens = self.image_ff(image_tokens)

        if self.has_cond:
            image_tokens = image_tokens * image_post_ff_gamma

        image_tokens = add_image_residual(image_tokens)

        if skip_feedforward_text_tokens:
            return text_tokens, image_tokens

        text_tokens = self.text_ff(text_tokens)

        if self.has_cond:
            text_tokens = text_tokens * text_post_ff_gamma

        text_tokens = add_text_residual(text_tokens)

        return text_tokens, image_tokens


class MMDiT(Module):
    def __init__(
        self,
        *,
        depth: int,
        dim_image: int,
        num_register_tokens: int = 0,
        final_norm: bool = True,
        num_residual_streams: int = 4,
        **block_kwargs,
    ):
        super().__init__()
        block_kwargs = dict(block_kwargs)
        # Deprecated: attention backend is chosen by diffusion config / forward context.
        block_kwargs.pop("flash_attn", None)
        block_kwargs.pop("flash", None)

        self.expand_streams, self.reduce_streams = HyperConnections.get_expand_reduce_stream_functions(
            num_residual_streams, disable=num_residual_streams == 1
        )

        self.has_register_tokens = num_register_tokens > 0
        self.register_tokens = nn.Parameter(torch.zeros(num_register_tokens, dim_image))
        nn.init.normal_(self.register_tokens, std=0.02)

        self.blocks = ModuleList([])

        for _ in range(depth):
            block = MMDiTBlock(
                dim_image=dim_image,
                num_residual_streams=num_residual_streams,
                **block_kwargs,
            )

            self.blocks.append(block)

        self.norm = RMSNorm(dim_image) if final_norm else nn.Identity()

    def forward(
        self,
        *,
        text_tokens: Tensor,
        image_tokens: Tensor,
        text_mask: Tensor | None = None,
        time_cond: Tensor | None = None,
        should_skip_last_feedforward: bool = True,
    ):
        if self.has_register_tokens:
            register_tokens = repeat(self.register_tokens, "n d -> b n d", b=image_tokens.shape[0])
            image_tokens, packed_shape = pack([register_tokens, image_tokens], "b * d")

        text_tokens = self.expand_streams(text_tokens)
        image_tokens = self.expand_streams(image_tokens)

        for ind, block in enumerate(self.blocks):
            is_last = ind == (len(self.blocks) - 1)

            text_tokens, image_tokens = block(
                time_cond=time_cond,
                text_tokens=text_tokens,
                image_tokens=image_tokens,
                text_mask=text_mask,
                skip_feedforward_text_tokens=is_last and should_skip_last_feedforward,
            )

        if self.has_register_tokens:
            _, image_tokens = unpack(image_tokens, packed_shape, "b * d")

        text_tokens = self.reduce_streams(text_tokens)
        image_tokens = self.reduce_streams(image_tokens)

        image_tokens = self.norm(image_tokens)

        return text_tokens, image_tokens
