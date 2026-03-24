# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Upstream: https://github.com/ZeyueT/AudioX/tree/main/audiox/models (MAF.py)

from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange

from vllm_omni.diffusion.attention.layer import Attention as DiffusionAttention


class _MAFCrossAttentionBlock(nn.Module):
    """Experts (query) attend to fused multimodal tokens (key/value), via vLLM-Omni DiffusionAttention."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        head_dim = dim // num_heads
        self._num_heads = num_heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(dim, dim * 2, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.attn = DiffusionAttention(
            num_heads=num_heads,
            head_size=head_dim,
            softmax_scale=head_dim**-0.5,
            causal=False,
        )
        nn.init.zeros_(self.to_out.weight)

    def forward(self, experts: torch.Tensor, full_context: torch.Tensor) -> torch.Tensor:
        # experts: [B, E, D], full_context: [B, L, D]
        nh = self._num_heads
        q = rearrange(self.to_q(experts), "b e (nh d) -> b e nh d", nh=nh)
        k, v = self.to_kv(full_context).chunk(2, dim=-1)
        k = rearrange(k, "b l (nh d) -> b l nh d", nh=nh)
        v = rearrange(v, "b l (nh d) -> b l nh d", nh=nh)
        q_bsn = q.transpose(1, 2).contiguous()
        k_bsn = k.transpose(1, 2).contiguous()
        v_bsn = v.transpose(1, 2).contiguous()
        out = self.attn(q_bsn, k_bsn, v_bsn, attn_metadata=None)
        out = out.transpose(1, 2).contiguous()
        out = rearrange(out, "b e h d -> b e (h d)")
        out = self.to_out(out)
        return self.norm(experts + out)


class _MAFFusionBlock(nn.Module):
    """Pre-norm self-attention + FFN (replaces one ``TransformerEncoderLayer``)."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        head_dim = dim // num_heads
        self._num_heads = num_heads
        hidden = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.self_attn = DiffusionAttention(
            num_heads=num_heads,
            head_size=head_dim,
            softmax_scale=head_dim**-0.5,
            causal=False,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        q, k, v = self.to_qkv(h).chunk(3, dim=-1)
        nh = self._num_heads
        q = rearrange(q, "b s (nh d) -> b s nh d", nh=nh)
        k = rearrange(k, "b s (nh d) -> b s nh d", nh=nh)
        v = rearrange(v, "b s (nh d) -> b s nh d", nh=nh)
        q_bsn = q.transpose(1, 2).contiguous()
        k_bsn = k.transpose(1, 2).contiguous()
        v_bsn = v.transpose(1, 2).contiguous()
        out = self.self_attn(q_bsn, k_bsn, v_bsn, attn_metadata=None)
        out = out.transpose(1, 2).contiguous()
        out = rearrange(out, "b s h d -> b s (h d)")
        x = x + out
        x = x + self.ff(self.norm2(x))
        return x


class MAF_Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_experts_per_modality: int,
        num_heads: int,
        num_fusion_layers: int,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_experts_per_modality = num_experts_per_modality
        total_experts = num_experts_per_modality * 3

        self.gating_network = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Linear(dim, 3),
            nn.Sigmoid(),
        )

        self.unified_experts = nn.Parameter(torch.randn(total_experts, dim))

        self.cross_block = _MAFCrossAttentionBlock(dim, num_heads)
        self.fusion_blocks = nn.ModuleList(
            [_MAFFusionBlock(dim, num_heads, mlp_ratio) for _ in range(num_fusion_layers)]
        )

        self.norm_v2 = nn.LayerNorm(dim)
        self.norm_t2 = nn.LayerNorm(dim)
        self.norm_a2 = nn.LayerNorm(dim)
        self.bypass_gate_v = nn.Parameter(torch.tensor(-10.0))
        self.bypass_gate_t = nn.Parameter(torch.tensor(-10.0))
        self.bypass_gate_a = nn.Parameter(torch.tensor(-10.0))

    def forward(
        self,
        video_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        audio_tokens: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch_size = video_tokens.shape[0]

        v_global = video_tokens.mean(dim=1)
        t_global = text_tokens.mean(dim=1)
        a_global = audio_tokens.mean(dim=1)

        all_global = torch.cat([v_global, t_global, a_global], dim=1)
        gates = self.gating_network(all_global)
        w_v, w_t, w_a = gates.chunk(3, dim=-1)

        gated_v = video_tokens * w_v.unsqueeze(-1)
        gated_t = text_tokens * w_t.unsqueeze(-1)
        gated_a = audio_tokens * w_a.unsqueeze(-1)

        full_context = torch.cat([gated_v, gated_t, gated_a], dim=1)

        experts = self.unified_experts.unsqueeze(0).expand(batch_size, -1, -1)
        updated_experts = self.cross_block(experts, full_context)

        for blk in self.fusion_blocks:
            updated_experts = blk(updated_experts)

        fused_v_experts, fused_t_experts, fused_a_experts = updated_experts.chunk(3, dim=1)

        refinement_v = fused_v_experts.mean(dim=1)
        refinement_t = fused_t_experts.mean(dim=1)
        refinement_a = fused_a_experts.mean(dim=1)

        alpha_v = torch.sigmoid(self.bypass_gate_v)
        alpha_t = torch.sigmoid(self.bypass_gate_t)
        alpha_a = torch.sigmoid(self.bypass_gate_a)

        final_v = video_tokens + alpha_v * self.norm_v2(refinement_v).unsqueeze(1)
        final_t = text_tokens + alpha_t * self.norm_t2(refinement_t).unsqueeze(1)
        final_a = audio_tokens + alpha_a * self.norm_a2(refinement_a).unsqueeze(1)

        return {
            "video": final_v,
            "text": final_t,
            "audio": final_a,
        }
