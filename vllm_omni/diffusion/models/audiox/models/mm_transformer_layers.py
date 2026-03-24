from __future__ import annotations
from typing import Tuple
from typing import Optional

import torch
import torch.nn as nn
from einops.layers.torch import Rearrange
from vllm.model_executor.layers.layernorm import RMSNorm

from vllm_omni.diffusion.attention.layer import Attention as DiffusionAttention

from .mm_embeddings import apply_rope
from .mm_blocks import MLP, ChannelLastConv1d, ConvMLP


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return x * (1 + scale) + shift


class AudioXSelfAttention(nn.Module):

    def __init__(self, dim: int, nheads: int):
        super().__init__()
        self.dim = dim
        self.nheads = nheads

        head_dim = dim // nheads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.q_norm = RMSNorm(head_dim, eps=1e-6, has_weight=False)
        self.k_norm = RMSNorm(head_dim, eps=1e-6, has_weight=False)
        self._diffusion_attn = DiffusionAttention(
            num_heads=nheads,
            head_size=head_dim,
            softmax_scale=head_dim**-0.5,
            causal=False,
        )

        self.split_into_heads = Rearrange('b n (h d j) -> b h n d j',
                                          h=nheads,
                                          d=dim // nheads,
                                          j=3)

    def apply_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # DiffusionAttention expects (B, seq, heads, head_dim); we use (B, heads, seq, head_dim) internally.
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        out = self._diffusion_attn(q, k, v, attn_metadata=None)
        return out.flatten(2, 3).contiguous()

    def pre_attention(
            self, x: torch.Tensor,
            rot: Optional[torch.Tensor] = None):
        # x: batch_size * n_tokens * n_channels
        qkv = self.qkv(x)
        q, k, v = self.split_into_heads(qkv).chunk(3, dim=-1)
        q = q.squeeze(-1)
        k = k.squeeze(-1)
        v = v.squeeze(-1)
        q = self.q_norm(q)
        k = self.k_norm(k)

        if rot is not None:
            q = apply_rope(q, rot)
            k = apply_rope(k, rot)

        return q, k, v

    def forward(
            self,
            x: torch.Tensor,  # batch_size * n_tokens * n_channels
            rot: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q, k, v = self.pre_attention(x, rot=rot)
        return self.apply_attention(q, k, v)


class AudioXCrossAttention(nn.Module):

    def __init__(self, dim: int, nheads: int):
        super().__init__()
        self.dim = dim
        self.nheads = nheads

        head_dim = dim // nheads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(dim, dim * 2, bias=False)
        self.q_norm = RMSNorm(head_dim, eps=1e-6, has_weight=False)
        self.k_norm = RMSNorm(head_dim, eps=1e-6, has_weight=False)
        self._diffusion_attn = DiffusionAttention(
            num_heads=nheads,
            head_size=head_dim,
            softmax_scale=head_dim**-0.5,
            causal=False,
        )

        self.split_q_into_heads = Rearrange('b n (h d) -> b h n d',
                                          h=nheads,
                                          d=dim // nheads)
        self.split_kv_into_heads = Rearrange('b n (h d j) -> b h n d j',
                                          h=nheads,
                                          d=dim // nheads,
                                          j=2)

    def apply_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        out = self._diffusion_attn(q, k, v, attn_metadata=None)
        return out.flatten(2, 3).contiguous()

    def pre_attention(
            self, x: torch.Tensor,
            context: Optional[torch.Tensor]):
        # x: batch_size * n_tokens * n_channels
        q = self.to_q(x)
        kv = self.to_kv(context)
        q = self.split_q_into_heads(q)
        k, v = self.split_kv_into_heads(kv).chunk(2, dim=-1)
        q = q.squeeze(-1)
        k = k.squeeze(-1)
        v = v.squeeze(-1)
        q = self.q_norm(q)
        k = self.k_norm(k)


        return q, k, v

    def forward(
            self,
            x: torch.Tensor, context=None
    ) -> torch.Tensor:
        q, k, v = self.pre_attention(x, context=context)
        return self.apply_attention(q, k, v)


class MMDitSingleBlock(nn.Module):

    def __init__(self,
                 dim: int,
                 nhead: int,
                 mlp_ratio: float = 4.0,
                 pre_only: bool = False,
                 kernel_size: int = 7,
                 padding: int = 3,
                 cross_attend: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = AudioXSelfAttention(dim, nhead)
        if cross_attend:
            self.cross_attn = AudioXCrossAttention(dim, nhead)
        self.pre_only = pre_only
        if pre_only:
            self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim, bias=True))
        else:
            if kernel_size == 1:
                self.linear1 = nn.Linear(dim, dim)
            else:
                self.linear1 = ChannelLastConv1d(dim, dim, kernel_size=kernel_size, padding=padding)
            self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)

            if kernel_size == 1:
                self.ffn = MLP(dim, int(dim * mlp_ratio))
            else:
                self.ffn = ConvMLP(dim,
                                   int(dim * mlp_ratio),
                                   kernel_size=kernel_size,
                                   padding=padding)

            self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))

    def pre_attention(self, x: torch.Tensor, c: torch.Tensor, rot: Optional[torch.Tensor]):
        # x: BS * N * D
        # cond: BS * D
        modulation = self.adaLN_modulation(c)
        if self.pre_only:
            (shift_msa, scale_msa) = modulation.chunk(2, dim=-1)
            gate_msa = shift_mlp = scale_mlp = gate_mlp = None
        else:
            (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp,
             gate_mlp) = modulation.chunk(6, dim=-1)

        x = modulate(self.norm1(x), shift_msa, scale_msa)
        q, k, v = self.attn.pre_attention(x, rot)
        return (q, k, v), (gate_msa, shift_mlp, scale_mlp, gate_mlp)

    def post_attention(self, x: torch.Tensor, attn_out: torch.Tensor, c: Tuple[torch.Tensor, ...], context=None):
        if self.pre_only:
            return x

        (gate_msa, shift_mlp, scale_mlp, gate_mlp) = c
        x = x + self.linear1(attn_out) * gate_msa
        
        if context is not None:
            x = x + self.cross_attn(x, context=context)

        r = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + self.ffn(r) * gate_mlp

        return x

    def forward(self, x: torch.Tensor, cond: torch.Tensor,
                rot: Optional[torch.Tensor], context: torch.Tensor = None) -> torch.Tensor:
        # x: BS * N * D
        # cond: BS * D
        x_qkv, x_conditions = self.pre_attention(x, cond, rot)
        attn_out = self.attn.apply_attention(*x_qkv)
        x = self.post_attention(x, attn_out, x_conditions, context = context)

        return x
