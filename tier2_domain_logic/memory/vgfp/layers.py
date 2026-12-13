# -*- coding: utf-8 -*-
"""Core neural building blocks for VGFP-54M (QKV_Backbone, Slot_Extractor, Proj64, Decoder)."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import VGFPConfig


class RMSNorm(nn.Module):
    """Bias-free Root Mean Square Normalization preserving exact zero vectors (voidnums)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        normed = x_fp32 * torch.rsqrt(variance + self.eps)
        return normed.type_as(x) * self.weight


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos_offset: int = 0
) -> torch.Tensor:
    """Apply rotary position embeddings to shape (B, H, L, D_head)."""
    seq_len = x.shape[2]
    c = cos[pos_offset : pos_offset + seq_len].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(1)
    s = sin[pos_offset : pos_offset + seq_len].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(1)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    rot1 = x1 * c - x2 * s
    rot2 = x1 * s + x2 * c
    return torch.stack((rot1, rot2), dim=-1).flatten(-2)


class SwiGLUFFN(nn.Module):
    """Bias-free SwiGLU feed-forward block."""

    def __init__(self, hidden_dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MultiHeadAttention(nn.Module):
    """Unified Multi-Head Attention supporting bidirectional, causal, and cross-attention."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.dropout = dropout

        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def project_kv(self, kv_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute reshaped (k, v) tensors of shape (B, H, L, D_head) for cross-attention caching."""
        bsz, kv_len, _ = kv_in.shape
        k = self.k_proj(kv_in).view(bsz, kv_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, kv_len, self.num_heads, self.head_dim).transpose(1, 2)
        return k, v

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: Optional[torch.Tensor] = None,
        *,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
        return_attn_weights: bool = False,
        pos_offset: int = 0,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        precomputed_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, q_len, _ = q_in.shape
        q = self.q_proj(q_in).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)

        if precomputed_kv is not None:
            k, v = precomputed_kv
            if cos is not None and sin is not None:
                q = apply_rope(q, cos, sin, pos_offset=pos_offset)
        else:
            src = q_in if kv_in is None else kv_in
            kv_len = src.shape[1]
            k = self.k_proj(src).view(bsz, kv_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(src).view(bsz, kv_len, self.num_heads, self.head_dim).transpose(1, 2)

            if cos is not None and sin is not None:
                q = apply_rope(q, cos, sin, pos_offset=pos_offset)
                if kv_in is None:
                    k = apply_rope(k, cos, sin, pos_offset=pos_offset)

            if past_kv is not None:
                past_k, past_v = past_kv
                k = torch.cat([past_k, k], dim=2)
                v = torch.cat([past_v, v], dim=2)

        if return_attn_weights:
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            if attn_mask is not None:
                scores = scores + attn_mask
            weights = F.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
            if self.training and self.dropout > 0.0:
                weights_drop = F.dropout(weights, p=self.dropout, training=True)
            else:
                weights_drop = weights
            out = torch.matmul(weights_drop, v)
            out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_dim)
            return self.out_proj(out), weights.mean(dim=1)

        drop_p = self.dropout if self.training else 0.0
        eff_causal = is_causal and attn_mask is None and q_len > 1 and past_kv is None
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=drop_p,
            is_causal=eff_causal,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_dim)
        projected = self.out_proj(out)
        if use_cache:
            return projected, (k, v)
        return projected


class EncoderBlock(nn.Module):
    """Part 1 block: Bidirectional QKV self-attention + SwiGLU FFN."""

    def __init__(self, config: VGFPConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.attn = MultiHeadAttention(config.hidden_dim, config.num_heads, dropout=config.dropout)
        self.norm2 = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.ffn = SwiGLUFFN(config.hidden_dim, config.ffn_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_padding_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(
            self.norm1(x),
            cos=cos,
            sin=sin,
            attn_mask=key_padding_bias,
            is_causal=False,
        )
        x = x + self.ffn(self.norm2(x))
        return x


class SlotBlock(nn.Module):
    """Extracts K independent semantic slots from H_ctx via Cross-Attn + Slot Self-Attn."""

    def __init__(self, config: VGFPConfig) -> None:
        super().__init__()
        self.norm_cross_q = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.norm_cross_kv = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.cross_attn = MultiHeadAttention(
            config.hidden_dim, config.num_heads, dropout=config.dropout
        )
        self.norm_self = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.self_attn = MultiHeadAttention(
            config.hidden_dim, config.num_heads, dropout=config.dropout
        )
        self.norm_ffn = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.ffn = SwiGLUFFN(config.hidden_dim, config.ffn_dim)

    def forward(
        self,
        slots: torch.Tensor,
        h_ctx: torch.Tensor,
        ctx_padding_bias: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cross_out, attn_map = self.cross_attn(
            self.norm_cross_q(slots),
            kv_in=self.norm_cross_kv(h_ctx),
            attn_mask=ctx_padding_bias,
            return_attn_weights=True,
        )
        slots = slots + cross_out
        slots = slots + self.self_attn(self.norm_self(slots), is_causal=False)
        slots = slots + self.ffn(self.norm_ffn(slots))
        return slots, attn_map


class _ProjMLP64(nn.Module):
    def __init__(self, hidden_dim: int, feature_dim: int) -> None:
        super().__init__()
        mid_dim = max(hidden_dim // 2, feature_dim * 2)
        self.fc1 = nn.Linear(hidden_dim, mid_dim, bias=False)
        self.fc2 = nn.Linear(mid_dim, feature_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(x)))


class SemanticProjector64(nn.Module):
    """Dual-branch S^63 projector aligning context slots and feature bank phrases."""

    def __init__(self, config: VGFPConfig) -> None:
        super().__init__()
        self.feature_dim = config.feature_dim
        self.ln_slot = nn.LayerNorm(config.hidden_dim, eps=config.norm_eps)
        self.ln_feat = nn.LayerNorm(config.hidden_dim, eps=config.norm_eps)

        self.proj_slot = _ProjMLP64(config.hidden_dim, config.feature_dim)
        self.proj_feat = _ProjMLP64(config.hidden_dim, config.feature_dim)
        self.proj_feat.load_state_dict(self.proj_slot.state_dict())

        anchor = torch.full(
            (config.feature_dim,), 1.0 / math.sqrt(config.feature_dim), dtype=torch.float32
        )
        self.register_buffer("anchor_new_word", anchor)

        raw_void = torch.randn(config.feature_dim, dtype=torch.float32)
        raw_void = F.normalize(raw_void, p=2, dim=-1)
        self.void_param = nn.Parameter(raw_void)

        self.logit_scale = nn.Parameter(torch.tensor(math.log(config.init_logit_scale)))
        self.max_logit_scale = config.max_logit_scale

    @property
    def void_vec(self) -> torch.Tensor:
        return F.normalize(self.void_param, p=2, dim=-1, eps=1e-6)

    @property
    def clamped_logit_scale(self) -> torch.Tensor:
        return self.logit_scale.exp().clamp(max=self.max_logit_scale)

    def forward_slot(self, z_slots: torch.Tensor) -> torch.Tensor:
        vec = self.proj_slot(self.ln_slot(z_slots))
        return F.normalize(vec.float(), p=2, dim=-1, eps=1e-6).to(dtype=z_slots.dtype)

    def forward_feat(self, feat_hidden: torch.Tensor) -> torch.Tensor:
        vec = self.proj_feat(self.ln_feat(feat_hidden))
        return F.normalize(vec.float(), p=2, dim=-1, eps=1e-6).to(dtype=feat_hidden.dtype)


class DecoderBlock(nn.Module):
    """Part 2 block: Causal Self-Attn -> Focused Cross-Attn (into H_ctx) -> SwiGLU FFN."""

    def __init__(self, config: VGFPConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.self_attn = MultiHeadAttention(
            config.hidden_dim, config.num_heads, dropout=config.dropout
        )
        self.norm2_q = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.norm2_kv = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.cross_attn = MultiHeadAttention(
            config.hidden_dim, config.num_heads, dropout=config.dropout
        )
        self.norm3 = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.ffn = SwiGLUFFN(config.hidden_dim, config.ffn_dim)

    def precompute_cross_kv(self, h_ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute cross-attention (K, V) once per context tensor."""
        return self.cross_attn.project_kv(self.norm2_kv(h_ctx))

    def forward_step(
        self,
        x_step: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        pos_offset: int,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]],
        precomputed_cross_kv: tuple[torch.Tensor, torch.Tensor],
        cross_bias: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Incremental KV-cached single-token decoder step (mathematically identical to full pass)."""
        sa_out, new_kv = self.self_attn(
            self.norm1(x_step),
            cos=cos,
            sin=sin,
            is_causal=True,
            pos_offset=pos_offset,
            past_kv=past_kv,
            use_cache=True,
        )
        x = x_step + sa_out
        x = x + self.cross_attn(
            self.norm2_q(x),
            precomputed_kv=precomputed_cross_kv,
            attn_mask=cross_bias,
            is_causal=False,
        )
        x = x + self.ffn(self.norm3(x))
        return x, new_kv

    def forward(
        self,
        x: torch.Tensor,
        h_ctx: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        self_mask: Optional[torch.Tensor] = None,
        cross_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.self_attn(
            self.norm1(x),
            cos=cos,
            sin=sin,
            attn_mask=self_mask,
            is_causal=(self_mask is None),
        )
        x = x + self.cross_attn(
            self.norm2_q(x),
            kv_in=self.norm2_kv(h_ctx),
            attn_mask=cross_bias,
            is_causal=False,
        )
        x = x + self.ffn(self.norm3(x))
        return x
