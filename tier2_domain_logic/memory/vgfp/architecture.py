# -*- coding: utf-8 -*-
"""VectorGate Feature Parser (VGFP-54M) PyTorch architecture & safetensors loader."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from torch.utils.checkpoint import checkpoint

from .config import VGFPConfig
from .layers import (
    DecoderBlock,
    EncoderBlock,
    RMSNorm,
    SemanticProjector64,
    SlotBlock,
    precompute_rope_freqs,
)


@dataclass
class VGFPOutput:
    """Structured output returned by VGFPModel end-to-end forward/decode."""

    v_slots: torch.Tensor
    active_mask: torch.Tensor
    active_coords: torch.Tensor
    generated_token_ids: list[list[int]]
    decoder_logits: Optional[torch.Tensor] = None
    slot_attn: Optional[torch.Tensor] = None


class _TransientContext:
    """Per-forward transient cache bridging Part 1 -> Gate -> Part 2 cleanly."""

    def __init__(self) -> None:
        self.h_ctx: Optional[torch.Tensor] = None
        self.slot_attn: Optional[torch.Tensor] = None
        self.ctx_padding_bias: Optional[torch.Tensor] = None
        self.ctx_input_ids: Optional[torch.Tensor] = None
        self.name_target_ids: Optional[torch.Tensor] = None
        self.target_slot_coords: Optional[torch.Tensor] = None
        self.generate_names: bool = True
        self.max_name_len: int = 8

    def clear(self) -> None:
        self.h_ctx = None
        self.slot_attn = None
        self.ctx_padding_bias = None
        self.ctx_input_ids = None
        self.name_target_ids = None
        self.target_slot_coords = None


def _build_padding_bias(
    attention_mask: Optional[torch.Tensor], dtype: torch.dtype
) -> Optional[torch.Tensor]:
    if attention_mask is None:
        return None
    pad_mask = attention_mask == 0
    if not pad_mask.any():
        return None
    bias = torch.zeros(
        attention_mask.shape[0],
        1,
        1,
        attention_mask.shape[1],
        device=attention_mask.device,
        dtype=dtype,
    )
    return bias.masked_fill(pad_mask.unsqueeze(1).unsqueeze(2), float("-inf"))


class Part1BackboneStage(nn.Module):
    """Part 1: Bidirectional QKV_Backbone + Slot_QKV_Extractor + SemanticProjector64."""

    def __init__(self, config: VGFPConfig, ctx_store: _TransientContext) -> None:
        super().__init__()
        self.config = config
        self._ctx_store = ctx_store

        self.encoder_layers = nn.ModuleList(
            [EncoderBlock(config) for _ in range(config.num_encoder_layers)]
        )
        self.enc_norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)

        slot_init = torch.empty(1, config.num_slots, config.hidden_dim)
        nn.init.orthogonal_(slot_init[0])
        self.slot_queries = nn.Parameter(slot_init)

        self.slot_layers = nn.ModuleList(
            [SlotBlock(config) for _ in range(config.num_slot_layers)]
        )
        self.slot_norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.projector = SemanticProjector64(config)

        cos, sin = precompute_rope_freqs(config.head_dim, config.max_seq_len, config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def encode_context(
        self, h: torch.Tensor, padding_bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        for block in self.encoder_layers:
            if self.training and self.config.gradient_checkpointing:
                h = checkpoint(
                    block, h, self.rope_cos, self.rope_sin, padding_bias, use_reentrant=False
                )
            else:
                h = block(h, self.rope_cos, self.rope_sin, padding_bias)
        return self.enc_norm(h)

    def extract_slots(
        self, h_ctx: torch.Tensor, padding_bias: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = h_ctx.shape[0]
        slots = self.slot_queries.expand(bsz, -1, -1).to(dtype=h_ctx.dtype)
        last_attn = None
        for block in self.slot_layers:
            if self.training and self.config.gradient_checkpointing:
                slots, last_attn = checkpoint(
                    block, slots, h_ctx, padding_bias, use_reentrant=False
                )
            else:
                slots, last_attn = block(slots, h_ctx, padding_bias)
        z_slots = self.slot_norm(slots)
        v_slots = self.projector.forward_slot(z_slots)
        assert last_attn is not None
        return z_slots, last_attn, v_slots

    def forward(self, h_embed: torch.Tensor) -> torch.Tensor:
        padding_bias = self._ctx_store.ctx_padding_bias
        h_ctx = self.encode_context(h_embed, padding_bias=padding_bias)
        _, slot_attn, v_slots = self.extract_slots(h_ctx, padding_bias=padding_bias)
        self._ctx_store.h_ctx = h_ctx
        self._ctx_store.slot_attn = slot_attn
        return v_slots


class Part2NamerStage(nn.Module):
    """Part 2: Ordered Concept_Namer_Decoder operating strictly on non-void slots."""

    def __init__(
        self,
        config: VGFPConfig,
        tok_embeddings: nn.Embedding,
        ctx_store: _TransientContext,
    ) -> None:
        super().__init__()
        self.config = config
        self._ctx_store = ctx_store
        self._tok_emb_ref = [tok_embeddings]

        self.vec_to_dec = nn.Linear(config.feature_dim, config.hidden_dim, bias=False)
        nn.init.normal_(self.vec_to_dec.weight, mean=0.0, std=1.0)
        self.cross_focus_scale = nn.Parameter(torch.tensor(1.0))

        self.decoder_layers = nn.ModuleList(
            [DecoderBlock(config) for _ in range(config.num_decoder_layers)]
        )
        self.dec_norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)

        copy_dim = max(64, config.hidden_dim // 4)
        self.copy_q = nn.Linear(config.hidden_dim, copy_dim, bias=False)
        self.copy_k = nn.Linear(config.hidden_dim, copy_dim, bias=False)
        self.copy_k_prev = nn.Linear(config.hidden_dim, copy_dim, bias=False)
        self.copy_gate = nn.Linear(config.hidden_dim, 1, bias=False)

        cos, sin = precompute_rope_freqs(config.head_dim, config.max_name_len + 4, config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    @property
    def tok_embeddings(self) -> nn.Embedding:
        return self._tok_emb_ref[0]

    def _compute_cross_bias(
        self, slot_attn_act: torch.Tensor, ctx_padding_bias_act: Optional[torch.Tensor]
    ) -> torch.Tensor:
        focus = self.cross_focus_scale.clamp(min=0.0, max=4.0)
        attn_f = slot_attn_act.float()
        padded = F.pad(attn_f, (4, 1), value=0.0)
        span_attn = F.max_pool1d(padded.unsqueeze(1), kernel_size=6, stride=1).squeeze(1)
        log_attn = torch.log(span_attn.clamp(min=1e-3)) * focus
        bias = log_attn.unsqueeze(1).unsqueeze(2).to(dtype=slot_attn_act.dtype)
        if ctx_padding_bias_act is not None:
            bias = bias + ctx_padding_bias_act
        return bias

    def _decode_hidden(
        self,
        dec_in: torch.Tensor,
        h_ctx_act: torch.Tensor,
        cross_bias: torch.Tensor,
    ) -> torch.Tensor:
        x = dec_in
        for block in self.decoder_layers:
            if self.training and self.config.gradient_checkpointing:
                x = checkpoint(
                    block,
                    x,
                    h_ctx_act,
                    self.rope_cos,
                    self.rope_sin,
                    self_mask=None,
                    cross_bias=cross_bias,
                    use_reentrant=False,
                )
            else:
                x = block(
                    x,
                    h_ctx_act,
                    self.rope_cos,
                    self.rope_sin,
                    self_mask=None,
                    cross_bias=cross_bias,
                )
        return self.dec_norm(x)

    def precompute_copy_k(self, h_ctx: torch.Tensor) -> torch.Tensor:
        """Precompute shift-aware pointer-copy key projection once per context sequence."""
        k_c = self.copy_k(h_ctx).float()
        if h_ctx.shape[1] > 1:
            k_prev = self.copy_k_prev(h_ctx[:, :-1, :]).float()
            k_c = torch.cat([k_c[:, :1, :], k_c[:, 1:, :] + k_prev], dim=1)
        return k_c

    def _project_vocab(
        self,
        hidden: torch.Tensor,
        h_ctx_act: Optional[torch.Tensor] = None,
        cross_bias: Optional[torch.Tensor] = None,
        ctx_ids_act: Optional[torch.Tensor] = None,
        precomputed_k_c: Optional[torch.Tensor] = None,
        return_log_probs: bool = True,
    ) -> torch.Tensor:
        scale = 1.0 / math.sqrt(self.config.hidden_dim)
        emb_w = self.tok_embeddings.weight
        if emb_w.dtype != hidden.dtype:
            emb_w = emb_w.to(dtype=hidden.dtype)
        vocab_logits = F.linear(hidden, emb_w) * scale
        if (h_ctx_act is None and precomputed_k_c is None) or ctx_ids_act is None:
            return vocab_logits

        is_2d = hidden.ndim == 2
        hid_3d = hidden.unsqueeze(1) if is_2d else hidden
        v_log_3d = vocab_logits.unsqueeze(1) if is_2d else vocab_logits

        p_vocab = F.softmax(v_log_3d.float(), dim=-1)
        q_c = self.copy_q(hid_3d).float()
        if precomputed_k_c is not None:
            k_c = precomputed_k_c
        else:
            k_c = self.precompute_copy_k(h_ctx_act)
        copy_scores = torch.matmul(q_c, k_c.transpose(-2, -1)) * (1.0 / math.sqrt(q_c.shape[-1]))
        if cross_bias is not None:
            copy_scores = copy_scores + cross_bias.squeeze(1).float()

        invalid_copy = (ctx_ids_act <= self.config.eos_token_id).unsqueeze(1)
        copy_scores = copy_scores.masked_fill(invalid_copy, -1e9)
        p_ctx = F.softmax(copy_scores, dim=-1)

        g = torch.sigmoid(self.copy_gate(hid_3d).float())
        all_invalid = invalid_copy.all(dim=-1, keepdim=True)
        g = g.masked_fill(all_invalid, 0.0)

        p_mix = (1.0 - g) * p_vocab
        scatter_idx = ctx_ids_act.clamp(min=0, max=self.config.vocab_size - 1).unsqueeze(1).expand(
            -1, hid_3d.shape[1], -1
        )
        p_mix = p_mix.scatter_add(-1, scatter_idx, g * p_ctx)
        if not return_log_probs:
            return p_mix.squeeze(1) if is_2d else p_mix
        log_probs = torch.log(p_mix.clamp(min=1e-8))
        return log_probs.squeeze(1) if is_2d else log_probs

    def forward_teacher_forced(
        self,
        v_act: torch.Tensor,
        h_ctx_act: torch.Tensor,
        slot_attn_act: torch.Tensor,
        ctx_padding_bias_act: Optional[torch.Tensor],
        target_name_ids: torch.Tensor,
        ctx_ids_act: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        prefix = self.vec_to_dec(v_act.to(dtype=h_ctx_act.dtype)).unsqueeze(1)
        if target_name_ids.shape[1] > 1:
            tok_embs = self.tok_embeddings(target_name_ids[:, :-1]).to(dtype=prefix.dtype)
            dec_in = torch.cat([prefix, tok_embs], dim=1)
        else:
            dec_in = prefix
        cross_bias = self._compute_cross_bias(slot_attn_act, ctx_padding_bias_act)
        hidden = self._decode_hidden(dec_in, h_ctx_act, cross_bias)
        return self._project_vocab(hidden, h_ctx_act=h_ctx_act, cross_bias=cross_bias, ctx_ids_act=ctx_ids_act)

    @torch.inference_mode()
    def generate_for_active(
        self,
        v_act: torch.Tensor,
        h_ctx_act: torch.Tensor,
        slot_attn_act: torch.Tensor,
        ctx_padding_bias_act: Optional[torch.Tensor],
        max_len: int,
        ctx_ids_act: Optional[torch.Tensor] = None,
        *,
        h_ctx_full: Optional[torch.Tensor] = None,
        b_idx: Optional[torch.Tensor] = None,
    ) -> list[list[int]]:
        """KV-cached, cross-KV-cached, dynamically-compacted greedy decode for surviving slots."""
        n_act = v_act.shape[0]
        if n_act == 0:
            return []

        cross_bias = self._compute_cross_bias(slot_attn_act, ctx_padding_bias_act)
        step_in = self.vec_to_dec(v_act.to(dtype=h_ctx_act.dtype)).unsqueeze(1)

        # Precompute cross-attention (K, V) & pointer-copy K ONCE on unique context sequences
        if h_ctx_full is not None and b_idx is not None:
            single_batch = h_ctx_full.shape[0] == 1
            cross_kvs_base = [blk.precompute_cross_kv(h_ctx_full) for blk in self.decoder_layers]
            copy_k_base = self.precompute_copy_k(h_ctx_full) if ctx_ids_act is not None else None
        else:
            single_batch = False
            cross_kvs_base = [blk.precompute_cross_kv(h_ctx_act) for blk in self.decoder_layers]
            copy_k_base = self.precompute_copy_k(h_ctx_act) if ctx_ids_act is not None else None

        eos_id = self.config.eos_token_id
        out_tokens: list[list[int]] = [[] for _ in range(n_act)]
        alive_orig: list[int] = list(range(n_act))
        alive_b_idx = b_idx
        past_kvs: list[Optional[tuple[torch.Tensor, torch.Tensor]]] = [None] * len(self.decoder_layers)

        ctx_rows: Optional[list[list[int]]] = None
        ctx_sets: Optional[list[set[int]]] = None
        cursor_positions: Optional[list[set[int]]] = None
        if ctx_ids_act is not None:
            ctx_rows = ctx_ids_act.tolist()
            ctx_sets = [{t for t in row if t > eos_id} for row in ctx_rows]
            cursor_positions = [set() for _ in range(n_act)]

        cur_cross_bias = cross_bias
        cur_ctx_ids = ctx_ids_act

        for step_t in range(max_len):
            cur_n = len(alive_orig)
            if cur_n == 0:
                break

            x = step_in
            for layer_i, block in enumerate(self.decoder_layers):
                k_base, v_base = cross_kvs_base[layer_i]
                if single_batch:
                    kv_layer = (k_base.expand(cur_n, -1, -1, -1), v_base.expand(cur_n, -1, -1, -1))
                elif h_ctx_full is not None and alive_b_idx is not None:
                    kv_layer = (k_base[alive_b_idx], v_base[alive_b_idx])
                else:
                    kv_layer = (k_base[alive_orig], v_base[alive_orig])

                x, new_kv = block.forward_step(
                    x,
                    self.rope_cos,
                    self.rope_sin,
                    pos_offset=step_t,
                    past_kv=past_kvs[layer_i],
                    precomputed_cross_kv=kv_layer,
                    cross_bias=cur_cross_bias,
                )
                past_kvs[layer_i] = new_kv

            hidden = self.dec_norm(x)[:, 0, :]

            if copy_k_base is not None:
                if single_batch:
                    cur_copy_k = copy_k_base.expand(cur_n, -1, -1)
                elif h_ctx_full is not None and alive_b_idx is not None:
                    cur_copy_k = copy_k_base[alive_b_idx]
                else:
                    cur_copy_k = copy_k_base[alive_orig]
            else:
                cur_copy_k = None

            next_probs = self._project_vocab(
                hidden,
                cross_bias=cur_cross_bias,
                ctx_ids_act=cur_ctx_ids,
                precomputed_k_c=cur_copy_k,
                return_log_probs=(cur_ctx_ids is None),
            )

            if step_t > 0:
                mask_val = -1e9 if cur_ctx_ids is None else -1.0
                for local_i, orig_i in enumerate(alive_orig):
                    if not out_tokens[orig_i]:
                        continue
                    prev_tok = out_tokens[orig_i][-1]
                    if (
                        ctx_rows is not None
                        and ctx_sets is not None
                        and cursor_positions is not None
                        and cursor_positions[orig_i]
                    ):
                        row_i = ctx_rows[orig_i]
                        allowed_next = {
                            row_i[pos + 1]
                            for pos in cursor_positions[orig_i]
                            if (pos + 1) < len(row_i) and row_i[pos + 1] > eos_id
                        }
                        disallowed = [t for t in ctx_sets[orig_i] if t not in allowed_next]
                        if disallowed:
                            next_probs[local_i, disallowed] = mask_val
                        if prev_tok not in allowed_next:
                            next_probs[local_i, prev_tok] = mask_val
                    else:
                        next_probs[local_i, prev_tok] = mask_val

            next_tok = torch.argmax(next_probs, dim=-1)
            next_tok_list = next_tok.tolist()

            keep_locals: list[int] = []
            keep_origs: list[int] = []
            for local_i, orig_i in enumerate(alive_orig):
                tok_i = int(next_tok_list[local_i])
                if tok_i == eos_id:
                    continue
                out_tokens[orig_i].append(tok_i)
                keep_locals.append(local_i)
                keep_origs.append(orig_i)
                if ctx_rows is not None and cursor_positions is not None:
                    row_i = ctx_rows[orig_i]
                    if step_t == 0 or not cursor_positions[orig_i]:
                        cursor_positions[orig_i] = {
                            pos for pos, tid in enumerate(row_i) if tid == tok_i
                        }
                    else:
                        cursor_positions[orig_i] = {
                            pos + 1
                            for pos in cursor_positions[orig_i]
                            if (pos + 1) < len(row_i) and row_i[pos + 1] == tok_i
                        }

            if not keep_locals:
                break

            if len(keep_locals) < cur_n:
                keep_idx = torch.tensor(keep_locals, dtype=torch.long, device=v_act.device)
                next_tok = next_tok[keep_idx]
                cur_cross_bias = cur_cross_bias[keep_idx]
                if cur_ctx_ids is not None:
                    cur_ctx_ids = cur_ctx_ids[keep_idx]
                if alive_b_idx is not None:
                    alive_b_idx = alive_b_idx[keep_idx]
                for layer_i in range(len(past_kvs)):
                    pk, pv = past_kvs[layer_i]  # type: ignore[misc]
                    past_kvs[layer_i] = (pk[keep_idx], pv[keep_idx])
                alive_orig = keep_origs

            step_in = self.tok_embeddings(next_tok).unsqueeze(1).to(dtype=step_in.dtype)

        return out_tokens

    def forward(self, v_slots: torch.Tensor) -> VGFPOutput:
        h_ctx = self._ctx_store.h_ctx
        slot_attn = self._ctx_store.slot_attn
        if h_ctx is None or slot_attn is None:
            raise RuntimeError("Part2NamerStage invoked without cached Part 1 context")

        active_mask = v_slots.abs().sum(dim=-1) > 1e-6
        if self._ctx_store.target_slot_coords is not None:
            active_coords = self._ctx_store.target_slot_coords
        else:
            active_coords = torch.nonzero(active_mask, as_tuple=False)

        n_act = int(active_coords.shape[0])
        pad_bias = self._ctx_store.ctx_padding_bias

        if n_act == 0:
            return VGFPOutput(
                v_slots=v_slots,
                active_mask=active_mask,
                active_coords=active_coords,
                generated_token_ids=[],
                decoder_logits=None,
                slot_attn=slot_attn,
            )

        b_idx = active_coords[:, 0]
        s_idx = active_coords[:, 1]
        v_act = v_slots[b_idx, s_idx]
        h_ctx_act = h_ctx[b_idx]
        slot_attn_act = slot_attn[b_idx, s_idx]
        pad_bias_act = pad_bias[b_idx] if pad_bias is not None else None
        ctx_ids = self._ctx_store.ctx_input_ids
        ctx_ids_act = ctx_ids[b_idx] if ctx_ids is not None else None

        logits: Optional[torch.Tensor] = None
        gen_tokens: list[list[int]] = []

        if self._ctx_store.name_target_ids is not None:
            logits = self.forward_teacher_forced(
                v_act,
                h_ctx_act,
                slot_attn_act,
                pad_bias_act,
                self._ctx_store.name_target_ids,
                ctx_ids_act=ctx_ids_act,
            )
        elif self._ctx_store.generate_names:
            gen_tokens = self.generate_for_active(
                v_act,
                h_ctx_act,
                slot_attn_act,
                pad_bias_act,
                max_len=self._ctx_store.max_name_len,
                ctx_ids_act=ctx_ids_act,
                h_ctx_full=h_ctx,
                b_idx=b_idx,
            )

        return VGFPOutput(
            v_slots=v_slots,
            active_mask=active_mask,
            active_coords=active_coords,
            generated_token_ids=gen_tokens,
            decoder_logits=logits,
            slot_attn=slot_attn,
        )


class VGFPModel(nn.Module):
    """VectorGate Feature Parser (~54M params) designed for stensgate interception at layer=1."""

    def __init__(self, config: Optional[VGFPConfig] = None) -> None:
        super().__init__()
        self.config = config or VGFPConfig()
        self.tok_embeddings = nn.Embedding(
            self.config.vocab_size, self.config.hidden_dim, padding_idx=self.config.pad_token_id
        )
        self._ctx_store = _TransientContext()
        self.layers = nn.ModuleList(
            [
                Part1BackboneStage(self.config, self._ctx_store),
                Part2NamerStage(self.config, self.tok_embeddings, self._ctx_store),
            ]
        )

    @property
    def part1(self) -> Part1BackboneStage:
        return self.layers[0]  # type: ignore[return-value]

    @property
    def part2(self) -> Part2NamerStage:
        return self.layers[1]  # type: ignore[return-value]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_part1(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_embed = self.tok_embeddings(input_ids)
        padding_bias = _build_padding_bias(attention_mask, h_embed.dtype)
        h_ctx = self.part1.encode_context(h_embed, padding_bias=padding_bias)
        z_slots, slot_attn, v_slots = self.part1.extract_slots(h_ctx, padding_bias=padding_bias)
        return v_slots, h_ctx, slot_attn, z_slots

    def encode_feature_names(
        self,
        feat_input_ids: torch.Tensor,
        feat_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode Port 2 feature phrases into unit vectors on S^63."""
        h_embed = self.tok_embeddings(feat_input_ids)
        padding_bias = _build_padding_bias(feat_attention_mask, h_embed.dtype)
        h_ctx = self.part1.encode_context(h_embed, padding_bias=padding_bias)

        if feat_attention_mask is None:
            pooled = h_ctx.mean(dim=1)
        else:
            weights = feat_attention_mask.to(dtype=h_ctx.dtype).unsqueeze(-1)
            denom = weights.sum(dim=1).clamp(min=1.0)
            pooled = (h_ctx * weights).sum(dim=1) / denom

        return self.part1.projector.forward_feat(pooled)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        name_target_ids: Optional[torch.Tensor] = None,
        target_slot_coords: Optional[torch.Tensor] = None,
        generate_names: bool = True,
        max_name_len: Optional[int] = None,
    ) -> VGFPOutput:
        """Full 2-stage forward pass compatible with stensgate hooks at layer=1."""
        h = self.tok_embeddings(input_ids)
        self._ctx_store.ctx_input_ids = input_ids
        self._ctx_store.ctx_padding_bias = _build_padding_bias(attention_mask, h.dtype)
        self._ctx_store.name_target_ids = name_target_ids
        self._ctx_store.target_slot_coords = target_slot_coords
        self._ctx_store.generate_names = generate_names
        self._ctx_store.max_name_len = max_name_len or self.config.max_name_len

        for stage in self.layers:
            h = stage(h)
        return h


def save_vgfp_safetensors(model: VGFPModel, path: str, extra_metadata: dict[str, str] | None = None) -> None:
    meta = model.config.to_metadata()
    if extra_metadata:
        meta.update({str(k): str(v) for k, v in extra_metadata.items()})
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    safetensors_save_file(tensors, path, metadata=meta)


def load_vgfp_safetensors(
    path: str, device: str = "cpu", dtype: torch.dtype | None = None, strict: bool = True
) -> VGFPModel:
    """Instantiate VGFPModel from safetensors metadata and load weights cleanly."""
    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = dict(handle.metadata() or {})
    config = VGFPConfig.from_metadata(metadata)
    model = VGFPModel(config)
    state_dict = safetensors_load_file(path, device="cpu")
    model.load_state_dict(state_dict, strict=strict)
    if dtype is not None:
        model = model.to(dtype=dtype)
    return model.to(device=device)
