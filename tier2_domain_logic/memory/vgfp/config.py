# -*- coding: utf-8 -*-
"""Configuration for VectorGate Feature Parser (VGFP-54M)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Any


@dataclass
class VGFPConfig:
    """Architecture hyperparameters for VGFP (~54M params)."""

    # Vocabulary & special tokens (matches tier4_storage/models/vgfp/tokenizer.json)
    vocab_size: int = 16384
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2

    # Backbone dimensions
    hidden_dim: int = 512
    num_heads: int = 8
    ffn_dim: int = 1536
    num_encoder_layers: int = 6
    num_slot_layers: int = 2
    num_decoder_layers: int = 4
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0

    # Slot & S^63 unit vector space
    num_slots: int = 36
    feature_dim: int = 64
    max_name_len: int = 8

    # Contrastive temperature & Gate defaults
    init_logit_scale: float = 14.285714  # 1 / 0.07
    max_logit_scale: float = 100.0
    match_threshold: float = 0.82
    void_threshold: float = 0.75

    # Runtime options
    tie_word_embeddings: bool = True
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        if self.num_slots <= 0 or self.feature_dim <= 0:
            raise ValueError("num_slots and feature_dim must be positive")

    @property
    def head_dim(self) -> int:
        return self.hidden_dim // self.num_heads

    def to_metadata(self) -> dict[str, str]:
        """Serialize config into flat string dict compatible with safetensors metadata."""
        return {"vgfp_config": json.dumps(asdict(self), sort_keys=True)}

    @classmethod
    def from_metadata(cls, metadata: dict[str, Any]) -> VGFPConfig:
        raw = metadata.get("vgfp_config")
        if not raw:
            return cls()
        data = json.loads(raw) if isinstance(raw, str) else dict(raw)
        return cls(**data)
