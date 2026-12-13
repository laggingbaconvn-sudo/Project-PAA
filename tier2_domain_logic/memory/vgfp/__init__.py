# -*- coding: utf-8 -*-
"""VectorGate Feature Parser (VGFP-54M) Tier 2 Memory Subpackage."""

from .architecture import (
    VGFPModel,
    VGFPOutput,
    load_vgfp_safetensors,
    save_vgfp_safetensors,
)
from .config import VGFPConfig
from .engine import (
    VGFPFeatureEngine,
    is_vgfp_installed,
    resolve_vgfp_model_path,
    resolve_vgfp_tokenizer_path,
    sanitize_english_for_vgfp,
    vgfp_engine,
)

__all__ = [
    "VGFPConfig",
    "VGFPModel",
    "VGFPOutput",
    "VGFPFeatureEngine",
    "is_vgfp_installed",
    "load_vgfp_safetensors",
    "resolve_vgfp_model_path",
    "resolve_vgfp_tokenizer_path",
    "sanitize_english_for_vgfp",
    "save_vgfp_safetensors",
    "vgfp_engine",
]
