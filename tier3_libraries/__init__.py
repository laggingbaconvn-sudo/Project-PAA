# -*- coding: utf-8 -*-
"""
tier3_libraries — Core reusable libraries for Project PAA (Tier 3)

Exports:
- io_utils: atomic_write_json, safe_read_json, read_jsonl, write_jsonl, ensure_dir, safe_read_text, safe_write_text
- math_utils: compute_jaccard_overlap, compute_overlap_ratio, compute_affinity, compute_cosine_similarity, compute_exponential_decay
- text_utils: normalize_concept, validate_self_prefix, is_self_concept, sanitize_prompt_text, format_prompt_block
- security_utils: mask_key, mask_api_key, compute_node_id_hash, generate_session_id, hash_content
- logging_utils: setup_logger
"""

from tier3_libraries.io_utils import (
    atomic_write_json,
    ensure_dir,
    ensure_parent_dir,
    read_jsonl,
    safe_read_json,
    safe_read_text,
    safe_write_text,
    write_jsonl,
)
from tier3_libraries.math_utils import (
    compute_affinity,
    compute_cosine_similarity,
    compute_exponential_decay,
    compute_jaccard_overlap,
    compute_overlap_ratio,
)
from tier3_libraries.text_utils import (
    find_fenced_code_spans,
    format_prompt_block,
    is_self_concept,
    normalize_concept,
    parse_duration_seconds,
    sanitize_prompt_text,
    strip_self_prefix,
    validate_self_prefix,
)
from tier3_libraries.security_utils import (
    compute_node_id_hash,
    generate_session_id,
    hash_content,
    mask_api_key,
    mask_key,
    resolve_safe_subpath,
)
from tier3_libraries.logging_utils import setup_logger

__all__ = [
    "atomic_write_json",
    "safe_read_json",
    "read_jsonl",
    "write_jsonl",
    "ensure_dir",
    "ensure_parent_dir",
    "safe_read_text",
    "safe_write_text",
    "compute_jaccard_overlap",
    "compute_overlap_ratio",
    "compute_affinity",
    "compute_cosine_similarity",
    "compute_exponential_decay",
    "normalize_concept",
    "validate_self_prefix",
    "is_self_concept",
    "strip_self_prefix",
    "sanitize_prompt_text",
    "format_prompt_block",
    "parse_duration_seconds",
    "find_fenced_code_spans",
    "mask_key",
    "mask_api_key",
    "compute_node_id_hash",
    "generate_session_id",
    "hash_content",
    "resolve_safe_subpath",
    "setup_logger",
]
