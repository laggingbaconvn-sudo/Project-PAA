# -*- coding: utf-8 -*-
"""
tier3_libraries/security_utils.py — Unified Security, Masking, and Hashing Utilities for Project PAA (Tier 3)

Provides security helpers:
- API key masking for safe UI display and logs.
- Deterministic hashing for node IDs and session digests.
- Unique session ID generation.
"""

from datetime import datetime, timezone
import hashlib
import os
from typing import Optional, Union
import uuid


def mask_key(key: Optional[str]) -> str:
    """
    Mask an API key or sensitive token for safe display in UI or logs.
    Shows the first 6 characters and last 4 characters, obscuring the middle.
    If length is less than 8 characters, replaces with asterisks.
    """
    if not key:
        return ""
    k = str(key).strip()
    if len(k) < 8:
        return "********"
    if len(k) <= 12:
        return k[:2] + "..." + k[-2:]
    return k[:6] + "..." + k[-4:]


def mask_api_key(key: Optional[str]) -> str:
    """Convenience alias for mask_key."""
    return mask_key(key)


def compute_node_id_hash(content: Union[str, bytes], length: int = 8) -> str:
    """
    Compute a deterministic SHA-256 hash substring from content for node ID generation.
    Returns lowercase hexadecimal string of specified length (default 8).
    """
    if isinstance(content, str):
        payload = content.encode("utf-8")
    else:
        payload = bytes(content or b"")
    digest = hashlib.sha256(payload).hexdigest()
    return digest[:max(4, min(64, length))]


def generate_session_id(prefix: str = "s_") -> str:
    """
    Generate a timestamped, pseudo-unique session identifier.
    Format: {prefix}YYYYMMDD_HHMMSS_{short_uuid}
    """
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    rnd = uuid.uuid4().hex[:6]
    return f"{prefix}{ts}_{rnd}"


def hash_content(content: Union[str, bytes], algorithm: str = "sha256") -> str:
    """Compute a cryptographic hash digest of arbitrary text or byte content."""
    if isinstance(content, str):
        payload = content.encode("utf-8")
    else:
        payload = bytes(content or b"")
    h = hashlib.new(algorithm)
    h.update(payload)
    return h.hexdigest()


def resolve_safe_subpath(base_dir: str, target_path: str) -> str:
    """Resolve target_path inside base_dir and reject traversal or cross-drive escapes."""
    if not base_dir or not target_path or not str(target_path).strip():
        raise ValueError("Empty path is not permitted inside sandbox.")
    raw = str(target_path).strip()
    if os.path.isabs(raw):
        raise ValueError(f"Absolute path not permitted inside sandbox: {raw}")
    base_abs = os.path.abspath(base_dir)
    resolved = os.path.abspath(os.path.join(base_abs, raw))
    if os.path.commonpath([base_abs, resolved]) != base_abs or resolved == base_abs:
        raise ValueError(f"Path escapes sandbox root: {raw}")
    return resolved
