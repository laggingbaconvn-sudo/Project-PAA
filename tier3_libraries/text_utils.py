# -*- coding: utf-8 -*-
"""
tier3_libraries/text_utils.py — Unified Text and Prompt Formatting Utilities for Project PAA (Tier 3)

Provides robust text sanitization, concept normalization, self-prefix validation,
and prompt block formatting helpers.
"""

import re
from typing import List, Optional, Tuple

SELF_PREFIX = "self."
SELF_PREFIX_LEN = 5


def normalize_concept(name: str) -> str:
    """
    Normalize a concept string into lowercase dot-notation format.
    Replaces non-alphanumeric and non-dot characters with underscore.
    Strips leading and trailing underscores and dots.
    Returns 'general.misc' if empty.
    """
    if not isinstance(name, str):
        name = str(name or "")
    clean = re.sub(r"[^\w\.]", "_", name.strip().lower())
    clean = re.sub(r"_+", "_", clean).strip("_.")
    return clean or "general.misc"


def validate_self_prefix(concept_name: str) -> bool:
    """
    Validate whether a concept name starts with the privileged 5-character prefix 'self.'.
    Only nodes belonging to the 'self' domain are permitted to use this prefix.
    """
    norm = normalize_concept(concept_name)
    return norm.startswith(SELF_PREFIX) and len(norm) > SELF_PREFIX_LEN


def is_self_concept(concept_name: str) -> bool:
    """Convenience alias for validate_self_prefix."""
    return validate_self_prefix(concept_name)


def strip_self_prefix(concept_name: str) -> str:
    """Safely strip the privileged 'self.' prefix from an unauthorized external concept."""
    norm = normalize_concept(concept_name)
    if norm.startswith(SELF_PREFIX):
        stripped = norm[SELF_PREFIX_LEN:].strip("_.")
        return stripped or "general.misc"
    return norm


def sanitize_prompt_text(text: str) -> str:
    """
    Sanitize text intended for system or dialogue prompts.
    Strips unprintable control characters, normalizes Unicode spaces, and trims excess whitespace.
    """
    if not text:
        return ""
    # Strip non-printable ASCII control characters except newline and tab
    clean = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", text)
    # Normalize multiple blank lines to a maximum of two
    clean = re.sub(r"\n{3,}", "\n\n", clean)
    return clean.strip()


def format_prompt_block(header: str, content: str) -> str:
    """
    Format a labeled block for injection into LLM system prompts.
    Returns formatted string e.g.:
    === [HEADER] ===
    content
    """
    clean_header = (header or "").strip().upper()
    clean_content = sanitize_prompt_text(content)
    if not clean_content:
        return ""
    return f"=== [{clean_header}] ===\n{clean_content}\n"


_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(s|m|h|d)?\s*$", re.IGNORECASE)
_DURATION_MULTIPLIERS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}
_FENCED_BLOCK_RE = re.compile(r"```[\s\S]*?```")


def parse_duration_seconds(expr: str) -> Optional[float]:
    """Parse a positive duration literal like '30s', '10m', '2h' into seconds."""
    if not isinstance(expr, str):
        return None
    m = _DURATION_RE.match(expr)
    if not m:
        return None
    value = float(m.group(1))
    unit = (m.group(2) or "s").lower()
    seconds = value * _DURATION_MULTIPLIERS[unit]
    return seconds if seconds > 0.0 else None


def find_fenced_code_spans(text: str) -> List[Tuple[int, int]]:
    """Return [start, end) character spans of triple-backtick code blocks."""
    if not text or "```" not in text:
        return []
    spans = [(m.start(), m.end()) for m in _FENCED_BLOCK_RE.finditer(text)]
    # Treat an unclosed opening fence to EOF as code text so incomplete streams do not execute.
    tail_start = spans[-1][1] if spans else 0
    open_idx = text.find("```", tail_start)
    if open_idx != -1:
        spans.append((open_idx, len(text)))
    return spans

