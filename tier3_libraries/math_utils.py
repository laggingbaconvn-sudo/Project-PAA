# -*- coding: utf-8 -*-
"""
tier3_libraries/math_utils.py — Unified Mathematical and Metric Utilities for Project PAA (Tier 3)

Provides robust mathematical functions with zero-division safeguards:
- Jaccard similarity / overlap index.
- Overlap ratio (subset overlap against smaller set or target set).
- Dual-space affinity calculation.
- Cosine similarity for vectors and dictionary embeddings.
- Exponential / Ebbinghaus decay functions with boundary protection.
"""

import math
from typing import Any, Dict, Iterable, Sequence, Set, Union


def compute_jaccard_overlap(
    set_a: Union[Set[Any], Iterable[Any]],
    set_b: Union[Set[Any], Iterable[Any]],
) -> float:
    """
    Compute Jaccard similarity index: |A ∩ B| / |A ∪ B|.
    Guarantees 0.0 if either set is empty or union is empty.
    """
    s_a = set(set_a) if not isinstance(set_a, set) else set_a
    s_b = set(set_b) if not isinstance(set_b, set) else set_b
    if not s_a or not s_b:
        return 0.0

    intersection = len(s_a & s_b)
    if intersection == 0:
        return 0.0

    union_size = len(s_a | s_b)
    if union_size == 0:
        return 0.0

    return round(intersection / union_size, 4)


def compute_overlap_ratio(
    set_a: Union[Set[Any], Iterable[Any]],
    set_b: Union[Set[Any], Iterable[Any]],
) -> float:
    """
    Compute overlap ratio relative to the smaller set: |A ∩ B| / min(|A|, |B|).
    Returns 0.0 if either set is empty.
    """
    s_a = set(set_a) if not isinstance(set_a, set) else set_a
    s_b = set(set_b) if not isinstance(set_b, set) else set_b
    if not s_a or not s_b:
        return 0.0

    intersection = len(s_a & s_b)
    if intersection == 0:
        return 0.0

    min_size = min(len(s_a), len(s_b))
    if min_size == 0:
        return 0.0

    return round(intersection / min_size, 4)


def compute_affinity(
    set_a: Union[Set[Any], Iterable[Any]],
    set_b: Union[Set[Any], Iterable[Any]],
    overlap_weight: float = 0.6,
    jaccard_weight: float = 0.4,
) -> float:
    """
    Compute dual-space affinity score combining overlap ratio and Jaccard similarity.
    base_affinity = (overlap * overlap_weight) + (jaccard * jaccard_weight)
    """
    s_a = set(set_a) if not isinstance(set_a, set) else set_a
    s_b = set(set_b) if not isinstance(set_b, set) else set_b
    if not s_a or not s_b:
        return 0.0

    intersection = len(s_a & s_b)
    if intersection == 0:
        return 0.0

    min_size = min(len(s_a), len(s_b))
    overlap = intersection / min_size if min_size > 0 else 0.0

    union_size = len(s_a | s_b)
    jaccard = intersection / union_size if union_size > 0 else 0.0

    score = (overlap * overlap_weight) + (jaccard * jaccard_weight)
    return round(min(1.0, max(0.0, score)), 4)


def compute_cosine_similarity(
    vec_a: Sequence[float],
    vec_b: Sequence[float],
) -> float:
    """
    Compute cosine similarity between two numeric vectors.
    Protected against zero-norm division and unequal length inputs.
    """
    if not vec_a or not vec_b:
        return 0.0

    n = min(len(vec_a), len(vec_b))
    if n == 0:
        return 0.0

    dot = sum(vec_a[i] * vec_b[i] for i in range(n))
    norm_a = math.sqrt(sum(vec_a[i] ** 2 for i in range(n)))
    norm_b = math.sqrt(sum(vec_b[i] ** 2 for i in range(n)))

    if norm_a <= 1e-9 or norm_b <= 1e-9:
        return 0.0

    sim = dot / (norm_a * norm_b)
    return round(min(1.0, max(-1.0, sim)), 4)


def compute_exponential_decay(
    initial_value: float,
    decay_rate: float,
    steps: float = 1.0,
    min_value: float = 0.0,
) -> float:
    """
    Compute exponential decay value:
    value = initial_value * ((1.0 - effective_decay) ** steps)
    Safeguards against negative values, NaN, and runaway decay.
    """
    if initial_value <= min_value or steps <= 0:
        return float(initial_value)

    rate = max(0.0, min(1.0, float(decay_rate)))
    factor = (1.0 - rate) ** steps
    result = initial_value * factor
    return round(max(min_value, result), 4)
