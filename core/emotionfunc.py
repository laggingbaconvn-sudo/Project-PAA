# -*- coding: utf-8 -*-
"""
emotionfunc v3 — Emotion Engine as a storage-agnostic framework.

The framework NEVER decides where data lives. The CALLER passes explicit
file paths for every load/save. This keeps the framework pure math + IO
on given paths, so any project can store personality folders wherever it
wants (see outputs.py for the caller-side convention used by this app).

Two file kinds per personality folder (the caller's convention):

    emotionalweight.json  — weights ONLY (what the owner adjusts).
    emotionaling.json     — computation state (E_t vector, alpha, bias,
                            x_scale). NO weight-editing functions live here;
                            it only computes USING the adjusted weights.

Classes:
    EmotionalWeight  — gains + optional coupling matrix; .weighted(x)
    Emotionaling     — recurrent state E_t = tanh(a*E_{t-1} + (1-a)*(W.x) + B);
                       .update(weights, x_t) -> new signed-% state; .inject_text()

Axis order (positional, fixed): V, T, C, D, Ts, P, En, G
(Mood, Trust, Calm, Dominance, Tease, Possessive, Energy, Guilt)
Bipolar: +100 = positive meaning, -100 = the exact opposite.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

__all__ = ["AXES", "AXIS_MEANINGS", "EmotionalWeight", "Emotionaling"]

AXES: List[str] = ["V", "T", "C", "D", "Ts", "P", "En", "G"]

AXIS_MEANINGS: Dict[str, Dict[str, str]] = {
    "V":  {"+": "good mood",         "-": "bad mood"},
    "T":  {"+": "trusting",          "-": "wary / distrustful"},
    "C":  {"+": "calm",              "-": "agitated / tense"},
    "D":  {"+": "dominant",          "-": "deferential"},
    "Ts": {"+": "playful / teasing", "-": "dead serious"},
    "P":  {"+": "possessive",        "-": "detached / hands-off"},
    "En": {"+": "high energy",       "-": "low energy / tired"},
    "G":  {"+": "guilty",            "-": "at ease / no guilt"},
}

_N = len(AXES)
_IDX = {a: i for i, a in enumerate(AXES)}


def _vec(x: Optional[Sequence[float] | Mapping[str, float]]) -> List[float]:
    """Positional vector [V,T,C,D,Ts,P,En,G] preferred; dict accepted."""
    if x is None:
        return [0.0] * _N
    if isinstance(x, Mapping):
        return [float(x.get(a, 0.0) or 0.0) for a in AXES]
    seq = list(x)
    if len(seq) != _N:
        raise ValueError(
            f"emotion vector must have {_N} values in order {AXES}, got {len(seq)}")
    return [float(v) for v in seq]


def _number(v: Any, what: str) -> float:
    """Strict scalar coercion for values read from disk — bool is NOT a number."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise TypeError(f"emotionaling.{what} must be a number, got {v!r}")
    return float(v)


def _stored_vector(value: Any, what: str) -> Optional[List[float]]:
    """
    Normalize an on-disk state/bias field to a positional List[float] in AXES
    order — the ONE in-memory form. save() writes {axis: value} dicts
    (human-editable); positional lists are accepted too, so both IO forms
    unify to the same instance type. Raises (never silently defaults) on the
    wrong type, a missing axis in a dict, or a wrong-length list.
    """
    if value is None:
        return None
    if isinstance(value, Mapping):
        for a in AXES:
            if a not in value:
                raise ValueError(f"emotionaling.{what} is missing axis {a!r}")
        seq = [value[a] for a in AXES]
    else:
        seq = list(value)
        if len(seq) != _N:
            raise ValueError(
                f"emotionaling.{what} must have {_N} values in order {AXES}, "
                f"got {len(seq)}")
    return [_number(v, f"{what}[{a}]") for a, v in zip(AXES, seq)]


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


# ---------------------------------------------------------------------------
# EmotionalWeight — the adjustable layer (emotionalweight.json)
# ---------------------------------------------------------------------------

class EmotionalWeight:
    """
    Weight system, adjustable ONLY through explicit calls (owner tuning).
    Neutral by construction: gains all 1.0, no coupling — identical inputs
    across axes always produce identical outputs across axes.
    """

    def __init__(self, gains: Optional[List[float]] = None,
                 coupling: Optional[List[List[float]]] = None) -> None:
        # float() coercion: a hand-edited "1.5" string must fail HERE as
        # ValueError (outputs._load_weights falls back to neutral weights),
        # not later as a TypeError inside every weighted() call.
        self.gains: List[float] = ([float(g) for g in gains] if gains
                                   else [1.0] * _N)
        if len(self.gains) != _N:
            raise ValueError(f"gains must have {_N} entries")
        if coupling is not None:
            # validate the FULL shape now — a malformed matrix must fail at
            # load time (caught by the caller's fallback), not blow up with
            # an IndexError inside every future update() call
            if (len(coupling) != _N
                    or any(len(row) != _N for row in coupling)):
                raise ValueError(
                    f"coupling must be a {_N}x{_N} matrix, got "
                    f"{len(coupling)}x{len(coupling[0]) if coupling else 0}")
        self.coupling: Optional[List[List[float]]] = (
            [[float(c) for c in row] for row in coupling]
            if coupling is not None else None)

    def adjust(self, axis: str, delta: float) -> float:
        """gain[axis] += delta (additive). Returns the new gain."""
        self.gains[_IDX[axis]] += float(delta)
        return self.gains[_IDX[axis]]

    def weighted(self, x_norm: Sequence[float]) -> List[float]:
        if self.coupling is not None:
            return [sum(self.coupling[i][j] * x_norm[j] for j in range(_N))
                    for i in range(_N)]
        return [self.gains[i] * x_norm[i] for i in range(_N)]

    # -- file IO (caller provides the path) -----------------------------------

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"axes": AXES, "gains": self.gains,
                       "coupling": self.coupling}, f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path: str) -> "EmotionalWeight":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(gains=d.get("gains"), coupling=d.get("coupling"))

    # -- dict view -------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {"gains": self.gains, "coupling": self.coupling}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "EmotionalWeight":
        return cls(gains=d.get("gains"), coupling=d.get("coupling"))


# ---------------------------------------------------------------------------
# Emotionaling — the computation layer (emotionaling.json)
# Owns the STATE and the computation constants. Contains no weight editing:
# it computes USING whatever EmotionalWeight the caller hands it.
# ---------------------------------------------------------------------------

class Emotionaling:
    """
    Recurrent state engine: E_t = tanh(alpha*E_{t-1} + (1-alpha)*(W.x) + B).

    IO contract (unified):
        in-memory  state/bias are ALWAYS positional List[float] in AXES order
        on disk    save() writes {axis: value} dicts; load() accepts BOTH the
                   dict form and a positional list, validates strictly, and
                   normalizes to the in-memory list form

    x_scale is the raw input magnitude the model speaks in — 100.0 = the
    model's percent scale (the caller feeds -100..100 values, see outputs.py).
    """

    def __init__(self,
                 state: Optional[Sequence[float] | Mapping[str, float]] = None,
                 alpha: float = 0.6,
                 bias: Optional[Sequence[float] | Mapping[str, float]] = None,
                 x_scale: float = 100.0) -> None:
        self.state: List[float] = (_clamp_list(_vec(state), -1.0, 1.0)
                                   if state is not None else [0.0] * _N)
        self.alpha = _clamp(float(alpha), 0.0, 1.0)
        self.bias = (_clamp_list(_vec(bias), -1.0, 1.0)
                     if bias is not None else [0.0] * _N)
        self.x_scale = float(x_scale)   # max |raw input| (100 = model % scale)
        if self.x_scale <= 0:           # same guard load() enforces — a 0 here
            raise ValueError(           # would ZeroDivisionError inside update()
                f"x_scale must be > 0, got {x_scale}")

    def update(self, weights: EmotionalWeight,
               x_t: Optional[Sequence[float] | Mapping[str, float]] = None
               ) -> Dict[str, float]:
        """
        One turn: X_t (LLM read, 0..x_scale per axis) through the adjusted
        weights, blended with the previous state by alpha, squashed by tanh.
        Returns the new state as signed percentages (-100..100) per axis.
        """
        x_raw = _vec(x_t)
        # symmetric clamp: X_t may be negative (bipolar axes, -100..100)
        x_norm = [_clamp(v, -self.x_scale, self.x_scale) / self.x_scale for v in x_raw]
        wx = weights.weighted(x_norm)   

        a = self.alpha
        z = [a * self.state[i] + (1.0 - a) * wx[i] + self.bias[i]
             for i in range(_N)]
        self.state = [math.tanh(v) for v in z]
        return self.as_percent()

    def as_percent(self) -> Dict[str, float]:
        return {a: round(self.state[_IDX[a]] * 100.0, 1) for a in AXES}

    def as_vector(self) -> List[float]:
        return [round(s * 100.0, 1) for s in self.state]

    def inject_text(self) -> str:
        """One-line system-prompt summary. Only visibly active axes (|v| >= 15%)
        are listed. The caller inserts this line into the designated slot."""
        parts = []
        for a in AXES:
            v = self.state[_IDX[a]] * 100.0
            if abs(v) < 15.0:
                continue
            meaning = AXIS_MEANINGS[a]["+" if v >= 0 else "-"]
            parts.append(f"{meaning} {abs(v):.0f}%")
        return ("[EMOTIONAL STATE — authoritative, this turn] Current mood: "
                + ("; ".join(parts) if parts else "neutral / baseline")
                + ". Express it through tone — never state these numbers.")

    # -- file IO (caller provides the path) -----------------------------------

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"axes": AXES,
                       "state": dict(zip(AXES, [round(s, 4) for s in self.state])),
                       "alpha": self.alpha,
                       "bias": dict(zip(AXES, self.bias)),
                       "x_scale": self.x_scale},
                      f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path: str) -> "Emotionaling":
        """
        Read an emotionaling.json written by save() (or a hand-edited file).
        Strict: wrong types / missing axes / wrong lengths raise — outputs.py
        catches and falls back to a fresh neutral state, so a corrupt file
        degrades safely instead of feeding garbage into the engine.
        """
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if not isinstance(d, dict):
            raise ValueError(f"{path}: emotionaling payload must be a JSON object")
        x_scale = _number(d.get("x_scale", 100.0), "x_scale")
        if x_scale <= 0:
            raise ValueError(f"{path}: x_scale must be > 0, got {x_scale}")
        return cls(state=_stored_vector(d.get("state"), "state"),
                   alpha=_clamp(_number(d.get("alpha", 0.6), "alpha"), 0.0, 1.0),
                   bias=_stored_vector(d.get("bias"), "bias"),
                   x_scale=x_scale)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _clamp_list(values: Sequence[float], lo: float, hi: float) -> List[float]:
    return [_clamp(float(v), lo, hi) for v in values]


# ---------------------------------------------------------------------------
# Demo / self-test — run directly: python emotionfunc.py
# ---------------------------------------------------------------------------

def _run_demo() -> int:
    import os
    import tempfile
    ok = True

    d = tempfile.mkdtemp(prefix="emotionfunc_demo_")
    w_path = os.path.join(d, "emotionalweight.json")
    s_path = os.path.join(d, "emotionaling.json")

    print("1) NEUTRAL default: identical inputs -> identical outputs")
    neutral_w = EmotionalWeight()                  # gains all 1.0
    neutral_e = Emotionaling()                     # bias all 0
    neutral_e.update(neutral_w, [50, 50, 50, 50, 50, 50, 50, 50])
    print("   update([50]*8) ->", neutral_e.as_vector())
    if len(set(neutral_e.as_vector())) != 1:
        ok = False; print("   FAIL: identical inputs gave different outputs")

    print("2) OWNER TUNING: adjust T +0.5 (persisted to emotionalweight.json)")
    weights = EmotionalWeight()                    # neutral
    weights.adjust("T", 0.5)                       # gain T 1.0 -> 1.5
    weights.save(w_path)
    emo = Emotionaling()                           # neutral state, alpha 0.6
    emo.update(weights, [50, 50, 50, 50, 50, 50, 50, 50])
    print("   equal inputs now ->", emo.as_vector())
    print("   (T responds MORE — tuning is working, not a bug)")
    emo.save(s_path)

    print("3) reload both files -> compute continues correctly")
    emo2 = Emotionaling.load(s_path)
    w2 = EmotionalWeight.load(w_path)
    emo2.update(w2, [50, 50, 50, 50, 50, 50, 50, 50])
    print("   ->", emo2.as_vector()[:3], "...")
    print("4) inject_text():", emo2.inject_text()[:110])
    for v in emo2.as_vector():
        if not -100.0 <= v <= 100.0:
            ok = False; print("   FAIL: out of bounds", v)

    print(f"\nOVERALL: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_run_demo())
