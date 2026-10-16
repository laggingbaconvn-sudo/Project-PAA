# -*- coding: utf-8 -*-
"""
outputs.py — personality-folder manager + system-prompt slot injection.

This file sits OUTSIDE the personality folders. It knows:
    - where the personality folders live (personalities/)
    - which folder is ACTIVE (active.json)
    - how to turn the active folder's emotion state into ONE line and
      insert it into the system prompt at a STABLE slot — overwriting
      whatever that slot contained on the previous turn (never appending
      a second copy).

Personality folder contract (each folder contains):
    description.txt        — character description, shown in the picker AND
                             injected into the system prompt as [CHARACTER]
    emotionalweight.json   — weights (owner tuning happens here)
    emotionaling.json      — computation state (E_t vector + constants)

FOLDERS ARE DISCOVERED DYNAMICALLY: every subfolder of personalities/ is a
personality. The owner creates/renames/deletes folders freely — no code
edit needed. On a truly empty personalities/ dir, 3 starter folders are
bootstrapped once.

All emotion math is delegated to emotionfunc.py — this file only routes.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence

from core.emotionfunc import EmotionalWeight, Emotionaling

BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "personalities")
ACTIVE_FILE = os.path.join(BASE_DIR, "active.json")

WEIGHT_FILE = "emotionalweight.json"
STATE_FILE = "emotionaling.json"
DESC_FILE = "description.txt"

# Canonical emotion form — FIXED order and names; the model re-outputs
# this shape in the emotion_line field; outputs.py parses -> normalizes
# -> overwrites the system-prompt slot.
# Owner format: plain integers (may be negative for negative feelings),
# NO % sign, trailing " ;":
#   Mood: 0 ; Trust: 0 ; Calm: 0 ; Dom: 0 ; Tease: 0 ; Possess: 0 ; Energy: 0 ; Guilt: 0 ;
FORM_NAMES = ["Mood", "Trust", "Calm", "Dom", "Tease", "Possess", "Energy", "Guilt"]
_N = len(FORM_NAMES)   # the form regex has one group per axis, in this order

_EMOTION_LINE_RE = re.compile(
    r"^\s*Mood:\s*(-?\d+)\s*%?\s*;\s*Trust:\s*(-?\d+)\s*%?\s*;\s*Calm:\s*(-?\d+)\s*%?\s*;\s*"
    r"Dom:\s*(-?\d+)\s*%?\s*;\s*Tease:\s*(-?\d+)\s*%?\s*;\s*Possess:\s*(-?\d+)\s*%?\s*;\s*"
    r"Energy:\s*(-?\d+)\s*%?\s*;\s*Guilt:\s*(-?\d+)\s*%?\s*;\s*$",
    re.MULTILINE)

# slot inside the system prompt: the old marker line OR the bare form line
# (with or without % — both eras supported)
_SLOT_RE = re.compile(
    r"^(?:\[EMOTIONAL STATE[^\n]*|Mood:\s*-?\d+\s*%?\s*;[^\n]*Guilt:\s*-?\d+\s*%?\s*;?\s*)$",
    re.MULTILINE)


def _last_slot_span(prompt: str):
    """(start, end) of the LAST slot-shaped line — the real emotion slot sits
    at the prompt's end, so last-match semantics are immune to a description
    that happens to contain a slot-looking line."""
    matches = list(_SLOT_RE.finditer(prompt))
    return (matches[-1].start(), matches[-1].end()) if matches else None

_DEFAULT_DESCRIPTION = ("Personality folder — edit description.txt to describe "
                        "this character. This description shows in the picker.")


# --------------------------------------------------------------- discovery

def discover_folders() -> List[str]:
    """DYNAMIC discovery: EVERY subfolder of personalities/ is a personality.
    The owner creates/renames/deletes folders freely — no code edit needed.
    active.json is not a personality."""
    out = []
    if os.path.isdir(BASE_DIR):
        for name in sorted(os.listdir(BASE_DIR)):
            if name != "active.json" and os.path.isdir(os.path.join(BASE_DIR, name)):
                out.append(name)
    return out


def folder_path(folder: str) -> str:
    return os.path.join(BASE_DIR, folder)


def ensure_folders() -> None:
    """First run only: bootstrap 3 starter folders when personalities/ is
    EMPTY. Otherwise respect what the owner created — only fill in missing
    pipeline files (weights/state/description), never delete or rename."""
    os.makedirs(BASE_DIR, exist_ok=True)
    folders = discover_folders()
    if not folders:
        for name in ("New Folder (1)", "New Folder (2)", "New Folder (3)"):
            os.makedirs(os.path.join(BASE_DIR, name), exist_ok=True)
        folders = discover_folders()
    for folder in folders:
        fp = folder_path(folder)
        desc = os.path.join(fp, DESC_FILE)
        if not os.path.isfile(desc):
            with open(desc, "w", encoding="utf-8") as f:
                f.write(_DEFAULT_DESCRIPTION + f"\n(folder: {folder})\n")
        w = os.path.join(fp, WEIGHT_FILE)
        if not os.path.isfile(w):
            EmotionalWeight().save(w)
        st = os.path.join(fp, STATE_FILE)
        if not os.path.isfile(st):
            Emotionaling().save(st)
    if not os.path.isfile(ACTIVE_FILE):
        with open(ACTIVE_FILE, "w", encoding="utf-8") as f:
            json.dump({"folder": folders[0]}, f)


# --------------------------------------------------------------- selection

def list_personalities() -> List[Dict[str, Any]]:
    """[{folder, description, active}] — for the UI picker."""
    ensure_folders()
    active = get_active()
    out = []
    for folder in discover_folders():
        desc = ""
        try:
            with open(os.path.join(folder_path(folder), DESC_FILE),
                      encoding="utf-8") as f:
                desc = f.read().strip().splitlines()[0] if f else ""
        except OSError:
            pass
        out.append({"folder": folder, "description": desc,
                    "active": folder == active})
    return out


def set_active(folder: str) -> bool:
    if folder not in discover_folders():
        return False
    ensure_folders()
    with open(ACTIVE_FILE, "w", encoding="utf-8") as f:
        json.dump({"folder": folder}, f)
    return True


def get_active() -> str:
    found = discover_folders()
    if not found:
        return ""
    try:
        with open(ACTIVE_FILE, encoding="utf-8") as f:
            folder = json.load(f).get("folder", "")
        return folder if folder in found else found[0]
    except (OSError, ValueError):
        return found[0]


def paths_for(folder: Optional[str] = None) -> Dict[str, str]:
    folder = folder or get_active()
    fp = folder_path(folder)
    return {"weight": os.path.join(fp, WEIGHT_FILE),
            "state": os.path.join(fp, STATE_FILE)}


# --------------------------------------------------------------- character

def get_active_description() -> str:
    """FULL text of the active folder's description.txt — this is the
    character card content that gets injected into the system prompt so
    the AI knows WHO it is playing."""
    ensure_folders()
    p = os.path.join(folder_path(get_active()), DESC_FILE)
    try:
        with open(p, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def inject_character(system_prompt: str, desc: str) -> str:
    """
    Insert the [CHARACTER] block immediately BEFORE the emotion form line,
    so the form stays the last line of the prompt (owner's design). If the
    form line is absent, append the block at the end.
    """
    if not desc:
        return system_prompt
    block = ("[CHARACTER — who you are in this conversation, from the active "
             "personality folder]\n" + desc)
    span = _last_slot_span(system_prompt)
    if span:
        return system_prompt[:span[0]] + block + "\n" + system_prompt[span[0]:]
    return system_prompt.rstrip() + "\n\n" + block


# --------------------------------------------------------------- emotion math

def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def format_emotion_line(pct: Sequence[float]) -> str:
    """Render the owner's canonical form line (integers, may be negative for
    negative feelings, NO % sign, trailing ' ;'):
    Mood: -40 ; Trust: 30 ; ... ; Guilt: 0 ;"""
    vals = [_clamp(float(v), -100.0, 100.0) for v in pct]
    body = " ; ".join(f"{n}: {round(v)}" for n, v in zip(FORM_NAMES, vals))
    return body + " ;"


def _load_state(p) -> Emotionaling:
    try:
        return Emotionaling.load(p["state"])
    except (OSError, ValueError, TypeError):
        return Emotionaling()


def _load_weights(p) -> EmotionalWeight:
    try:
        return EmotionalWeight.load(p["weight"])
    except (OSError, ValueError):
        return EmotionalWeight()


def build_emotion_line() -> str:
    """READ-ONLY: render the ACTIVE folder's current state as the form line.
    No tick, no save — state only changes via parse_model_emotion / the
    model's emotion_line field."""
    ensure_folders()
    emo = _load_state(paths_for())
    return format_emotion_line(emo.as_vector())


def parse_model_emotion(line) -> Optional[str]:
    """
    Parse the model's emotion output (the `emotion_line` field):
      - dict (grammar-produced): {Mood/Trust/...: int -100..100} -> feed
      - string: find the form line inside the text (legacy fallback)
    Clamp + feed the ACTIVE folder's state (save) + return the canonical
    formatted line. Garbage/unparseable -> None (state holds — never update
    from noise).
    """
    if not line:
        return None

    if isinstance(line, Mapping):
        vals_by_name = {}
        for name in FORM_NAMES:
            v = line.get(name)
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                return None
            vals_by_name[name] = _clamp(v, -100, 100)
        ensure_folders()
        p = paths_for()
        emo = _load_state(p)
        weights = _load_weights(p)
        emo.update(weights, [vals_by_name[n] for n in FORM_NAMES])
        emo.save(p["state"])
        return format_emotion_line(emo.as_vector())

    m = _EMOTION_LINE_RE.search(str(line))
    if not m:
        return None
    raw = [_clamp(int(m.group(i)), -100, 100) for i in range(1, _N + 1)]

    ensure_folders()
    p = paths_for()
    emo = _load_state(p)
    weights = _load_weights(p)
    emo.update(weights, raw)   # raw is -100..100 (x_scale = 100)
    emo.save(p["state"])
    return format_emotion_line(emo.as_vector())


def extract_and_feed(text: str) -> tuple:
    """
    Legacy fallback: find the LAST form line embedded in the reply text,
    strip it from the user-visible text, feed the values, and return
    (cleaned_text, canonical_line or None).
    """
    matches = list(_EMOTION_LINE_RE.finditer(text))
    if not matches:
        return text, None
    m = matches[-1]
    raw = [_clamp(int(m.group(i)), -100, 100) for i in range(1, _N + 1)]
    clean = (text[:m.start()] + text[m.end():]).strip()

    ensure_folders()
    p = paths_for()
    emo = _load_state(p)
    weights = _load_weights(p)
    emo.update(weights, raw)   # raw is -100..100 (x_scale = 100)
    emo.save(p["state"])

    line = format_emotion_line(emo.as_vector())
    values = dict(zip(FORM_NAMES, emo.as_vector()))
    clean = re.sub(r"\n{3,}", "\n\n", clean).strip()   # squeeze extra blank lines
    return clean, {"line": line, "values": values}


def inject_into_system_prompt(system_prompt: str, line: str) -> str:
    """
    Insert `line` into the STABLE emotion slot (the LAST slot-shaped line):
    overwrite the previous emotion line if present, otherwise append at the
    end. Never two copies.
    """
    span = _last_slot_span(system_prompt)
    if span:
        return system_prompt[:span[0]] + line + system_prompt[span[1]:]
    return system_prompt.rstrip() + "\n\n" + line
