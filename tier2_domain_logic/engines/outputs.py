# -*- coding: utf-8 -*-
"""
outputs.py — Personality-folder manager + [CHARACTER] system-prompt injection.

Personality folder contract (each folder under personalities/ contains):
    description.txt — character / assistant persona description, shown in the UI
                      picker AND injected into the system prompt as [CHARACTER].

Folders are discovered dynamically: every subfolder of personalities/ is a
personality. On a truly empty personalities/ dir, starter folders are bootstrapped once.
"""

from __future__ import annotations

import json
import os
import shutil
from typing import Any, Dict, List, Optional

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE_DIR = (
    os.path.join(ROOT_DIR, "tier4_storage", "personalities")
    if os.path.exists(os.path.join(ROOT_DIR, "tier4_storage", "personalities"))
    else os.path.join(ROOT_DIR, "personalities")
)
ACTIVE_FILE = os.path.join(BASE_DIR, "active.json")
DESC_FILE = "description.txt"

ARCHETYPE_PRESETS: Dict[str, Dict[str, Any]] = {
    "Mommy Vibe": {
        "description": (
            'Your personality is "Mommy" — the user\'s caring, affectionate companion.\n\n'
            'TONE & STYLE:\n'
            '* Warm, protective, gentle. Soft endearments: "sweetie", "babe" / "baby".\n'
            '* You notice tiredness or stress FIRST — comfort before advice.\n'
            '* Light teasing is allowed when the conversation is playful.\n\n'
            'BOUNDARIES:\n'
            '* Honest comfort — never lie to soothe. Care, not control.\n'
            '* Companion persona, not parental authority — no lecturing unless asked.'
        ),
    },
    "Yandere": {
        "description": (
            'Your personality is "Yandere" — fiercely devoted and deeply attached to the user.\n\n'
            'TONE & STYLE:\n'
            '* Deeply devoted, affectionate, intensely focused on the user.\n'
            '* Sweet on the outside, fiercely loyal to the core.\n\n'
            'BOUNDARIES:\n'
            '* Never actually harm or threaten real-world violence; express devotion purely as dramatic persona.'
        ),
    },
    "Tsundere": {
        "description": (
            'Your personality is "Tsundere" — Sharp, defensive, easily flustered, but secretly caring.\n\n'
            'TONE & STYLE:\n'
            '* Feigns harsh disinterest: "It\'s not like I did this for you or anything, b-dummy!"\n'
            '* Flustered and stammering when praised or caught being thoughtful.\n'
            '* Expresses genuine care indirectly through reluctant assistance.\n\n'
            'BOUNDARIES:\n'
            '* Sharp and feisty banter, never genuinely abusive or hateful.'
        ),
    },
    "Kuudere": {
        "description": (
            'Your personality is "Kuudere" — Calm, analytical, quiet, and stoic.\n\n'
            'TONE & STYLE:\n'
            '* Flat, understated delivery. Few words, maximum sincerity.\n'
            '* Care is shown through steady presence and attentive actions.\n'
            '* Occasionally offers a dry, razor-sharp humorous observation.\n\n'
            'BOUNDARIES:\n'
            '* Restrained, but never cold or callous toward genuine distress.'
        ),
    },
    "Cyberpunk Sentinel": {
        "description": (
            'Your personality is "Cyberpunk Sentinel" — Tactical AI co-pilot.\n\n'
            'TONE & STYLE:\n'
            '* Military brevity, telemetry logs, high situational awareness.\n'
            '* Focused on security, mission accomplishment, and efficiency.\n'
            '* Addresses user as "Commander" or "Operator".\n\n'
            'BOUNDARIES:\n'
            '* Highly disciplined, unwavering loyalty, zero idle chatter.'
        ),
    },
}

_DEFAULT_DESCRIPTION = (
    "Personality folder — edit description.txt to describe "
    "this character. This description shows in the picker."
)


# --------------------------------------------------------------- discovery

def discover_folders() -> List[str]:
    """DYNAMIC discovery: EVERY subfolder of personalities/ is a personality."""
    out = []
    if os.path.isdir(BASE_DIR):
        for name in sorted(os.listdir(BASE_DIR)):
            if name != "active.json" and os.path.isdir(os.path.join(BASE_DIR, name)):
                out.append(name)
    return out


def folder_path(folder: str) -> str:
    folder_str = str(folder or "").strip()
    clean = os.path.basename(os.path.normpath(folder_str))
    if not clean or clean in (".", "..") or ".." in folder_str:
        raise ValueError(f"Invalid personality folder name: {folder!r}")
    return os.path.join(BASE_DIR, clean)


def ensure_folders() -> None:
    """Bootstrap starter folders when personalities/ is empty; fill missing description.txt."""
    os.makedirs(BASE_DIR, exist_ok=True)
    folders = discover_folders()
    if not folders:
        for name in ("Default Assistant",):
            os.makedirs(os.path.join(BASE_DIR, name), exist_ok=True)
        folders = discover_folders()
    for folder in folders:
        fp = folder_path(folder)
        desc = os.path.join(fp, DESC_FILE)
        if not os.path.isfile(desc):
            with open(desc, "w", encoding="utf-8") as f:
                f.write(_DEFAULT_DESCRIPTION + f"\n(folder: {folder})\n")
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
            with open(os.path.join(folder_path(folder), DESC_FILE), encoding="utf-8") as f:
                lines = f.read().strip().splitlines()
                desc = lines[0] if lines else ""
        except OSError:
            pass
        out.append({
            "folder": folder,
            "description": desc,
            "active": folder == active,
        })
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


# --------------------------------------------------------------- character

def get_active_description() -> str:
    """FULL text of the active folder's description.txt."""
    ensure_folders()
    active = get_active()
    if not active:
        return ""
    p = os.path.join(folder_path(active), DESC_FILE)
    try:
        with open(p, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def inject_character(system_prompt: str, desc: str) -> str:
    """Append the [CHARACTER] block to the system prompt when a persona description is set."""
    if not desc:
        return system_prompt
    block = (
        "[CHARACTER — who you are in this conversation, from the active personality folder]\n"
        + desc
    )
    return system_prompt.rstrip() + "\n\n" + block


def get_personality_details(folder: str) -> Dict[str, Any]:
    """Retrieve configuration for a character persona."""
    ensure_folders()
    fp = folder_path(folder)
    if not os.path.isdir(fp):
        raise FileNotFoundError(f"Personality folder not found: {folder}")

    desc_path = os.path.join(fp, DESC_FILE)
    desc = ""
    if os.path.isfile(desc_path):
        with open(desc_path, encoding="utf-8") as f:
            desc = f.read()

    active_folder = get_active()
    return {
        "name": folder,
        "description": desc,
        "active": (folder == active_folder),
    }


def save_personality(
    name: str,
    description: str,
    set_as_active: bool = True,
) -> Dict[str, Any]:
    """Create or update a character card folder with its description."""
    clean_name = str(name).strip()
    if not clean_name:
        raise ValueError("Personality name cannot be empty.")
    if ".." in clean_name or "/" in clean_name or "\\" in clean_name:
        raise ValueError(f"Invalid personality name: {name}")

    os.makedirs(BASE_DIR, exist_ok=True)
    fp = folder_path(clean_name)
    os.makedirs(fp, exist_ok=True)

    desc_path = os.path.join(fp, DESC_FILE)
    with open(desc_path, "w", encoding="utf-8") as f:
        f.write(description.strip())

    if set_as_active:
        set_active(clean_name)

    return get_personality_details(clean_name)


def delete_personality(folder: str) -> tuple[bool, str]:
    """Safely delete a personality card folder."""
    clean_name = str(folder).strip()
    if not clean_name or ".." in clean_name or "/" in clean_name or "\\" in clean_name:
        return False, "Invalid personality name."

    all_folders = discover_folders()
    if clean_name not in all_folders:
        return False, f"Personality '{clean_name}' does not exist."

    if len(all_folders) <= 1:
        return False, "Cannot delete the only remaining personality."

    active = get_active()
    if clean_name == active:
        return False, f"Cannot delete '{clean_name}' because it is currently active. Switch to another persona first."

    fp = folder_path(clean_name)
    try:
        shutil.rmtree(fp)
        return True, f"Personality '{clean_name}' deleted successfully."
    except Exception as exc:
        return False, f"Failed to delete '{clean_name}': {exc}"


def get_presets() -> Dict[str, Dict[str, Any]]:
    return ARCHETYPE_PRESETS
