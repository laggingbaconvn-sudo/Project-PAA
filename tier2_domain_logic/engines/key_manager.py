# -*- coding: utf-8 -*-
"""
key_manager.py — Secure API Key Manager reading from 'API key/'.

Security rules:
- 'API key/' folder and key files are strictly ignored by Git (.gitignore).
- Line-by-line extraction from keys.txt or api_keys.txt.
- Supports masked viewing for UI/logs, adding/updating keys, and safe deletion.
"""

import os
import re
import threading

from tier3_libraries.security_utils import mask_key as _t3_mask_key

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PRIMARY_KEY_DIR = (
    os.path.join(ROOT_DIR, "tier4_storage", "api_keys")
    if os.path.exists(os.path.join(ROOT_DIR, "tier4_storage", "api_keys"))
    else os.path.join(ROOT_DIR, "API key")
)
PRIMARY_KEY_FILE = os.path.join(PRIMARY_KEY_DIR, "keys.txt")

FALLBACK_KEY_FILES = [
    PRIMARY_KEY_FILE,
    os.path.join(ROOT_DIR, "tier4_storage", "api_keys", "keys.txt"),
    os.path.join(ROOT_DIR, "API key", "keys.txt"),
    os.path.join(PRIMARY_KEY_DIR, "api_keys.txt"),
    os.path.join(ROOT_DIR, "api_keys", "keys.txt"),
    os.path.join(ROOT_DIR, "api_keys.txt"),
]

LOCK = threading.Lock()

# Supported providers
SUPPORTED_PROVIDERS = ("gemini", "openai", "huggingface", "grok", "qwen")

PROVIDER_ALIASES = {
    "gemini": "gemini",
    "google": "gemini",
    "gemini_api_key": "gemini",
    "google_api_key": "gemini",
    "openai": "openai",
    "chatgpt": "openai",
    "openai_api_key": "openai",
    "huggingface": "huggingface",
    "hf": "huggingface",
    "hf_token": "huggingface",
    "huggingface_api_key": "huggingface",
    "grok": "grok",
    "xai": "grok",
    "xai_api_key": "grok",
    "grok_api_key": "grok",
    "qwen": "qwen",
    "dashscope": "qwen",
    "dashscope_api_key": "qwen",
    "qwen_api_key": "qwen",
}


def _normalize_provider_name(name):
    if not name:
        return None
    clean = str(name).strip().lower().strip("\"'")
    return PROVIDER_ALIASES.get(clean)

# Default model identifiers for each provider
DEFAULT_MODELS = {
    "gemini": "gemini-3.5-flash",
    "openai": "gpt-4o-mini",
    "huggingface": "meta-llama/Llama-3.3-70B-Instruct",
    "grok": "grok-beta",
    "qwen": "qwen-plus",
}

# Curated catalog of available models per provider for quick UI selection
PROVIDER_AVAILABLE_MODELS = {
    "gemini": [
        {"id": "gemini-3.5-flash", "name": "Gemini 3.5 Flash", "badge": "Recommended", "desc": "Fast, high quality & stable"},
        {"id": "gemini-3-flash-preview", "name": "Gemini 3.0 Flash Preview", "badge": "High Speed", "desc": "Next-gen preview model"},
        {"id": "gemini-3.5-flash-lite", "name": "Gemini 3.5 Flash-Lite", "badge": "Lite", "desc": "Cost & speed optimized"},
        {"id": "gemini-flash-latest", "name": "Gemini Flash Latest", "badge": "Latest", "desc": "Auto-updated alias"},
        {"id": "gemini-3.8-flash", "name": "Gemini 3.8 Flash", "badge": "Thinking", "desc": "Advanced reasoning capabilities"},
        {"id": "gemini-pro-latest", "name": "Gemini Pro Latest", "badge": "Pro", "desc": "Flagship intelligence"},
    ],
    "openai": [
        {"id": "gpt-4o-mini", "name": "GPT-4o Mini", "badge": "Recommended", "desc": "Fast & intelligent"},
        {"id": "gpt-4o", "name": "GPT-4o", "badge": "Omni", "desc": "OpenAI flagship model"},
        {"id": "o3-mini", "name": "o3-mini", "badge": "Reasoning", "desc": "STEM & complex reasoning"},
    ],
    "huggingface": [
        {"id": "meta-llama/Llama-3.3-70B-Instruct", "name": "Llama 3.3 70B", "badge": "Meta", "desc": "Top open-weight model"},
        {"id": "Qwen/Qwen2.5-72B-Instruct", "name": "Qwen 2.5 72B", "badge": "Qwen", "desc": "High coding & reasoning"},
        {"id": "mistralai/Mistral-Small-24B-Instruct-2501", "name": "Mistral Small 24B", "badge": "Mistral", "desc": "Fast reasoning"},
    ],
    "grok": [
        {"id": "grok-beta", "name": "Grok Beta", "badge": "xAI", "desc": "xAI beta release"},
        {"id": "grok-2-latest", "name": "Grok 2", "badge": "Flagship", "desc": "Latest Grok generation"},
    ],
    "qwen": [
        {"id": "qwen-plus", "name": "Qwen Plus", "badge": "Recommended", "desc": "Balanced speed and quality"},
        {"id": "qwen-turbo", "name": "Qwen Turbo", "badge": "Fast", "desc": "High speed, low latency"},
        {"id": "qwen-max", "name": "Qwen Max", "badge": "Max", "desc": "Deep reasoning flagship"},
    ]
}


def get_available_models(provider=None):
    """Retrieve catalog of available models for a provider or all providers."""
    if provider:
        p = provider.lower()
        if p == "chatgpt": p = "openai"
        elif p == "dashscope": p = "qwen"
        return PROVIDER_AVAILABLE_MODELS.get(p, [])
    return PROVIDER_AVAILABLE_MODELS


def _get_candidate_key_files():
    """Return deduplicated list of candidate key files in priority order."""
    candidates = []
    seen = set()
    for p in [PRIMARY_KEY_FILE] + list(FALLBACK_KEY_FILES):
        if not p:
            continue
        norm = os.path.normcase(os.path.abspath(p))
        if norm not in seen:
            seen.add(norm)
            candidates.append(p)
    return candidates


def _get_existing_key_files():
    """Return all candidate key files that currently exist on disk."""
    return [p for p in _get_candidate_key_files() if os.path.isfile(p)]


def get_key_file_path():
    """Find the path of the active or available API keys file."""
    existing = _get_existing_key_files()
    if existing:
        return existing[0]
    os.makedirs(os.path.dirname(PRIMARY_KEY_FILE) or PRIMARY_KEY_DIR, exist_ok=True)
    return PRIMARY_KEY_FILE


def detect_provider_from_key(key_text):
    """Auto-detect cloud provider based on known API key prefixes."""
    k = str(key_text or "").strip().strip("\"'")
    if k.startswith("AIza") or k.startswith("AQ."):
        return "gemini"
    if k.startswith("xai-"):
        return "grok"
    if k.startswith("hf_"):
        return "huggingface"
    if k.startswith("sk-proj-"):
        return "openai"
    if k.startswith("sk-"):
        # sk- can be OpenAI or Qwen/DashScope; defaults to OpenAI
        return "openai"
    return None


def mask_key(key):
    """Mask key for safe display in UI or console logs (Tier 3 security_utils)."""
    return _t3_mask_key(key)


def _parse_key_line(raw_line):
    """
    Parse a single line from keys.txt into (provider, key_val, model_val).
    Supports:
      - provider:key or provider:key:model
      - provider=key or provider=key:model
      - PROVIDER_API_KEY=key (env-file syntax, quoted or unquoted)
      - standalone API key (auto-detects provider)
    """
    if not raw_line:
        return None, None, None
    line = raw_line.strip()
    if not line or line.startswith("#"):
        return None, None, None

    # Strip inline comments preceded by whitespace
    line = re.split(r"\s+#", line, maxsplit=1)[0].strip()
    if not line:
        return None, None, None

    provider = None
    key_val = None
    model_val = None

    m = re.match(r"^([^:=]+?)\s*([:=])\s*(.+)$", line)
    if m:
        lhs = m.group(1).strip().strip("\"'")
        rhs = m.group(3).strip()
        norm_prov = _normalize_provider_name(lhs)
        if norm_prov:
            provider = norm_prov
            if ":" in rhs:
                k_part, m_part = rhs.split(":", 1)
                key_val = k_part.strip().strip("\"'")
                model_val = m_part.strip().strip("\"'") or None
            else:
                key_val = rhs.strip().strip("\"'")
        else:
            rhs_clean = rhs.split(":", 1)[0].strip().strip("\"'")
            cand_prov = detect_provider_from_key(rhs_clean)
            if cand_prov:
                provider = cand_prov
                key_val = rhs_clean
                if ":" in rhs:
                    model_val = rhs.split(":", 1)[1].strip().strip("\"'") or None
            else:
                unquoted = line.strip("\"'")
                cand_prov = detect_provider_from_key(unquoted)
                if cand_prov:
                    provider = cand_prov
                    key_val = unquoted
    else:
        unquoted = line.strip("\"'")
        cand_prov = detect_provider_from_key(unquoted)
        if cand_prov:
            provider = cand_prov
            key_val = unquoted

    if not provider or not key_val:
        return None, None, None
    return provider, key_val, model_val


def load_api_keys():
    """
    Extract all API keys line-by-line across existing keys text files.
    Merges fallback files (e.g. 'API key/keys.txt') and primary storage
    ('tier4_storage/api_keys/keys.txt') so keys saved in either location
    are always recognized.
    Returns dict: { provider: {"key": "...", "model": "..."}, ... }
    """
    existing_files = _get_existing_key_files()
    keys = {}
    if not existing_files:
        return keys

    # Sort from oldest mtime to newest mtime; if mtimes are equal, primary file wins last
    def _sort_key(idx_and_path):
        idx, path = idx_and_path
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            mtime = 0.0
        return (mtime, -idx)

    ordered_files = [p for _, p in sorted(enumerate(existing_files), key=_sort_key)]

    for key_file in ordered_files:
        with LOCK:
            try:
                with open(key_file, "r", encoding="utf-8", errors="replace") as f:
                    lines = f.readlines()
            except OSError:
                continue

        for raw_line in lines:
            provider, key_val, model_val = _parse_key_line(raw_line)
            if provider and key_val:
                effective_model = model_val or DEFAULT_MODELS.get(provider, "")
                if provider == "gemini":
                    deprecated_gemini_models = (
                        "gemini-2.5-flash", "models/gemini-2.5-flash",
                        "gemini-2.5-pro", "models/gemini-2.5-pro",
                    )
                    if effective_model in deprecated_gemini_models:
                        effective_model = "gemini-3.5-flash"

                keys[provider] = {
                    "key": key_val,
                    "model": effective_model,
                }

    return keys


def get_api_key(provider):
    """Retrieve API key and default model for a specific provider."""
    all_keys = load_api_keys()
    p = _normalize_provider_name(provider) or str(provider or "").lower().strip()
    return all_keys.get(p)


def _write_provider_line_to_file(key_file, p, new_line):
    lines = []
    if os.path.isfile(key_file):
        with LOCK:
            try:
                with open(key_file, "r", encoding="utf-8", errors="replace") as f:
                    lines = f.readlines()
            except OSError:
                lines = []

    updated = False
    new_lines = []
    for l in lines:
        parsed_prov, _, _ = _parse_key_line(l)
        if parsed_prov == p:
            if not updated and new_line is not None:
                new_lines.append(new_line)
                updated = True
        else:
            new_lines.append(l)

    if not updated and new_line is not None:
        if new_lines and not new_lines[-1].endswith("\n"):
            new_lines[-1] += "\n"
        new_lines.append(new_line)

    os.makedirs(os.path.dirname(os.path.abspath(key_file)), exist_ok=True)
    with LOCK:
        with open(key_file, "w", encoding="utf-8") as f:
            f.writelines(new_lines)


def save_api_key(provider, key, model=None):
    """
    Add or update an API key for a provider in the key file (and sync existing fallback files).
    """
    p = _normalize_provider_name(provider)
    if not p or p not in SUPPORTED_PROVIDERS:
        raise ValueError(f"Provider '{provider}' is not supported. Supported: {', '.join(SUPPORTED_PROVIDERS)}")

    new_model = model.strip() if model and model.strip() else None
    if p == "gemini" and new_model in (
        "gemini-2.5-flash", "models/gemini-2.5-flash",
        "gemini-2.5-pro", "models/gemini-2.5-pro",
    ):
        new_model = "gemini-3.5-flash"

    new_line = f"{p}:{key.strip()}"
    if new_model:
        new_line += f":{new_model}"
    new_line += "\n"

    target_files = _get_existing_key_files() or [get_key_file_path()]
    for kf in target_files:
        _write_provider_line_to_file(kf, p, new_line)

    return True


def delete_api_key(provider):
    """
    Remove an API key for a provider from the key file(s).
    """
    p = _normalize_provider_name(provider) or str(provider or "").lower().strip()
    existing_files = _get_existing_key_files()
    if not existing_files:
        return False

    for kf in existing_files:
        _write_provider_line_to_file(kf, p, None)

    return True


def get_masked_keys():
    """
    Return masked summary of all configured keys for the UI status modal.
    """
    all_keys = load_api_keys()
    result = {}
    for p in SUPPORTED_PROVIDERS:
        item = all_keys.get(p)
        if item and item.get("key"):
            result[p] = {
                "configured": True,
                "masked_key": mask_key(item["key"]),
                "model": item.get("model") or DEFAULT_MODELS.get(p, ""),
            }
        else:
            result[p] = {
                "configured": False,
                "masked_key": None,
                "model": DEFAULT_MODELS.get(p, ""),
            }
    return result
