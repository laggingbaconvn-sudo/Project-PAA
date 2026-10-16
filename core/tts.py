# -*- coding: utf-8 -*-
"""
tts.py — local text-to-speech for the Memory Assistant.

Design (mirrors engine.py / outputs.py conventions):
    - Storage-agnostic: the caller passes the voices directory; no hardcoded
      paths beyond the module default (memory-assistant/voices/).
    - Pure stdlib + piper-tts (MIT license, ONNX voice models trained on
      public datasets — no proprietary voicebanks involved).
    - DYNAMIC voice discovery, same philosophy as personality folders: every
      <id>.onnx + <id>.onnx.json pair in the voices folder is a usable voice.
      Dropping a new ONNX voice in = it appears in the picker, no code edit.
      KNOWN_VOICES only adds friendly names + where to download when missing.
    - One process-wide lock: PiperVoice is not thread-safe and the HTTP
      server is threaded. Synthesis is CPU-bound and fast (>=7x realtime
      measured on the target laptop CPU after a ~4s one-time warmup).

Public API:
    list_voices()          -> catalog for the UI picker
    speak(text, voice, speed) -> WAV bytes (complete file, ready to send)
    pick_voice(text)       -> auto voice id by language of the text
    warmup()               -> preload installed voices at server boot
"""
from __future__ import annotations

import io
import json
import logging
import os
import re
import threading
import urllib.request
import wave
from collections import OrderedDict
from typing import Any, Dict, List, Optional

TTS_LOG = logging.getLogger("tts")

# module default (caller may override — keeps the module folder-agnostic)
VOICES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "voices")

# where a MISSING known voice is fetched from (piper-voices release v1.0.0).
# The file suffix (.onnx / .onnx.json) is appended by the caller. Downloading
# happens only here — discovery/warmup never touch the network.
_VOICE_URL = ("https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/"
              "{lang_path}/{voice_id}")

# curated starter catalog: id -> download metadata + display name.
# Female, low/warm registers, free-license datasets.
KNOWN_VOICES: Dict[str, Dict[str, str]] = {
    "vi_VN-vais1000-medium": {
        "name": "Tiếng Việt — nữ trầm (VAIS)",
        "lang": "vi",
        "lang_path": "vi/vi_VN/vais1000/medium",
    },
    "en_US-amy-medium": {
        "name": "English — female, warm (Amy)",
        "lang": "en",
        "lang_path": "en/en_US/amy/medium",
    },
}

_CACHE_MAX = 24   # synthesized WAVs kept in RAM (each a few hundred KB)

_LOCK = threading.Lock()
_VOICES: Dict[str, Any] = {}       # voice_id -> PiperVoice (lazy-loaded)
_CACHE: "OrderedDict[str, bytes]" = OrderedDict()

# Vietnamese detection: diacritics anywhere in the text (same heuristic the
# server's time layer uses — plain ASCII Vietnamese is rare enough to ignore)
_VI_RE = re.compile(
    r"[ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữự"
    r"ýỳỷỹỵ]", re.IGNORECASE)


# --------------------------------------------------------------- discovery

def _config_lang(config_path: str) -> str:
    """Best-effort language tag from a voice's .onnx.json (espeak voice)."""
    try:
        with open(config_path, encoding="utf-8") as f:
            d = json.load(f)
        return str((d.get("espeak") or {}).get("voice")
                   or d.get("inference", {}).get("language") or "?")
    except (OSError, ValueError):
        return "?"


def _discover(voices_dir: str) -> Dict[str, Dict[str, str]]:
    """
    Every <id>.onnx + <id>.onnx.json pair in voices_dir is a voice. Files
    beyond KNOWN_VOICES are honoured too (drop a new ONNX voice in the
    folder = it appears in the picker, no code edit).
    """
    found: Dict[str, Dict[str, str]] = {}
    if os.path.isdir(voices_dir):
        for fn in sorted(os.listdir(voices_dir)):
            if not fn.endswith(".onnx"):
                continue
            vid = fn[:-5]
            if not os.path.isfile(os.path.join(voices_dir, vid + ".onnx.json")):
                continue
            meta = dict(KNOWN_VOICES.get(vid) or {})
            meta.setdefault("name", vid)
            meta.setdefault("lang", _config_lang(os.path.join(voices_dir, vid + ".onnx.json")))
            meta.setdefault("lang_path", "")
            found[vid] = meta
    return found


def _voice_paths(voices_dir: str, voice_id: str) -> Dict[str, str]:
    return {"model": os.path.join(voices_dir, voice_id + ".onnx"),
            "config": os.path.join(voices_dir, voice_id + ".onnx.json")}


# --------------------------------------------------------------- download

def _download(voices_dir: str, voice_id: str) -> bool:
    """Fetch a KNOWN voice once (model + config). Returns True when present."""
    meta = KNOWN_VOICES[voice_id]
    paths = _voice_paths(voices_dir, voice_id)
    os.makedirs(voices_dir, exist_ok=True)
    for key, suffix in (("model", ".onnx"), ("config", ".onnx.json")):
        if os.path.isfile(paths[key]) and os.path.getsize(paths[key]) > 1000:
            continue
        url = _VOICE_URL.format(lang_path=meta["lang_path"], voice_id=voice_id) + suffix
        TTS_LOG.info("downloading voice file: %s", url)
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
            # an error page is tiny — never write it over a good file
            if len(data) < 1000:
                TTS_LOG.warning("voice download looks invalid (%d bytes): %s",
                                len(data), url)
                return False
            with open(paths[key], "wb") as f:
                f.write(data)
        except OSError as e:
            TTS_LOG.warning("voice download failed: %s (%s)", url, e)
            return False
    return True


def _get_voice(voices_dir: str, voice_id: str):
    """Lazy-load + cache a PiperVoice; auto-download KNOWN voices on first use."""
    with _LOCK:
        v = _VOICES.get(voice_id)
        if v is not None:
            return v
        paths = _voice_paths(voices_dir, voice_id)
        installed = (os.path.isfile(paths["model"]) and os.path.isfile(paths["config"])
                     and os.path.getsize(paths["model"]) > 1000)
        if not installed:
            if voice_id not in KNOWN_VOICES:
                raise ValueError("unknown voice: %s" % voice_id)
            if not _download(voices_dir, voice_id):
                raise RuntimeError("voice files unavailable: %s" % voice_id)
        from piper import PiperVoice   # deferred: chat must work without piper
        TTS_LOG.info("loading voice %s ...", voice_id)
        v = PiperVoice.load(paths["model"])
        _VOICES[voice_id] = v
        return v


# --------------------------------------------------------------- public API

def list_voices(voices_dir: str = VOICES_DIR) -> List[Dict[str, Any]]:
    """
    Catalog for the UI: KNOWN voices first (installed or downloadable), then
    any extra voice files discovered in the folder.
    """
    discovered = _discover(voices_dir)
    out = []
    for vid in list(KNOWN_VOICES) + [v for v in discovered if v not in KNOWN_VOICES]:
        meta = discovered.get(vid) or KNOWN_VOICES[vid]
        paths = _voice_paths(voices_dir, vid)
        installed = (os.path.isfile(paths["model"])
                     and os.path.getsize(paths["model"]) > 1000)
        out.append({"id": vid, "name": meta["name"], "lang": meta["lang"],
                    "installed": installed})
    return out


def pick_voice(text: str) -> str:
    """Auto voice selection by the language of the text."""
    return "vi_VN-vais1000-medium" if _VI_RE.search(text) else "en_US-amy-medium"


def speak(text: str, voice: Optional[str] = None, speed: float = 1.0,
          voices_dir: str = VOICES_DIR) -> bytes:
    """
    Synthesize `text` to a complete WAV (22050 Hz mono 16-bit). speed > 1
    reads slower (length_scale), < 1 faster. Results are LRU-cached in RAM
    keyed by (voice, speed, text). Raises on unknown/undownloadable voice —
    the caller decides how to degrade (the UI simply shows a play error).
    """
    vid = voice or pick_voice(text)
    speed = min(2.0, max(0.5, float(speed or 1.0)))
    text = re.sub(r"\s+", " ", str(text)).strip()
    if not text:
        raise ValueError("empty text")

    key = "%s|%s|%s" % (vid, speed, text)
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
            return hit

    v = _get_voice(voices_dir, vid)
    buf = io.BytesIO()
    from piper import SynthesisConfig   # deferred import, same reason as above
    with _LOCK, wave.open(buf, "wb") as wf:
        v.synthesize_wav(text, wf, SynthesisConfig(length_scale=speed))
    audio = buf.getvalue()

    with _LOCK:
        _CACHE[key] = audio
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return audio


def warmup(voices_dir: str = VOICES_DIR) -> None:
    """
    Pre-load + pre-compile every INSTALLED voice so the first click speaks
    instantly (first synthesis per voice costs ~4-10s of ONNX warmup).
    Missing voices are NOT downloaded here — warmup never touches the
    network. Errors are logged, never raised: TTS is optional, chat goes on.
    """
    for vid in _discover(voices_dir):
        try:
            _get_voice(voices_dir, vid)
            speak("Warmup complete.", voice=vid, voices_dir=voices_dir)
            TTS_LOG.info("voice warmed: %s", vid)
        except Exception as e:
            TTS_LOG.warning("warmup skipped for %s: %s", vid, e)
