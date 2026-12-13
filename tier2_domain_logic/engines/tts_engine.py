# -*- coding: utf-8 -*-
"""
tts.py — Multi-Engine Text-To-Speech for Project PAA (Edge Neural + Piper ONNX Fallback)

ĐẶC TẢ TÍNH NĂNG:
1. GIỌNG NỮ TRẺ TRUNG (~18 TUỔI), TỰ NHIÊN, KHÔNG KHỰNG (EDGE NEURAL):
   - Tiếng Việt: `vi-VN-HoaiMyNeural` (Hoài My: giọng nữ 18-20 tuổi, biểu cảm cao, trong sáng, mượt mà).
   - Tiếng Anh: `en-US-AvaNeural` (Ava: giọng nữ trẻ 18-20 tuổi, sinh động, chuẩn âm học).
   - Dự phòng thiếu nữ: `en-US-AnaNeural` (Ana: giọng nữ thanh xuân ~16-18 tuổi).
2. HỆ THỐNG DỰ PHÒNG OFFLINE NỘI BỘ (PIPER LOCAL ONNX):
   - Tự động fallback sang mô hình Piper ONNX nếu mất mạng Internet hoặc lỗi đường truyền.
   - Piper: `vi_VN-vais1000-medium` (Tiếng Việt offline) & `en_US-amy-medium` (English offline).
3. ĐIỀU PHỐI ĐA NGÔN NGỮ TỰ ĐỘNG (pick_voice):
   - Tự động nhận diện tiếng Việt/Anh để gán đúng giọng nữ phù hợp.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import re
import threading
import urllib.request
import wave
from collections import OrderedDict
TTS_LOG = logging.getLogger("tts")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VOICES_DIR = (
    os.path.join(ROOT_DIR, "tier4_storage", "voices")
    if os.path.exists(os.path.join(ROOT_DIR, "tier4_storage", "voices"))
    else os.path.join(ROOT_DIR, "voices")
)

_VOICE_URL = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/"
    "{lang_path}/{voice_id}"
)

# Danh mục giọng Edge Neural cao cấp (Đặc biệt: Hoài My ~18 tuổi cực mượt)
EDGE_NEURAL_VOICES: Dict[str, Dict[str, str]] = {
    "vi-VN-HoaiMyNeural": {
        "name": "Tiếng Việt — Nữ trẻ ~18 tuổi (Hoài My, siêu mượt, không khựng)",
        "lang": "vi",
        "engine": "edge_neural",
    },
    "en-US-AvaNeural": {
        "name": "English — Female youth ~18-20 (Ava, natural & expressive)",
        "lang": "en",
        "engine": "edge_neural",
    },
    "en-US-AnaNeural": {
        "name": "English — Female teen ~16-18 (Ana, cheerful & lively)",
        "lang": "en",
        "engine": "edge_neural",
    },
}

# Danh mục giọng Piper ONNX Local Offline
KNOWN_PIPER_VOICES: Dict[str, Dict[str, str]] = {
    "vi_VN-vais1000-medium": {
        "name": "Tiếng Việt — Nữ trầm VAIS (Offline ONNX)",
        "lang": "vi",
        "lang_path": "vi/vi_VN/vais1000/medium",
        "engine": "piper_local",
    },
    "en_US-amy-medium": {
        "name": "English — Female warm Amy (Offline ONNX)",
        "lang": "en",
        "lang_path": "en/en_US/amy/medium",
        "engine": "piper_local",
    },
}

# Hợp nhất danh mục tra cứu
KNOWN_VOICES: Dict[str, Dict[str, str]] = {**EDGE_NEURAL_VOICES, **KNOWN_PIPER_VOICES}

_CACHE_MAX = 32
_LOCK = threading.Lock()
_VOICES: Dict[str, Any] = {}
_CACHE: "OrderedDict[str, bytes]" = OrderedDict()

# Nhận diện tiếng Việt qua ký tự dấu
_VI_RE = re.compile(
    r"[ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữự"
    r"ýỳỷỹỵ]",
    re.IGNORECASE,
)


# -----------------------------------------------------------------------------
# 1. DISCOVERY & PIPER LOCAL VOICE MANAGEMENT
# -----------------------------------------------------------------------------

def _config_lang(config_path: str) -> str:
    """Đọc mã ngôn ngữ từ file .onnx.json."""
    try:
        with open(config_path, encoding="utf-8") as f:
            d = json.load(f)
        return str((d.get("espeak") or {}).get("voice") or d.get("inference", {}).get("language") or "?")
    except (OSError, ValueError):
        return "?"


def _discover(voices_dir: str) -> Dict[str, Dict[str, str]]:
    """Quét các cặp file <id>.onnx + <id>.onnx.json trong thư mục voices."""
    found: Dict[str, Dict[str, str]] = {}
    if os.path.isdir(voices_dir):
        for fn in sorted(os.listdir(voices_dir)):
            if not fn.endswith(".onnx"):
                continue
            vid = fn[:-5]
            if not os.path.isfile(os.path.join(voices_dir, vid + ".onnx.json")):
                continue
            meta = dict(KNOWN_PIPER_VOICES.get(vid) or {})
            meta.setdefault("name", vid)
            meta.setdefault("lang", _config_lang(os.path.join(voices_dir, vid + ".onnx.json")))
            meta.setdefault("lang_path", "")
            meta.setdefault("engine", "piper_local")
            found[vid] = meta
    return found


def _voice_paths(voices_dir: str, voice_id: str) -> Dict[str, str]:
    return {
        "model": os.path.join(voices_dir, voice_id + ".onnx"),
        "config": os.path.join(voices_dir, voice_id + ".onnx.json"),
    }


def _download_piper(voices_dir: str, voice_id: str) -> bool:
    """Tải file Piper ONNX nếu thiếu."""
    if voice_id not in KNOWN_PIPER_VOICES:
        return False
    meta = KNOWN_PIPER_VOICES[voice_id]
    paths = _voice_paths(voices_dir, voice_id)
    os.makedirs(voices_dir, exist_ok=True)
    for key, suffix in (("model", ".onnx"), ("config", ".onnx.json")):
        if os.path.isfile(paths[key]) and os.path.getsize(paths[key]) > 1000:
            continue
        url = _VOICE_URL.format(lang_path=meta["lang_path"], voice_id=voice_id) + suffix
        TTS_LOG.info("Downloading Piper voice file: %s", url)
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
            if len(data) < 1000:
                return False
            with open(paths[key], "wb") as f:
                f.write(data)
        except OSError as e:
            TTS_LOG.warning("Piper voice download failed: %s (%s)", url, e)
            return False
    return True


def _get_piper_voice(voices_dir: str, voice_id: str):
    """Nạp và lưu cache PiperVoice."""
    with _LOCK:
        v = _VOICES.get(voice_id)
        if v is not None:
            return v
        paths = _voice_paths(voices_dir, voice_id)
        installed = (
            os.path.isfile(paths["model"])
            and os.path.isfile(paths["config"])
            and os.path.getsize(paths["model"]) > 1000
        )
        if not installed:
            if voice_id not in KNOWN_PIPER_VOICES:
                raise ValueError(f"Unknown piper voice: {voice_id}")
            if not _download_piper(voices_dir, voice_id):
                raise RuntimeError(f"Piper voice files unavailable: {voice_id}")
        from piper import PiperVoice

        TTS_LOG.info("Loading Piper voice %s ...", voice_id)
        v = PiperVoice.load(paths["model"])
        _VOICES[voice_id] = v
        return v


# -----------------------------------------------------------------------------
# 2. EDGE NEURAL HIGH-FIDELITY SYNTHESIS
# -----------------------------------------------------------------------------

def _synthesize_edge_neural(text: str, voice_id: str, speed: float = 1.0) -> bytes:
    """Tổng hợp giọng nói mượt mà chuẩn Azure / Edge Neural (~18 tuổi, không khựng)."""
    import edge_tts

    # Chuyển đổi tốc độ từ hệ số multiplier sang định dạng rate (+/-%)
    rate_percent = int(round((speed - 1.0) * 100))
    rate_str = f"{rate_percent:+d}%"

    async def _async_generate() -> bytes:
        comm = edge_tts.Communicate(text, voice=voice_id, rate=rate_str)
        chunks = []
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                chunks.append(chunk["data"])
        return b"".join(chunks)

    try:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(lambda: asyncio.run(_async_generate())).result(timeout=15)
        else:
            return asyncio.run(_async_generate())
    except Exception as e:
        TTS_LOG.warning("Edge neural synthesis failed for %s (%s). Falling back to local Piper ONNX.", voice_id, e)
        fallback_vid = "vi_VN-vais1000-medium" if "vi" in voice_id else "en_US-amy-medium"
        return _synthesize_piper(text, fallback_vid, speed=speed)


def _synthesize_piper(text: str, voice_id: str, speed: float = 1.0, voices_dir: str = VOICES_DIR) -> bytes:
    """Tổng hợp giọng nói cục bộ bằng Piper ONNX."""
    from piper import SynthesisConfig

    v = _get_piper_voice(voices_dir, voice_id)
    clamped_speed = max(0.5, min(2.0, float(speed or 1.0)))
    # In Piper ONNX, length_scale is phoneme duration (inverse of playback speed)
    length_scale = round(1.0 / clamped_speed, 3)
    buf = io.BytesIO()
    with _LOCK, wave.open(buf, "wb") as wf:
        v.synthesize_wav(text, wf, SynthesisConfig(length_scale=length_scale))
    return buf.getvalue()


# -----------------------------------------------------------------------------
# 3. PUBLIC API
# -----------------------------------------------------------------------------

def list_voices(voices_dir: str = VOICES_DIR) -> List[Dict[str, Any]]:
    """Trả về danh mục giọng nói cho giao diện UI picker."""
    discovered = _discover(voices_dir)
    out: List[Dict[str, Any]] = []

    # 1. Các giọng Edge Neural cao cấp (Ưu tiên Hoài My ~18 tuổi)
    for vid, meta in EDGE_NEURAL_VOICES.items():
        out.append({
            "id": vid,
            "name": meta["name"],
            "lang": meta["lang"],
            "engine": "edge_neural",
            "installed": True,  # Trực tuyến sẵn sàng ngay
            "recommended": True if vid == "vi-VN-HoaiMyNeural" else False,
        })

    # 2. Các giọng Piper ONNX Local
    for vid in list(KNOWN_PIPER_VOICES) + [v for v in discovered if v not in KNOWN_PIPER_VOICES and v not in EDGE_NEURAL_VOICES]:
        meta = discovered.get(vid) or KNOWN_PIPER_VOICES.get(vid) or {}
        paths = _voice_paths(voices_dir, vid)
        installed = os.path.isfile(paths["model"]) and os.path.getsize(paths["model"]) > 1000
        out.append({
            "id": vid,
            "name": meta.get("name", vid),
            "lang": meta.get("lang", "?"),
            "engine": "piper_local",
            "installed": installed,
            "recommended": False,
        })

    return out


def pick_voice(text: str) -> str:
    """
    Tự động chọn giọng nói phù hợp nhất:
    - Tiếng Việt: `vi-VN-HoaiMyNeural` (Nữ trẻ ~18 tuổi, truyền cảm, mượt mà, không khựng).
    - Tiếng Anh: `en-US-AvaNeural` (Nữ trẻ ~18-20 tuổi, tự nhiên, sinh động).
    """
    if _VI_RE.search(text):
        return "vi-VN-HoaiMyNeural"
    return "en-US-AvaNeural"


def speak(
    text: str,
    voice: Optional[str] = None,
    speed: float = 1.0,
    voices_dir: str = VOICES_DIR,
) -> bytes:
    """
    Chuyển văn bản thành âm thanh (Bytes audio).
    Tự động chọn Edge Neural nếu là giọng Neural, hoặc Piper ONNX nếu là offline.
    Có bộ nhớ đệm LRU Cache tránh tổng hợp lại câu lặp.
    """
    vid = voice or pick_voice(text)
    speed = min(2.0, max(0.5, float(speed or 1.0)))
    clean_text = re.sub(r"\s+", " ", str(text)).strip()
    if not clean_text:
        raise ValueError("empty text")

    key = f"{vid}|{speed}|{clean_text}"
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
            return hit

    # Phân luồng theo Engine
    if vid in EDGE_NEURAL_VOICES or vid.startswith("vi-VN-") or vid.startswith("en-US-"):
        audio = _synthesize_edge_neural(clean_text, vid, speed=speed)
    else:
        audio = _synthesize_piper(clean_text, vid, speed=speed, voices_dir=voices_dir)

    with _LOCK:
        _CACHE[key] = audio
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)

    return audio


def warmup(voices_dir: str = VOICES_DIR) -> None:
    """Khởi động trước các giọng nói Piper cục bộ."""
    for vid in _discover(voices_dir):
        try:
            _get_piper_voice(voices_dir, vid)
            speak("Warmup complete.", voice=vid, voices_dir=voices_dir)
            TTS_LOG.info("Voice warmed: %s", vid)
        except Exception as e:
            TTS_LOG.warning("Warmup skipped for %s: %s", vid, e)
