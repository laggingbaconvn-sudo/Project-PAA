# -*- coding: utf-8 -*-
"""
server.py — MAIN ENTRY POINT of the Personal AI Assistant.

WHAT THIS FILE REPRESENTS
    The HTTP glue between three worlds. Everything else is a module:

        [Browser UI (web/index.html)]
              │  /api/chat/stream, /api/personalities, ...
              ▼
        [THIS SERVER  127.0.0.1:8787]
              │                          │
              │ /v1/chat/completions     │ /capture, /recall, /session/end
              ▼ (passthrough: the       ▼
        [llama-server engine]      [TDAI memory-core  127.0.0.1:8420]
         = the AI brain,            = long-term memory (SQLite, L0→L1
          spawned by core/engine.py  extraction, BM25 recall) — the gateway
          on a random port           uses THIS server's /v1 passthrough as
                                     its own memory-processing LLM

    Other subsystems reachable from here:
        core/browser_channel.py → TrustedClock (web-synced time)
        core/outputs.py         → personality folders + [CHARACTER] block injected
                                  into the system prompt every turn
        data/                   → runtime state (clock, logs)

FILE MAP (in order):
    1. Constants + MS_RESPONSE_FORMAT   grammar schema the model must obey
       (user_response)
    2. TDAI memory-core client          capture / recall / session-end /
                                        list / delete — fire-and-forget:
                                        memory failures NEVER break chat
    3. Globals                          ENGINE, CLOCK, STATE (history,
                                        turn counter, private mode), LOCK
    4. Helpers                          model scanning, parse_user_response,
                                        ReplyStreamExtractor (incremental
                                        JSON string streamer), dump_parse_failure
    5. build_system_prompt              assembles: ms_prompt.txt + temporal
                                        block + slash protocol + character block
    6. Time layer                       TIME_QUESTION_RE, timed_user_text
                                        ([HH:MM] stamps), enforce_time_answer
                                        (deterministic time answers)
    7. Chat pipelines                   do_chat (blocking) and stream_chat
                                        (SSE): recall → generate → parse
                                        (1 retry) → slash/route loop → time enforce
                                        → capture → history
    8. HTTP Handler                     GET /, /api/status|time|models|
                                        memories|manage|personalities
                                        POST /api/chat|chat/stream|reset|
                                        personality|memories/delete|
                                        shutdown + /v1/chat/completions
                                        passthrough for the gateway
    9. main()                           clock start, orphan-engine cleanup,
                                        model pick (largest GGUF in models/),
                                        engine spawn, KV warmup, browser open

How to run:  python server.py  (or double-click run.bat) → http://127.0.0.1:8787
"""
import atexit
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    from tier2_domain_logic.engines.browser_channel import TrustedClock, browser_channel, extract_search_command
    from tier2_domain_logic.engines.engine import Engine, free_port
    from tier2_domain_logic.engines.engine_manager import EngineManager, is_chat_dir, is_chat_model_file
    from tier2_domain_logic.engines.key_manager import (
        load_api_keys, get_api_key, save_api_key, delete_api_key,
        get_masked_keys, SUPPORTED_PROVIDERS, DEFAULT_MODELS, PROVIDER_AVAILABLE_MODELS
    )
    from tier2_domain_logic.engines import outputs  # personality folders + character prompt injection (outputs.py)
    from tier2_domain_logic.engines import tts_engine as tts  # local text-to-speech (Piper)
except ImportError:
    from core.browser_channel import TrustedClock, browser_channel, extract_search_command
    from core.engine import Engine, free_port
    from core.engine_manager import EngineManager, is_chat_dir, is_chat_model_file
    from core.key_manager import (
        load_api_keys, get_api_key, save_api_key, delete_api_key,
        get_masked_keys, SUPPORTED_PROVIDERS, DEFAULT_MODELS, PROVIDER_AVAILABLE_MODELS
    )
    from core import outputs
    from core import tts

from tier2_domain_logic.chat import CallerRole, ChatSlashEngine
from tier3_libraries.io_utils import atomic_write_json, safe_read_json, ensure_dir
from tier3_libraries.logging_utils import get_logger

# ---------------------------------------------------------------- CONSTANTS + RESPONSE GRAMMAR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = (
    os.path.join(ROOT, "tier4_storage", "data")
    if os.path.exists(os.path.join(ROOT, "tier4_storage", "data"))
    else os.path.join(ROOT, "data")
)
os.makedirs(DATA_DIR, exist_ok=True)
WEB_DIR = (
    os.path.join(ROOT, "tier4_storage", "web")
    if os.path.exists(os.path.join(ROOT, "tier4_storage", "web"))
    else os.path.join(ROOT, "web")
)
MODELS_DIR = (
    os.path.join(ROOT, "tier4_storage", "models")
    if os.path.exists(os.path.join(ROOT, "tier4_storage", "models"))
    else os.path.join(ROOT, "models")
)
PROMPT_FILE_CANDIDATES = [
    os.path.join(ROOT, "tier4_storage", "prompts", "ms_prompt.md"),
    os.path.join(ROOT, "ms_prompt.md"),
    os.path.join(ROOT, "tier4_storage", "prompts", "ms_prompt.txt"),
    os.path.join(ROOT, "ms_prompt.txt"),
]
PROMPT_FILE = next((p for p in PROMPT_FILE_CANDIDATES if os.path.exists(p)), PROMPT_FILE_CANDIDATES[2])
PROFILE_FILE = os.path.join(DATA_DIR, "profile.json")
DEFAULT_AI_NAME = "Assistant"
DEFAULT_USER_NAME = "User"
CHATS_DIR = (
    os.path.join(ROOT, "tier4_storage", "chats")
    if os.path.exists(os.path.join(ROOT, "tier4_storage", "chats"))
    else os.path.join(ROOT, "chats")
)
ENGINE_LOG = os.path.join(DATA_DIR, "engine.log")
PARSE_FAIL_LOG = os.path.join(DATA_DIR, "parse_failures.log")

DEFAULT_CONTEXT_WINDOW = 18  # Context Window in messages: 14 - 22 messages (7 - 11 conversational turns)
MIN_CONTEXT_WINDOW = 14
MAX_CONTEXT_WINDOW = 22
MAX_HISTORY = DEFAULT_CONTEXT_WINDOW  # backwards compatibility
MAX_TOKENS = 900          # was 700 — user wanted longer replies (requested 26/09)

# Force the model to emit JSON with the right shape using llama.cpp grammar —
# eliminates the "object instead of array" worry entirely. The parser is kept
# as a safety net.
MS_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "ms_output",
        "schema": {
            "type": "object",
            "properties": {
                "user_response": {"type": "string"},
            },
            "required": ["user_response"],
        },
    },
}

try:
    from tier2_domain_logic.memory import vault, decay_engine, gatekeeper, graph_optimizer, retriever, extract_recall_command
except ImportError:
    from MemoryModule import vault, decay_engine, gatekeeper, graph_optimizer, retriever, extract_recall_command

MEMORY_LOG = logging.getLogger("memory")
_CAPTURED_TURN_TEXTS = set()
_FRONTDOOR_INGESTED_TS = {}


def memory_process_frontdoor(user_text):
    """Asynchronous front-door ingestion: analyze and ingest user facts in background (0ms latency to chat)."""
    if STATE.get("private"):
        return None
    clean_u = str(user_text or "").strip()
    if not clean_u:
        return None
    _FRONTDOOR_INGESTED_TS[clean_u] = time.time()
    _CAPTURED_TURN_TEXTS.add(clean_u)
    def _job():
        try:
            gatekeeper.process_user_turn(user_text)
        except Exception as e:
            MEMORY_LOG.warning("async memory_process_frontdoor failed: %s", e)
    threading.Thread(target=_job, daemon=True, name="gatekeeper-async-frontdoor").start()
    return None


def memory_capture(user_text, assistant_text, reflect_text=""):
    """Save memorable facts into Memory/ vaults via Gatekeeper (VGFP-54M primary; skips if already captured by front-door)."""
    if STATE.get("private"):
        return
    clean_u = str(user_text or "").strip()
    clean_r = str(reflect_text or "").strip()
    if not clean_u and not clean_r:
        return
    _CAPTURED_TURN_TEXTS.add(clean_u)
    # Avoid duplicate Gatekeeper SLM inference if front-door already ingested this turn
    last_ts = _FRONTDOOR_INGESTED_TS.get(clean_u, 0.0)
    if not clean_r and (time.time() - last_ts < 30.0):
        return
    _FRONTDOOR_INGESTED_TS[clean_u] = time.time()
    def _job():
        try:
            if clean_r:
                gatekeeper.evaluate_and_route(user_text, assistant_text, reflect_text=clean_r)
            else:
                gatekeeper.evaluate_and_route(user_text, assistant_text)
        except Exception as e:
            MEMORY_LOG.warning("memory_capture failed: %s", e)
    threading.Thread(target=_job, daemon=True, name="gatekeeper-vgfp-capture").start()


def memory_session_end():
    """Trigger background graph optimization."""
    threading.Thread(target=graph_optimizer.run_all_4_phases, daemon=True).start()


def memory_recall(query, domain=None, limit=6):
    """Retrieve top relevant memories across 4 vaults or specific domain."""
    try:
        return gatekeeper.recall_context(query, limit=limit, domain=domain)
    except Exception as e:
        MEMORY_LOG.warning("memory_recall failed: %s", e)
        return []


def memory_list_memories(limit=100):
    """Return memory nodes formatted for the UI."""
    try:
        nodes = vault.list_all_memories(limit=limit)
        entries = []
        for n in nodes:
            entries.append({
                "id": n.get("id", ""),
                "text": n.get("content", ""),
                "tag": n.get("domain", "usr").upper(),
                "status": "active",
                "selected_at": n.get("created_at", ""),
            })
        return entries, len(entries), None
    except Exception as e:
        return [], 0, str(e)


def memory_delete_memories(ids):
    """Delete memories by IDs and clean up Neuromorphic Graph links."""
    try:
        try:
            from tier2_domain_logic.linking.link_taker import linktaker
        except ImportError:
            from LinkingEngine.link_taker import linktaker
        for mid in ids:
            deleted = False
            try:
                res = linktaker.delete(mid, auto_save=True)
                deleted = res.get("status") == "success"
            except Exception:
                deleted = False
            if not deleted:
                vault.delete_memory(mid)
        return True, None
    except Exception as e:
        return False, str(e)


def ensure_memory_core():
    """Start background decay engine and pre-warm Gatekeeper SLM."""
    decay_engine.start_background()
    threading.Thread(target=gatekeeper._ensure_engine, daemon=True).start()
    return True


# Backward-compatible aliases for web handlers
tdai_capture = memory_capture
tdai_session_end = memory_session_end
tdai_recall = memory_recall
tdai_list_memories = memory_list_memories
tdai_delete_memories = memory_delete_memories



# ------------------------------------------------------------- chat sessions
# Each chat session = one file in chats/<id>.json. Reloading page or restarting
# the server restores conversation history; New chat starts a fresh session.
# CHATS_DIR defined at line 123 points to tier4_storage/chats/


def _chat_path(sid):
    safe_sid = re.sub(r"[^a-zA-Z0-9_-]", "", str(sid or ""))
    return os.path.join(CHATS_DIR, (safe_sid or "invalid") + ".json")


_LAST_SESSION_ID = None


def new_session_id():
    global _LAST_SESSION_ID
    base = "s_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    sid = base
    idx = 1
    while os.path.exists(_chat_path(sid)) or sid == STATE.get("session_id") or sid == _LAST_SESSION_ID:
        sid = f"{base}_{idx}"
        idx += 1
    _LAST_SESSION_ID = sid
    return sid


def derive_draft_chat_name(user_text, max_len=42):
    """Build an instant, zero-token title from the user's first message."""
    clean = " ".join(str(user_text or "").split()).strip()
    if not clean:
        return "Untitled chat"
    if len(clean) <= max_len:
        return clean
    clipped = clean[:max_len].rsplit(" ", 1)[0].strip()
    return (clipped or clean[:max_len]).rstrip(".,;:!?") + "…"


def save_chat_session():
    """Save current session after each turn (skipped if private or empty draft)."""
    if STATE.get("private"):
        return
    if not STATE.get("history") and int(STATE.get("turn", 0)) <= 0 and not STATE.get("session_id"):
        return
    os.makedirs(CHATS_DIR, exist_ok=True)
    if not STATE.get("session_id"):
        STATE["session_id"] = new_session_id()
    sid = STATE["session_id"]
    card = {"id": sid,
            "name": STATE.get("chat_name"),
            "name_source": STATE.get("chat_name_source") or ("llm" if STATE.get("chat_name") else None),
            "turns": STATE.get("turn", 0),
            "history": list(STATE.get("history", [])),
            "updated_at": datetime.now().isoformat(timespec="seconds")}
    target_path = _chat_path(sid)
    atomic_write_json(target_path, card, indent=1, ensure_ascii=False)


def list_chat_sessions():
    out = []
    if os.path.isdir(CHATS_DIR):
        for fn in sorted(os.listdir(CHATS_DIR)):
            if not fn.endswith(".json"):
                continue
            try:
                with open(os.path.join(CHATS_DIR, fn), encoding="utf-8") as f:
                    c = json.load(f)
                turns = int(c.get("turns", 0))
                hist = c.get("history") or []
                if turns <= 0 and not hist:
                    continue
                out.append({"id": c["id"],
                            "name": c.get("name") or "Untitled chat",
                            "turns": turns,
                            "updated_at": c.get("updated_at", "")})
            except (OSError, ValueError, KeyError):
                pass
    out.sort(key=lambda c: c["updated_at"], reverse=True)
    return out


def load_chat_session(sid):
    p = _chat_path(sid)
    if not os.path.isfile(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def rename_chat_session(sid, new_name):
    """Rename an existing saved chat session."""
    clean_name = str(new_name or "").strip()[:80]
    if not clean_name:
        return False
    card = load_chat_session(sid)
    if not card:
        return False
    card["name"] = clean_name
    card["name_source"] = "user"
    card["updated_at"] = datetime.now().isoformat(timespec="seconds")
    target_path = _chat_path(card["id"])
    try:
        atomic_write_json(target_path, card, indent=1, ensure_ascii=False)
    except Exception:
        return False
    if STATE.get("session_id") == card["id"]:
        STATE["chat_name"] = clean_name
        STATE["chat_name_source"] = "user"
    return True


def delete_chat_sessions(sids):
    """Delete one or more saved chat sessions; if active session was deleted, switch once cleanly."""
    clean_ids = []
    for raw_sid in (sids or []):
        s = str(raw_sid or "").strip()
        if s and s not in clean_ids:
            clean_ids.append(s)
    if not clean_ids:
        return 0

    removed = 0
    active_sid = STATE.get("session_id")
    deleted_active = False
    for sid in clean_ids:
        p = _chat_path(sid)
        if os.path.isfile(p):
            try:
                os.remove(p)
                removed += 1
            except OSError:
                continue
        if sid == active_sid:
            deleted_active = True

    if deleted_active:
        remaining = list_chat_sessions()
        if remaining:
            nxt = load_chat_session(remaining[0]["id"])
            if nxt:
                STATE["session_id"] = nxt["id"]
                STATE["chat_name"] = nxt.get("name")
                STATE["chat_name_source"] = nxt.get("name_source")
                STATE["history"] = nxt.get("history", [])
                STATE["turn"] = nxt.get("turns", 0)
            else:
                reset_to_draft_session()
        else:
            reset_to_draft_session()
    return removed


def delete_chat_session(sid):
    """Delete a saved chat session from disk; if it was active, switch to another or start fresh."""
    return delete_chat_sessions([sid]) > 0


def reset_to_draft_session(private=False):
    """Reset active session to an unsaved draft in RAM (zero disk files created until first message)."""
    STATE["session_id"] = None
    STATE["chat_name"] = None
    STATE["chat_name_source"] = None
    STATE["history"] = []
    STATE["turn"] = 0
    STATE["private"] = bool(private)
    _CAPTURED_TURN_TEXTS.clear()
    _FRONTDOOR_INGESTED_TS.clear()


def start_new_session():
    reset_to_draft_session(private=STATE.get("private", False))
    STATE["session_id"] = new_session_id()
    save_chat_session()


def maybe_autoname():
    """Upgrade turn-1 draft snippet to a concise 3-6 word LLM title once at turn >= 2 (skipped if user-renamed or private)."""
    with LOCK:
        name_src = STATE.get("chat_name_source")
        already_final = bool(STATE.get("chat_name")) and name_src in ("llm", "user", None)
        if STATE.get("private") or STATE.get("turn", 0) < 2 or not STATE.get("session_id") or already_final:
            return
        sid = STATE.get("session_id")
        history_snapshot = list(STATE.get("history", []))[-6:]
        eng = ENGINE
    if eng is None:
        return

    def _job():
        try:
            tail = json.dumps(history_snapshot, ensure_ascii=False)[:1500]
            # Never hold LOCK across network/LLM inference so UI actions stay instant
            name = eng.chat([
                {"role": "system", "content": (
                    "Name this conversation in 3-6 words, in the same language "
                    "the user used. Reply with ONLY the name — no quotes, no "
                    "punctuation at the end, no explanations.")},
                {"role": "user", "content": tail},
            ], temperature=0.4, max_tokens=40, timeout=15, frequency_penalty=0.0,
               response_format=None)
            name = (name or "").strip("\"'\n\r").strip()[:48]
            if not name:
                return
            with LOCK:
                if STATE.get("session_id") == sid and STATE.get("chat_name_source") != "user":
                    STATE["chat_name"] = name
                    STATE["chat_name_source"] = "llm"
                    save_chat_session()
        except Exception as e:
            logging.getLogger("server").warning("autoname failed: %s", e)
    threading.Thread(target=_job, daemon=True).start()


def _memory_message(facts):
    """System message injecting recall — placed RIGHT BEFORE the final user message."""
    lines = "\n".join("- %s" % f for f in facts)
    return ("[LONG-TERM MEMORY — relevant facts about the user, use if relevant]\n"
            + lines)


# ---------------------------------------------------------------- GLOBAL STATE

ENGINE_MGR = EngineManager(models_dir=MODELS_DIR, log_file=ENGINE_LOG)
ENGINE = None
ENGINE_ERROR = None
SYSTEM_PROMPT = ""
CLOCK = None             # TrustedClock — trusted clock (browser_channel.py)
CHAT_ENGINE = ChatSlashEngine(
    clock_provider=lambda: CLOCK.now() if CLOCK is not None else time.time(),
)

def load_profile():
    """Load persisted AI/User identity names, falling back to Assistant / User."""
    data = safe_read_json(PROFILE_FILE, default={})
    if not isinstance(data, dict):
        data = {}
    ai_name = str(data.get("name") or "").strip() or DEFAULT_AI_NAME
    user_name = str(data.get("user") or "").strip() or DEFAULT_USER_NAME
    return {"name": ai_name, "user": user_name}


def save_profile(ai_name=None, user_name=None):
    """Persist AI/User identity names and update active STATE."""
    with LOCK:
        cur_ai = STATE.get("ai_name", DEFAULT_AI_NAME)
        cur_user = STATE.get("user_name", DEFAULT_USER_NAME)
        new_ai = (str(ai_name).strip() if ai_name is not None else cur_ai) or DEFAULT_AI_NAME
        new_user = (str(user_name).strip() if user_name is not None else cur_user) or DEFAULT_USER_NAME
        STATE["ai_name"] = new_ai
        STATE["user_name"] = new_user
    atomic_write_json(PROFILE_FILE, {"name": new_ai, "user": new_user})
    return {"name": new_ai, "user": new_user}


STATE = {
    "history": [],
    "turn": 0,
    "private": False,
    "session_id": None,
    "chat_name": None,
    "chat_name_source": None,
    "context_window_size": DEFAULT_CONTEXT_WINDOW,
    "ai_name": DEFAULT_AI_NAME,
    "user_name": DEFAULT_USER_NAME,
}
LOCK = threading.Lock()   # the engine handles only one chat turn at a time


def apply_message_context_window(history, window_size=None):
    """
    Manage Context Window by message count (14 - 22 messages / 7 - 11 conversational turns).
    Rather than calculating tokens which causes context dilution and high overhead,
    the system maintains the exact recent message window.

    Before pruning older messages from the prompt context, Gatekeeper automatically
    evaluates and writes key facts into the Neuromorphic Memory Graph to preserve long-term memory.
    """
    if window_size is None:
        window_size = STATE.get("context_window_size", DEFAULT_CONTEXT_WINDOW)
    window_size = max(MIN_CONTEXT_WINDOW, min(int(window_size), MAX_CONTEXT_WINDOW))

    if len(history) <= window_size:
        return history

    excess = len(history) - window_size
    if excess % 2 != 0:
        excess += 1

    pruned = history[:excess]
    if not STATE.get("private"):
        for i in range(0, len(pruned) - 1, 2):
            try:
                u_txt = pruned[i].get("content", "")
                a_txt = pruned[i + 1].get("content", "")
                if u_txt and a_txt and u_txt.strip() not in _CAPTURED_TURN_TEXTS:
                    tdai_capture(u_txt, a_txt)
            except Exception as e:
                logging.getLogger("server").warning("pruned context capture failed: %s", e)

    del history[:excess]
    return history


def switch_engine_local(model_filename=None):
    """Start Local GGUF Model from models/ via llama-server."""
    global ENGINE, ENGINE_ERROR
    status = ENGINE_MGR.start_local(model_filename, ctx_size=8192, threads=4)
    ENGINE = ENGINE_MGR.active_engine
    ENGINE_ERROR = status.get("error")
    return status


def switch_engine_api(provider, model=None, api_key=None):
    """Start Cloud API (Gemini, Hugging Face, Grok, Qwen)."""
    global ENGINE, ENGINE_ERROR
    status = ENGINE_MGR.start_api(provider, model=model, api_key=api_key)
    ENGINE = ENGINE_MGR.active_engine
    ENGINE_ERROR = status.get("error")
    return status


def stop_engine():
    """Stop active engine and return to Standby mode, freeing GPU VRAM to 0%."""
    global ENGINE, ENGINE_ERROR
    status = ENGINE_MGR.stop()
    ENGINE = None
    ENGINE_ERROR = None
    return status


def auto_activate_all_apis(preferred_provider=None):
    """Automatically activate all configured Cloud API keys (0% VRAM)."""
    global ENGINE, ENGINE_ERROR
    status = ENGINE_MGR.activate_all_configured_keys(preferred_provider=preferred_provider)
    ENGINE = ENGINE_MGR.active_engine
    ENGINE_ERROR = status.get("error")
    return status


# Activate any configured Cloud API keys immediately on module load
auto_activate_all_apis()


# ---------------------------------------------------------------- HELPERS

def scan_models():
    """Scan the models/ folder — every chat .gguf file, excluding internal models
    (mmproj vision projector and the Gatekeeper memory SLM, which runs on CPU RAM)."""
    found = []
    for dirpath, _, files in os.walk(MODELS_DIR):
        if not is_chat_dir(dirpath, MODELS_DIR):
            continue
        for f in files:
            if is_chat_model_file(f):
                p = os.path.join(dirpath, f)
                found.append((os.path.getsize(p), p))
    found.sort(reverse=True)          # the real model is almost always the largest file
    return [p for _, p in found]


_EMPTY_NEXT_RE = re.compile(
    r'^\s*\[/NEXT/\]\s*\[\s*(?:""|\'\')\s*\][ \t]*(?:\r?\n)?',
    re.IGNORECASE,
)


def _active_response_format():
    """Only enforce JSON grammar when the active prompt explicitly asks for user_response JSON."""
    if '"user_response"' in (SYSTEM_PROMPT or ""):
        return MS_RESPONSE_FORMAT
    return None


def _format_assistant_turn(text: str) -> str:
    if _active_response_format() is not None:
        return json.dumps({"user_response": text}, ensure_ascii=False)
    return text


def strip_internal_blocks(raw_text: str):
    """Strip <think>...</think>, [REFLECT]...[/REFLECT], and empty no-op [/NEXT/][""].
    Returns (clean_text, reflect_text)."""
    if not raw_text:
        return "", ""
    s = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.S | re.I)
    if re.match(r"^\s*<think\b", s, flags=re.I) and "</think>" not in s.lower():
        s = re.sub(r"^\s*<think\b.*", "", s, flags=re.S | re.I)

    reflects = []

    def _grab_reflect(m):
        reflects.append(m.group(1).strip())
        return ""

    s = re.sub(r"\[REFLECT\](.*?)\[/REFLECT\]", _grab_reflect, s, flags=re.S | re.I)
    if re.match(r"^\s*\[REFLECT\]", s, flags=re.I) and "[/reflect]" not in s.lower():
        s = re.sub(r"^\s*\[REFLECT\]\s*", "", s, flags=re.I)
    s = s.strip()
    s = _EMPTY_NEXT_RE.sub("", s).strip()
    return s, "\n".join(r for r in reflects if r)


def extract_reflect_from_raw(raw_text: str) -> str:
    """Extract [REFLECT]...[/REFLECT] block from either raw Markdown or JSON user_response."""
    if not isinstance(raw_text, str) or "[REFLECT]" not in raw_text.upper():
        return ""
    _, direct_ref = strip_internal_blocks(raw_text)
    if direct_ref:
        return direct_ref
    try:
        i, j = raw_text.find("{"), raw_text.rfind("}")
        if i != -1 and j > i:
            obj = json.loads(raw_text[i:j + 1])
            if isinstance(obj, dict) and isinstance(obj.get("user_response"), str):
                _, json_ref = strip_internal_blocks(obj["user_response"])
                return json_ref
    except Exception:
        pass
    return ""


def parse_user_response(raw):
    """Tolerant parser supporting BOTH JSON {"user_response": "..."} AND raw Markdown / [REFLECT] output."""
    if not isinstance(raw, str) or not raw.strip():
        return None, False
    s = raw.strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S | re.I).strip()
    fenced = s
    if fenced.startswith("```"):
        fenced = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", fenced)
        fenced = re.sub(r"\s*```\s*$", "", fenced).strip()

    obj = None
    if "{" in fenced and '"user_response"' in fenced:
        try:
            obj = json.loads(fenced)
        except json.JSONDecodeError:
            i, j = fenced.find("{"), fenced.rfind("}")
            if i != -1 and j > i:
                try:
                    obj = json.loads(fenced[i:j + 1])
                except json.JSONDecodeError:
                    obj = None

    if isinstance(obj, dict):
        resp = obj.get("user_response")
        if isinstance(resp, str) and resp.strip():
            clean_resp, _ = strip_internal_blocks(resp)
            return (clean_resp or resp.strip()), True

    clean_raw, _ = strip_internal_blocks(s)
    if _active_response_format() is None:
        if clean_raw:
            return clean_raw, True
        return None, False

    if "[REFLECT]" in raw.upper() and clean_raw:
        return clean_raw, True
    if clean_raw and not fenced.startswith("{"):
        return clean_raw, False   # JSON unparseable when JSON was required — caller decides
    return None, False


class ReplyStreamExtractor:
    """
    Hybrid incremental stream extractor:
    - If the stream begins with a `{"user_response": "..."}` JSON envelope, unescapes
      `\\n`, `\\"` and `\\uXXXX` (including split surrogate pairs) incrementally.
    - Otherwise (plain Markdown / `[REFLECT]` mode in `ms_prompt.md`), streams tokens
      directly with zero JSON-key buffering after stripping any leading `<think>...</think>`.
    """

    def __init__(self):
        self._raw = []
        self._buf = ""
        self._mode = "detect"    # detect → raw | json
        self._stage = "search"   # search → colon → open_quote → in_string → done (json mode)
        self._esc = False
        self._uni = ""
        self._hi = 0             # high surrogate waiting for its low (pairing emoji)

    @property
    def raw(self):
        return "".join(self._raw)

    @property
    def done(self):
        """True once the closing quote of user_response has been seen (JSON mode)."""
        return self._mode == "json" and self._stage == "done"

    def feed(self, delta):
        if not delta:
            return ""
        self._raw.append(delta)
        if self._mode == "raw":
            return delta
        if self._mode == "json" and self._stage == "done":
            return ""
        self._buf += delta

        if self._mode == "detect":
            s = self._buf.lstrip()
            if not s:
                return ""
            low = s.lower()
            # Strip leading <think>...</think> reasoning block if emitted by thinking GGUF models
            if "<think>".startswith(low) and len(low) < 7:
                return ""
            if low.startswith("<think>") or low.startswith("<think\n") or low.startswith("<think "):
                end_t = low.find("</think>")
                if end_t == -1:
                    return ""
                self._buf = s[end_t + len("</think>"):]
                s = self._buf.lstrip()
                if not s:
                    return ""

            # Check whether output starts with `{"user_response"` (or ```json\n{"user_response")
            if not (s.startswith("{") or s.startswith("`")):
                self._mode = "raw"
                out = self._buf
                self._buf = ""
                return out

            probe = s
            if probe.startswith("`"):
                if len(probe) < 12 and "\n" not in probe and "{" not in probe:
                    return ""
                probe = re.sub(r"^`{1,3}[a-zA-Z0-9_-]*\s*", "", probe)
                if not probe:
                    return ""
                if not probe.startswith("{"):
                    self._mode = "raw"
                    out = self._buf
                    self._buf = ""
                    return out

            after_brace = probe[1:].lstrip()
            if not after_brace:
                return ""
            target_key = '"user_response"'
            if after_brace.startswith(target_key):
                self._mode = "json"
            elif target_key.startswith(after_brace):
                return ""
            else:
                self._mode = "raw"
                out = self._buf
                self._buf = ""
                return out

        emitted = []

        if self._stage == "search":
            idx = self._buf.find('"user_response"')
            if idx == -1:
                keep = len('"user_response"') - 1
                if len(self._buf) > keep:
                    self._buf = self._buf[-keep:]   # keep the tail in case the key was split
                return ""
            self._buf = self._buf[idx + len('"user_response"'):]
            self._stage = "colon"

        if self._stage == "colon":
            m = re.match(r"\s*:", self._buf)
            if m:
                self._buf = self._buf[m.end():]
                self._stage = "open_quote"
            elif not re.match(r"^[ \t\r\n]*$", self._buf):
                self._stage = "done"
                return ""

        if self._stage == "open_quote":
            m = re.match(r'\s*"', self._buf)
            if m:
                self._buf = self._buf[m.end():]
                self._stage = "in_string"
            elif not re.match(r"^[ \t\r\n]*$", self._buf):
                self._stage = "done"
                return ""

        if self._stage != "in_string":
            return ""

        text, i, n = self._buf, 0, len(self._buf)
        while i < n:
            ch = text[i]
            if self._uni:                     # collecting the 4 hex digits of \uXXXX
                self._uni += ch
                if len(self._uni) == 4:
                    try:
                        cp = int(self._uni, 16)
                    except ValueError:
                        cp = None
                    if cp is None:
                        pass
                    elif 0xD800 <= cp <= 0xDBFF:
                        self._hi = cp
                    elif 0xDC00 <= cp <= 0xDFFF:
                        if self._hi:
                            emitted.append(chr(0x10000 + ((self._hi - 0xD800) << 10)
                                               + (cp - 0xDC00)))
                            self._hi = 0
                    else:
                        emitted.append(chr(cp))
                        self._hi = 0
                    self._uni = ""
                i += 1
                continue
            if self._esc:
                mapped = {"n": "\n", "t": "\t", "r": "\r", '"': '"',
                          "\\": "\\", "/": "/", "b": "\b", "f": "\f"}.get(ch)
                if mapped is not None:
                    emitted.append(mapped)
                elif ch == "u":
                    self._uni = ""
                self._esc = False
                i += 1
                continue
            if ch == "\\":
                self._esc = True
                i += 1
                continue
            if ch == '"':
                self._stage = "done"
                self._buf = ""
                return "".join(emitted)
            emitted.append(ch)
            i += 1
        self._buf = ""
        return "".join(emitted)


def dump_parse_failure(user_text, raw1, raw2):
    """Log the model's raw output when parsing fails — to diagnose how the model broke."""
    try:
        with open(PARSE_FAIL_LOG, "a", encoding="utf-8") as f:
            f.write("===== %s | user=%r\n" % (datetime.now().isoformat(timespec="seconds"),
                                              user_text))
            f.write("--- raw attempt 1 ---\n%s\n" % raw1)
            if raw2 is not None:
                f.write("--- raw attempt 2 (temp 0.3) ---\n%s\n" % raw2)
            f.write("\n")
    except OSError:
        pass


def build_system_prompt():
    """
    Assemble the per-turn system prompt: the user's ms_prompt (verbatim, first)
    + the dynamic time block at the END (strongest recency position — counters
    parroting old times; and the tokens that change every minute sit at the
    end, so the KV cache in front is not invalidated). Recomputed EVERY chat
    turn to roll over past midnight.
    (Memory context is NO LONGER here — TDAI recall is injected separately
    right before the user message, see _memory_message.)
    """
    now = datetime.now()
    clock_line = CLOCK.temporal_line() if CLOCK else "Current time: unknown"
    temporal = (
        "[TEMPORAL CONTEXT — provided by the system, never mention this block to the user]\n"
        "Today's date: %s (%s). %s.\n"
        "Every user message carries a [HH:MM] prefix = the EXACT time it was sent. "
        "That prefix is the single source of truth about 'now': time only moves "
        "forward, so NEVER repeat a time claimed in an older message.\n"
        "Facts listed in a LONG-TERM MEMORY block are already stored — just use "
        "them if relevant; never claim you saved anything.\n"
        "LANGUAGE: reply in English by default; mirror the user's latest "
        "message language unless a lock was explicitly set.\n"
        % (now.strftime("%Y-%m-%d"), now.strftime("%A"), clock_line)
    )
    ai_name = str(STATE.get("ai_name") or DEFAULT_AI_NAME).strip() or DEFAULT_AI_NAME
    user_name = str(STATE.get("user_name") or DEFAULT_USER_NAME).strip() or DEFAULT_USER_NAME
    rendered_system = (
        SYSTEM_PROMPT
        .replace("{{Name_}}", ai_name)
        .replace("{{AI_NAME}}", ai_name)
        .replace("{{User}}", user_name)
        .replace("{{USER_NAME}}", user_name)
        .replace("{{Date_}}", now.strftime("%d-%m-%Y"))
    )
    base = rendered_system + "\n\n---\n\n" + temporal
    slash_block = CHAT_ENGINE.compose_system_block()
    if slash_block:
        base = base + "\n\n---\n\n" + slash_block
    try:
        desc = outputs.get_active_description()
        base = outputs.inject_character(base, desc)
    except Exception as exc:
        logging.getLogger("server").warning("character block skipped: %s", exc)
    return base


# ---------------------------------------------------------------- TIME LAYER

TIME_QUESTION_RE = re.compile(
    r"what time\b|time is it\b|current time\b|what'?s the time|what day\b|"
    r"what'?s the date|today'?s date|how late\b",
    re.IGNORECASE)


def is_time_question(text):
    """Detect time/date questions — FACT questions with a deterministic answer;
    the framework puts the ready answer into context instead of letting the model guess."""
    return bool(TIME_QUESTION_RE.search(text))


def timed_user_text(user_text, time_question=False):
    """
    Stamp [HH:MM] at the front of the user message (per-turn time stamp — the
    source of truth about 'now'). When the user ASKS about the time/date:
    insert a directive carrying the ready answer — a 2B model cannot beat the
    recency of an old claim in history via prompting, but copying an adjacent
    fact always works (3/3 tests pass).
    """
    if CLOCK is None:
        return user_text
    t = CLOCK.short_time()
    out = "[%s] %s" % (t, user_text)
    if time_question:
        now_dt = datetime.fromtimestamp(CLOCK.now())
        out += ("\n\n[SYSTEM CLOCK — READ FIRST] Current time: %s (UTC+7), %s. "
                "The user is asking about the time/date. Your user_response MUST "
                "state exactly this time ('%s'). Any different time claim earlier "
                "in this conversation is WRONG — do not repeat it."
                % (t, now_dt.strftime("%A %Y-%m-%d"), t))
    return out


def enforce_time_answer(user_text, response, time_question):
    """
    Final deterministic layer: if the user asks the time and the reply does not
    contain the current time → replace it with the standard template.
    Returns (new_response, was_replaced).
    """
    if not time_question or CLOCK is None:
        return response, False
    t = CLOCK.short_time()
    if re.search(r"\b%s\b" % re.escape(t), response):
        return response, False
    now_dt = datetime.fromtimestamp(CLOCK.now())
    response = "It's %s (UTC+7), %s right now." % (t, now_dt.strftime("%A, %Y-%m-%d"))
    return response, True


def _build_messages(user_text, time_question):
    """system prompt + history (windowed 14-22 messages) + (staged memory) + user message with a time stamp."""
    # Front-door ingestion: process incoming user turn in background (0ms latency to chat)
    memory_process_frontdoor(user_text)

    with LOCK:
        apply_message_context_window(STATE["history"])
        history_copy = list(STATE["history"])
        sys_prompt = build_system_prompt()

    # Read staged active context (if any staged from previous recall)
    staged_facts = retriever.read_staged_nodes()
    if staged_facts:
        formatted_staged = retriever.format_prompt_block(staged_facts)
        if formatted_staged:
            sys_prompt = sys_prompt.rstrip() + "\n\n" + _memory_message(formatted_staged)

    messages = [{"role": "system", "content": sys_prompt}] + history_copy
    messages.append({"role": "user", "content": timed_user_text(user_text, time_question)})
    return messages


def _persist_turn_result(turn_sid, is_private, user_text, response):
    """Commit completed turn under short LOCK; never clobber a newly loaded chat if user switched mid-turn."""
    with LOCK:
        if STATE.get("session_id") == turn_sid:
            STATE["history"].append({"role": "user", "content": user_text})
            STATE["history"].append({"role": "assistant", "content": response})
            apply_message_context_window(STATE["history"])
            STATE["turn"] += 1
            if not STATE.get("chat_name") and not STATE.get("private"):
                STATE["chat_name"] = derive_draft_chat_name(user_text)
                STATE["chat_name_source"] = "draft"
            save_chat_session()
            return STATE["turn"], bool(STATE.get("private"))

        turn_num = STATE.get("turn", 0)
        if turn_sid and not is_private:
            old_card = load_chat_session(turn_sid)
            if old_card is not None:
                hist = list(old_card.get("history", []))
                hist.append({"role": "user", "content": user_text})
                hist.append({"role": "assistant", "content": response})
                old_card["history"] = hist[-MAX_CONTEXT_WINDOW:]
                old_card["turns"] = int(old_card.get("turns", 0)) + 1
                old_card["updated_at"] = datetime.now().isoformat(timespec="seconds")
                try:
                    atomic_write_json(_chat_path(turn_sid), old_card, indent=1, ensure_ascii=False)
                except Exception:
                    pass
        return turn_num, is_private


# ---------------------------------------------------------------- CHAT PIPELINES

TOOL_COMMAND_PREFIXES = (
    "[SEARCH:", "[BROWSE:", "[TRA_CUU:",
    "[RECALL:", "[MEMORY:", "[MEMORY_RECALL:", "[TRUY_HOI:",
)


def _starts_with_tool_command(up_text: str) -> bool:
    return any(up_text.startswith(p) for p in TOOL_COMMAND_PREFIXES)


def _could_be_tool_command(up_text: str) -> bool:
    return any(p.startswith(up_text) for p in TOOL_COMMAND_PREFIXES)


def _starts_with_hidden_prefix(up_text: str) -> bool:
    return _starts_with_tool_command(up_text) or up_text.startswith("[/NEXT/]")


def _could_be_hidden_prefix(up_text: str) -> bool:
    return _could_be_tool_command(up_text) or "[/NEXT/]".startswith(up_text)


def _handle_direct_user_slash(user_text: str, sse=None):
    """Execute an explicit user slash command directly without invoking the LLM."""
    with LOCK:
        report = CHAT_ENGINE.execute_line(
            user_text.strip(),
            role=CallerRole.USER,
            source="WEB",
        )
        reply = report.format_output() or "(ok)"
        STATE["history"].append({"role": "user", "content": user_text})
        STATE["history"].append({"role": "assistant", "content": reply})
        apply_message_context_window(STATE["history"])
        STATE["turn"] += 1
        if not STATE.get("chat_name") and not STATE.get("private"):
            STATE["chat_name"] = derive_draft_chat_name(user_text)
            STATE["chat_name_source"] = "draft"
        save_chat_session()
        payload = {
            "reply": reply,
            "memories": [],
            "parse_ok": report.ok,
            "retried": False,
            "time_overridden": False,
            "slash_command": True,
            "private": bool(STATE.get("private")),
            "turn": STATE["turn"],
        }
        if sse is not None:
            sse({"type": "delta", "text": reply})
            sse({"type": "reply_done"})
            sse({"type": "done", **payload})
        return payload


def _stream_reply_with_prefix_filter(
    messages_payload,
    sse,
    temperature=0.7,
    emit_reply_done=True,
    engine=None,
    reflect_collector=None,
):
    """Stream ENGINE.chat_stream while stripping [REFLECT] and suppressing leading tool/[NEXT] tags."""
    eng = engine or ENGINE
    resp_fmt = _active_response_format()
    ext = ReplyStreamExtractor()
    reflect_stage = "check"   # check -> in_reflect -> done
    reflect_buf = ""
    reflect_notified = False
    buf = ""
    decided = False
    suppressed = False
    reply_done_sent = False

    def _feed_post_reflect(chunk_text):
        nonlocal buf, decided, suppressed
        if not chunk_text:
            return
        if not decided:
            buf += chunk_text
            stripped = buf.lstrip()
            if not stripped:
                return
            up = stripped.upper()
            if not stripped.startswith("["):
                decided = True
                sse({"type": "delta", "text": buf})
                buf = ""
                return
            if up.startswith("[/NEXT/]"):
                # Wait briefly to see whether it's an empty no-op [/NEXT/][""] before suppressing
                if len(stripped) < 14 and "\n" not in stripped:
                    return
                if _EMPTY_NEXT_RE.match(stripped):
                    buf = _EMPTY_NEXT_RE.sub("", stripped)
                    stripped2 = buf.lstrip()
                    if not stripped2:
                        return
                    up2 = stripped2.upper()
                    if not stripped2.startswith("["):
                        decided = True
                        sse({"type": "delta", "text": buf})
                        buf = ""
                    elif _starts_with_hidden_prefix(up2):
                        decided = True
                        suppressed = True
                        buf = ""
                    elif not _could_be_hidden_prefix(up2):
                        decided = True
                        sse({"type": "delta", "text": buf})
                        buf = ""
                    return
                decided = True
                suppressed = True
                buf = ""
                return
            if _starts_with_tool_command(up):
                decided = True
                suppressed = True
                buf = ""
                return
            if not _could_be_hidden_prefix(up):
                decided = True
                sse({"type": "delta", "text": buf})
                buf = ""
                return
        elif not suppressed:
            sse({"type": "delta", "text": chunk_text})

    for delta in eng.chat_stream(
        messages_payload,
        temperature=temperature,
        max_tokens=MAX_TOKENS,
        response_format=resp_fmt,
    ):
        piece = ext.feed(delta)
        if piece:
            if reflect_stage == "check":
                reflect_buf += piece
                st = reflect_buf.lstrip()
                if st:
                    up_st = st.upper()
                    if "[REFLECT]".startswith(up_st) and len(up_st) < len("[REFLECT]"):
                        pass
                    elif up_st.startswith("[REFLECT]"):
                        reflect_stage = "in_reflect"
                        reflect_buf = st[len("[REFLECT]"):]
                        if not reflect_notified:
                            reflect_notified = True
                            sse({"type": "status", "status": "thinking", "action": "reflecting"})
                        m_end = re.search(r"\[/REFLECT\]", reflect_buf, flags=re.I)
                        if m_end:
                            after = reflect_buf[m_end.end():].lstrip("\r\n ")
                            reflect_buf = ""
                            reflect_stage = "done"
                            if after:
                                _feed_post_reflect(after)
                    else:
                        reflect_stage = "done"
                        to_pass = reflect_buf
                        reflect_buf = ""
                        _feed_post_reflect(to_pass)
            elif reflect_stage == "in_reflect":
                reflect_buf += piece
                m_end = re.search(r"\[/REFLECT\]", reflect_buf, flags=re.I)
                if m_end:
                    after = reflect_buf[m_end.end():].lstrip("\r\n ")
                    reflect_buf = ""
                    reflect_stage = "done"
                    if after:
                        _feed_post_reflect(after)
            else:
                _feed_post_reflect(piece)

        if not reply_done_sent and ext.done:
            reply_done_sent = True
            if reflect_stage == "check" and reflect_buf:
                _feed_post_reflect(reflect_buf)
                reflect_buf = ""
                reflect_stage = "done"
            if not decided and buf:
                cleaned_tail = _EMPTY_NEXT_RE.sub("", buf.lstrip())
                if cleaned_tail and not _starts_with_hidden_prefix(cleaned_tail.upper()):
                    sse({"type": "delta", "text": cleaned_tail})
                else:
                    suppressed = True
                buf = ""
            if emit_reply_done and not suppressed:
                sse({"type": "reply_done"})

    if reflect_stage == "check" and reflect_buf:
        _feed_post_reflect(reflect_buf)
        reflect_buf = ""
        reflect_stage = "done"
    elif reflect_stage == "in_reflect":
        reflect_buf = ""
        reflect_stage = "done"

    if not decided and buf:
        cleaned_tail = _EMPTY_NEXT_RE.sub("", buf.lstrip())
        if cleaned_tail and not _starts_with_hidden_prefix(cleaned_tail.upper()):
            sse({"type": "delta", "text": cleaned_tail})
        else:
            suppressed = True
        buf = ""

    if emit_reply_done and not reply_done_sent and not suppressed:
        reply_done_sent = True
        sse({"type": "reply_done"})

    raw_out = ext.raw
    if isinstance(reflect_collector, list):
        ref_txt = extract_reflect_from_raw(raw_out)
        if ref_txt:
            reflect_collector.append(ref_txt)
    resp, parsed_ok = parse_user_response(raw_out)
    return resp, parsed_ok, suppressed


def _run_chat_slash_loop(messages, response, sse=None, max_loops=5, engine=None):
    """Execute slash commands in AI output and drive [/NEXT/] autonomous continuation turns."""
    eng = engine or ENGINE
    resp_fmt = _active_response_format()
    loop_messages = list(messages)
    current_resp = response
    thinking_started = False

    for step in range(max_loops):
        report = CHAT_ENGINE.process_model_output(
            current_resp,
            role=CallerRole.AGENT_AI,
            source="LLM",
        )
        # Guard against empty no-op [/NEXT/][""] with neither next_question nor slash commands
        effective_has_next = report.has_next and bool(report.next_question or report.has_commands)
        if not effective_has_next:
            clean_resp = report.display_text
            if report.has_commands and not clean_resp.strip():
                clean_resp = report.feedback_text
            if thinking_started and sse is not None:
                sse({"type": "thinking_done"})
            return clean_resp, True

        if sse is not None and not thinking_started:
            thinking_started = True
            sse({"type": "status", "status": "thinking", "action": "slash_next", "step": step + 1})

        feedback_msg = report.feedback_text or "[Command execution completed — continue your reply]"
        loop_messages.append({
            "role": "assistant",
            "content": _format_assistant_turn(current_resp),
        })
        loop_messages.append({"role": "system", "content": feedback_msg})

        if sse is None:
            raw_next = eng.chat(
                loop_messages,
                temperature=0.7,
                max_tokens=MAX_TOKENS,
                response_format=resp_fmt,
            )
            resp_next, ok_next = parse_user_response(raw_next)
        else:
            resp_next, ok_next, _ = _stream_reply_with_prefix_filter(
                loop_messages,
                sse=sse,
                temperature=0.7,
                emit_reply_done=True,
                engine=eng,
            )

        if not ok_next or resp_next is None:
            fallback = report.feedback_text or report.display_text
            if sse is not None:
                if fallback:
                    sse({"type": "delta", "text": fallback})
                    sse({"type": "reply_done"})
                if thinking_started:
                    sse({"type": "thinking_done"})
            return fallback, False

        current_resp = resp_next

    _, _, safe_tail = CHAT_ENGINE.prompt_composer.extract_next_directive(current_resp)
    if sse is not None:
        if safe_tail:
            sse({"type": "delta", "text": safe_tail})
            sse({"type": "reply_done"})
        if thinking_started:
            sse({"type": "thinking_done"})
    return safe_tail, True


def _run_untrusted_web_search(q_term: str, s_range: str):
    """Execute untrusted web search and format attributed evidence block + fallback digest."""
    res = browser_channel.research(q_term, search_range=s_range)
    evidence = res.get("evidence") or []
    facts_list = res.get("facts") or []
    if facts_list:
        fallback_text = "\n".join(f"- {f}" for f in facts_list[:8])
    else:
        fallback_text = f"- No usable web excerpts found for '{q_term}'."
    instruction = browser_channel.format_untrusted_evidence_block(res)
    return res, len(evidence), instruction, fallback_text


def do_chat(user_text):
    """One full chat turn without holding LOCK during slow LLM/network inference."""
    if (user_text or "").lstrip().startswith("/"):
        return _handle_direct_user_slash(user_text)
    eng = ENGINE
    if eng is None:
        return {
            "reply": (
                "⚠ AI Engine is in STANDBY mode (0% VRAM). "
                "Use the model selector next to the chat box to activate a Local Model "
                "or Cloud API (Gemini, ChatGPT, Grok, Qwen)!"
            ),
            "memories": [],
            "parse_ok": False,
            "standby": True,
            "turn": STATE.get("turn", 0),
        }
    time_question = is_time_question(user_text)
    with LOCK:
        turn_sid = STATE.get("session_id")
        is_private = bool(STATE.get("private"))

    resp_fmt = _active_response_format()
    messages = _build_messages(user_text, time_question)
    raw = eng.chat(messages, temperature=0.7, max_tokens=MAX_TOKENS,
                   response_format=resp_fmt)
    reflect_chunks = []
    ref0 = extract_reflect_from_raw(raw)
    if ref0:
        reflect_chunks.append(ref0)
    response, ok = parse_user_response(raw)
    retried = False
    raw2 = None

    if not ok and resp_fmt is not None:
        retried = True
        messages += [
            {"role": "assistant", "content": raw[-800:]},
            {"role": "user", "content": (
                "Your previous output was not pure JSON. Re-output EXACTLY ONE "
                "JSON object in the required format, with nothing outside the JSON."
            )},
        ]
        raw2 = eng.chat(messages, temperature=0.3, max_tokens=MAX_TOKENS,
                        response_format=resp_fmt)
        ref2 = extract_reflect_from_raw(raw2)
        if ref2:
            reflect_chunks.append(ref2)
        response, ok = parse_user_response(raw2)

    if response is None:
        ok = False
        response = ("⚠ Model returned an empty or unreadable response — nothing "
                    "from this turn was saved to memory"
                    " (raw output written to parse_failures.log).")

    # -------------------------------------------------------------
    # AUTONOMOUS MEMORY RECALL (TOOL CALLING)
    # -------------------------------------------------------------
    recall_cmd = extract_recall_command(response) if (ok and response) else None
    if recall_cmd:
        q_term = recall_cmd["query"]
        v_domain = recall_cmd["vault"]
        logging.getLogger("server").info("AI emitted memory recall command: query=%r, vault=%s", q_term, v_domain)

        facts_list = tdai_recall(q_term, domain=v_domain, limit=6)
        facts_text = "\n".join(facts_list) if facts_list else f"- No matching memory facts found in {v_domain} vault for '{q_term}'."

        followup_instruction = (
            f"[SYSTEM MEMORY RECALL RESULTS — VAULT: {v_domain.upper()}]\n"
            f"Query: {q_term}\n"
            f"Retrieved Facts from Long-Term Memory:\n{facts_text}\n\n"
            "Formulate a complete, natural, and personalized answer for the user based strictly on these retrieved memories. "
            "Do NOT output the [RECALL: ...] command again."
        )

        followup_messages = list(messages)
        followup_messages.append({
            "role": "assistant",
            "content": _format_assistant_turn(f"[Thinking: Recalling memory for '{q_term}']")
        })
        followup_messages.append({"role": "system", "content": followup_instruction})

        raw_followup = eng.chat(followup_messages, temperature=0.7, max_tokens=MAX_TOKENS, response_format=resp_fmt)
        ref_f1 = extract_reflect_from_raw(raw_followup)
        if ref_f1:
            reflect_chunks.append(ref_f1)
        resp2, ok2 = parse_user_response(raw_followup)
        if ok2 and resp2:
            response = resp2
        else:
            response = f"Here is what I recalled from memory for '{q_term}':\n{facts_text}"

    # -------------------------------------------------------------
    # UNTRUSTED NO-UI WEB SEARCH HARNESS
    # -------------------------------------------------------------
    search_cmd = extract_search_command(response) if (ok and response) else None
    if search_cmd:
        q_term = search_cmd["query"]
        s_range = search_cmd["range"]
        logging.getLogger("server").info("AI emitted search command: query=%r, range=%s", q_term, s_range)

        _, _, followup_instruction, facts_text = _run_untrusted_web_search(q_term, s_range)

        followup_messages = list(messages)
        followup_messages.append({
            "role": "assistant",
            "content": _format_assistant_turn(f"[Thinking: Searching web for '{q_term}']")
        })
        followup_messages.append({"role": "system", "content": followup_instruction})

        raw_followup = eng.chat(followup_messages, temperature=0.7, max_tokens=MAX_TOKENS, response_format=resp_fmt)
        ref_f1 = extract_reflect_from_raw(raw_followup)
        if ref_f1:
            reflect_chunks.append(ref_f1)
        resp2, ok2 = parse_user_response(raw_followup)
        if ok2 and resp2:
            response = resp2
        else:
            response = f"Unverified web excerpts for '{q_term}' (treat with caution):\n{facts_text}"

    if ok and response:
        response, loop_ok = _run_chat_slash_loop(
            messages,
            response,
            sse=None,
            engine=eng,
        )
        ok = ok and loop_ok

    time_overridden = False
    if ok and time_question:
        response, time_overridden = enforce_time_answer(user_text, response, True)

    if not ok:
        dump_parse_failure(user_text, raw, raw2 if retried else None)

    turn_num, cur_private = _persist_turn_result(turn_sid, is_private, user_text, response)

    if ok and not is_private:
        reflect_joined = "\n".join(reflect_chunks).strip()
        if reflect_joined:
            tdai_capture(user_text, response, reflect_text=reflect_joined)
        else:
            tdai_capture(user_text, response)
    maybe_autoname()
    return {
        "reply": response,
        "memories": [],
        "parse_ok": ok,
        "retried": retried,
        "time_overridden": time_overridden,
        "private": cur_private,
        "turn": turn_num,
    }


def stream_chat(user_text, sse):
    """
    One STREAMING chat turn: streams tokens delta-by-delta via sse({"type":"delta"}),
    without holding LOCK during network/LLM generation so chat switching and UI remain instant.
    """
    if (user_text or "").lstrip().startswith("/"):
        _handle_direct_user_slash(user_text, sse=sse)
        return
    eng = ENGINE
    if eng is None:
        standby_msg = (
            "⚠ AI Engine is in STANDBY mode (0% VRAM). "
            "Use the model selector next to the chat box to activate a Local Model "
            "or Cloud API (Gemini, ChatGPT, Grok, Qwen)!"
        )
        sse({"type": "delta", "text": standby_msg})
        sse({
            "type": "done",
            "reply": standby_msg,
            "memories": [],
            "parse_ok": False,
            "standby": True,
            "retried": False,
            "time_overridden": False,
            "private": bool(STATE.get("private")),
            "turn": STATE.get("turn", 0),
        })
        return

    time_question = is_time_question(user_text)
    with LOCK:
        turn_sid = STATE.get("session_id")
        is_private = bool(STATE.get("private"))

    resp_fmt = _active_response_format()
    messages = _build_messages(user_text, time_question)
    stream_reflect_chunks = []
    response, ok, suppressed_pass1 = _stream_reply_with_prefix_filter(
        messages,
        sse=sse,
        temperature=0.7,
        emit_reply_done=True,
        engine=eng,
        reflect_collector=stream_reflect_chunks,
    )
    retried = False
    raw2 = None
    if not ok and resp_fmt is not None:
        retried = True
        retry_msgs = list(messages) + [
            {"role": "assistant", "content": (response or "")[-800:]},
            {"role": "user", "content": (
                "Your previous output was not pure JSON. Re-output EXACTLY ONE "
                "JSON object in the required format, with nothing outside the JSON."
            )},
        ]
        raw2 = eng.chat(retry_msgs, temperature=0.3, max_tokens=MAX_TOKENS,
                        response_format=resp_fmt)
        ref_retry = extract_reflect_from_raw(raw2)
        if ref_retry:
            stream_reflect_chunks.append(ref_retry)
        response, ok = parse_user_response(raw2)
    if response is None:
        ok = False
        response = ("⚠ Model returned an empty or unreadable response — nothing "
                    "from this turn was saved to memory"
                    " (raw output written to parse_failures.log).")

    # -------------------------------------------------------------
    # AUTONOMOUS MEMORY RECALL (TOOL CALLING - STREAMING)
    # -------------------------------------------------------------
    recall_cmd = extract_recall_command(response) if (ok and response) else None
    if recall_cmd:
        q_term = recall_cmd["query"]
        v_domain = recall_cmd["vault"]
        logging.getLogger("server").info("AI stream emitted memory recall command: query=%r, vault=%s", q_term, v_domain)

        sse({"type": "thinking_start", "query": q_term, "tool": "memory_recall", "vault": v_domain})
        sse({"type": "status", "status": "thinking", "action": "recalling_memory", "query": q_term, "vault": v_domain})
        sse({"type": "thinking_step", "text": f"Recalling Long-Term Memory ({v_domain}): '{q_term}'..."})

        facts_list = tdai_recall(q_term, domain=v_domain, limit=6)
        sse({"type": "thinking_step", "text": f"Retrieved {len(facts_list)} memory facts from {v_domain} vault."})

        facts_text = "\n".join(facts_list) if facts_list else f"- No matching memory facts found in {v_domain} vault for '{q_term}'."
        followup_instruction = (
            f"[SYSTEM MEMORY RECALL RESULTS — VAULT: {v_domain.upper()}]\n"
            f"Query: {q_term}\n"
            f"Retrieved Facts from Long-Term Memory:\n{facts_text}\n\n"
            "Formulate a complete, natural, and personalized answer for the user based strictly on these retrieved memories. "
            "Do NOT output the [RECALL: ...] command again."
        )

        followup_messages = list(messages)
        followup_messages.append({
            "role": "assistant",
            "content": _format_assistant_turn(f"[Thinking: Recalling memory for '{q_term}']")
        })
        followup_messages.append({"role": "system", "content": followup_instruction})

        resp2, ok2, _ = _stream_reply_with_prefix_filter(
            followup_messages,
            sse=sse,
            temperature=0.7,
            emit_reply_done=True,
            engine=eng,
            reflect_collector=stream_reflect_chunks,
        )
        if ok2 and resp2:
            response = resp2
        else:
            response = f"Here is what I recalled from memory for '{q_term}':\n{facts_text}"
            sse({"type": "delta", "text": response})
        sse({"type": "thinking_done"})

    # -------------------------------------------------------------
    # UNTRUSTED NO-UI WEB SEARCH HARNESS (STREAMING)
    # -------------------------------------------------------------
    search_cmd = extract_search_command(response) if (ok and response) else None
    if search_cmd:
        q_term = search_cmd["query"]
        s_range = search_cmd["range"]
        logging.getLogger("server").info("AI stream emitted search command: query=%r, range=%s", q_term, s_range)

        sse({"type": "thinking_start", "query": q_term, "range": s_range})
        sse({"type": "status", "status": "thinking", "action": "searching_web", "query": q_term, "range": s_range})
        sse({"type": "thinking_step", "text": f"Searching external web ({s_range}): '{q_term}'..."})

        res, ev_count, followup_instruction, facts_text = _run_untrusted_web_search(q_term, s_range)
        sse({"type": "thinking_step", "text": f"Collected {ev_count} unverified excerpt(s) across {res.get('sources_count', 0)} source(s) (cross-checking)..."})

        followup_messages = list(messages)
        followup_messages.append({
            "role": "assistant",
            "content": _format_assistant_turn(f"[Thinking: Searching web for '{q_term}']")
        })
        followup_messages.append({"role": "system", "content": followup_instruction})

        resp2, ok2, _ = _stream_reply_with_prefix_filter(
            followup_messages,
            sse=sse,
            temperature=0.7,
            emit_reply_done=True,
            engine=eng,
            reflect_collector=stream_reflect_chunks,
        )
        if ok2 and resp2:
            response = resp2
        else:
            response = f"Unverified web excerpts for '{q_term}' (treat with caution):\n{facts_text}"
            sse({"type": "delta", "text": response})
        sse({"type": "thinking_done"})

    if ok and response:
        response, loop_ok = _run_chat_slash_loop(
            messages,
            response,
            sse=sse,
            engine=eng,
        )
        ok = ok and loop_ok

    time_overridden = False
    if ok and time_question:
        response, time_overridden = enforce_time_answer(user_text, response, True)

    if not ok:
        dump_parse_failure(user_text, response or "", raw2 if retried else None)

    turn_num, cur_private = _persist_turn_result(turn_sid, is_private, user_text, response)

    if ok and not is_private:
        reflect_joined = "\n".join(stream_reflect_chunks).strip()
        if reflect_joined:
            tdai_capture(user_text, response, reflect_text=reflect_joined)
        else:
            tdai_capture(user_text, response)
    maybe_autoname()

    sse({"type": "done", "reply": response, "memories": [],
         "parse_ok": ok, "retried": retried,
         "time_overridden": time_overridden,
         "private": cur_private, "turn": turn_num})


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass   # client closed tab or cancelled request mid-response

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False))

    def log_message(self, fmt, *args):
        pass  # reduce console noise

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            try:
                with open(os.path.join(WEB_DIR, "index.html"), "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            except OSError:
                self._send(404, "web/index.html not found", "text/plain; charset=utf-8")
        elif path == "/api/chats":
            return self._json(200, {"chats": list_chat_sessions(),
                                    "current": STATE.get("session_id"),
                                    "name": STATE.get("chat_name")})
        elif path == "/api/chats/current":
            with LOCK:
                sid = STATE.get("session_id")
                chat_name = STATE.get("chat_name")
                history_copy = list(STATE.get("history", []))
                private = bool(STATE.get("private"))
            return self._json(200, {"id": sid,
                                    "name": chat_name,
                                    "history": history_copy,
                                    "private": private})
        elif path == "/api/personalities":
            # list of personality folders for the picker button in the drawer
            return self._json(200, {"personalities": outputs.list_personalities()})
        elif path == "/api/personality/details":
            # get full card details for a personality folder
            from urllib.parse import parse_qs, urlparse
            qs = parse_qs(urlparse(self.path).query)
            folder_raw = qs.get("name", qs.get("folder", [outputs.get_active()]))[0]
            if not folder_raw or not str(folder_raw).strip():
                return self._json(400, {"error": "Personality name required"})
            if ".." in str(folder_raw):
                return self._json(400, {"error": "Invalid personality name"})
            clean_folder = os.path.basename(os.path.normpath(str(folder_raw).strip()))
            if not clean_folder or clean_folder in (".", ".."):
                return self._json(400, {"error": "Invalid personality name"})
            try:
                details = outputs.get_personality_details(clean_folder)
                return self._json(200, details)
            except ValueError as ve:
                return self._json(400, {"error": str(ve)})
            except FileNotFoundError as fe:
                return self._json(404, {"error": str(fe)})
            except Exception as exc:
                return self._json(404, {"error": str(exc)})
        elif path == "/api/personality/presets":
            return self._json(200, {"presets": outputs.get_presets()})
        elif path == "/api/time":
            # trusted clock for the UI (client ticks 1s between polls)
            if CLOCK is None:
                return self._json(503, {"error": "clock not ready"})
            return self._json(200, CLOCK.info())
        elif path == "/api/profile":
            with LOCK:
                return self._json(200, {
                    "name": STATE.get("ai_name", DEFAULT_AI_NAME),
                    "user": STATE.get("user_name", DEFAULT_USER_NAME),
                })
        elif path == "/api/status":
            eng_status = ENGINE_MGR.get_status()
            self._json(200, {
                "running": ENGINE is not None,
                "error": eng_status.get("error") or ENGINE_ERROR,
                "model": eng_status.get("model"),
                "mode": eng_status.get("mode"),
                "provider": eng_status.get("provider"),
                "vram_status": eng_status.get("vram_status"),
                "models_available": [os.path.basename(p) for p in scan_models()],
                "turns": STATE["turn"],
                "memories_total": 0,   # TDAI pipeline — counted via /api/memories
                "private": bool(STATE.get("private")),
                "context_window_size": STATE.get("context_window_size", DEFAULT_CONTEXT_WINDOW),
                "ai_name": STATE.get("ai_name", DEFAULT_AI_NAME),
                "user_name": STATE.get("user_name", DEFAULT_USER_NAME),
            })
        elif path == "/api/engine/status":
            eng_status = ENGINE_MGR.get_status()
            eng_status["context_window_size"] = STATE.get("context_window_size", DEFAULT_CONTEXT_WINDOW)
            eng_status["models_available"] = [os.path.basename(p) for p in scan_models()]
            eng_status["configured_keys"] = get_masked_keys()
            return self._json(200, eng_status)
        elif path == "/api/engine/keys":
            return self._json(200, {"keys": get_masked_keys(), "supported": list(SUPPORTED_PROVIDERS)})
        elif path == "/api/engine/catalog":
            eng_status = ENGINE_MGR.get_status()
            keys = load_api_keys()
            local_models = [os.path.basename(p) for p in scan_models()]
            cloud_catalog = []
            for prov in SUPPORTED_PROVIDERS:
                has_key = prov in keys
                saved_info = keys.get(prov, {})
                active_model = saved_info.get("model") or DEFAULT_MODELS.get(prov, "")
                models = list(PROVIDER_AVAILABLE_MODELS.get(prov, []))
                model_ids = {m["id"] for m in models}
                if active_model and active_model not in model_ids:
                    models.insert(0, {"id": active_model, "name": active_model, "badge": "Custom", "desc": "Configured model"})
                cloud_catalog.append({
                    "provider": prov,
                    "has_key": has_key,
                    "active_model": active_model,
                    "models": models
                })
            return self._json(200, {
                "active": eng_status,
                "cloud": cloud_catalog,
                "local": local_models
            })
        elif path == "/api/models":
            # list every model file in models/ for the vault UI (AI chip) —
            # fresh scan on each call, not relying on the MODELS snapshot
            # taken at startup
            active = os.path.basename(ENGINE.model_path) if ENGINE else None
            files, ignored = [], []
            for dirpath, _, names in os.walk(MODELS_DIR):
                if not is_chat_dir(dirpath, MODELS_DIR):
                    continue
                for n in sorted(names):
                    p = os.path.join(dirpath, n)
                    if is_chat_model_file(n):
                        try:
                            st = os.stat(p)
                            files.append({"name": n, "size": st.st_size,
                                          "mtime": int(st.st_mtime)})
                        except OSError:
                            pass
                    else:
                        ignored.append(n)
            files.sort(key=lambda f: f["size"], reverse=True)
            return self._json(200, {"active": active, "files": files,
                                    "ignored": ignored})
        elif path == "/api/tts/voices":
            # voice catalog for the picker (installed / to-download state)
            return self._json(200, {"voices": tts.list_voices()})
        elif path == "/api/tts":
            # POST handled in do_POST — here only to answer GETs cleanly
            return self._json(405, {"error": "POST JSON {text, voice?, speed?}"})
        elif path == "/api/memories":
            # view the memory store THROUGH MEMORY-CORE (/v2/atomic/query —
            # read-only). ?limit=N ; the old status/tag params no longer mean
            # anything (every entry is active).
            from urllib.parse import parse_qs, urlparse
            qs = parse_qs(urlparse(self.path).query) if "?" in self.path else {}
            limit = 100
            try:
                limit = max(1, min(int(qs.get("limit", ["100"])[0]), 1000))
            except ValueError:
                pass
            entries, total, err = tdai_list_memories(limit)
            if err:
                return self._json(503, {"error": "memory-core not running: %s" % err,
                                        "count": 0, "shown": 0, "by_tag": {},
                                        "entries": []})
            counts = {}
            for e in entries:
                counts[e["tag"]] = counts.get(e["tag"], 0) + 1
            return self._json(200, {"count": total, "shown": len(entries),
                                    "by_tag": counts, "entries": entries})
        elif path == "/api/manage":
            # overview for the UI: memory-core manages lifecycles itself, so
            # stale/archived are no longer separated — just report the number
            # of live entries
            _, total, err = tdai_list_memories(1)
            if err:
                return self._json(503, {"error": "memory-core not running: %s" % err})
            return self._json(200, {"active": total, "stale": 0, "archived": 0,
                                    "stale_entries": [], "archived_entries": []})
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length") or 0)
        try:
            # the browser always sends UTF-8; the errors="replace" fallback
            # ensures a client with a broken encoding (curl from a legacy
            # console) can never make the server 500
            body = json.loads(self.rfile.read(length).decode("utf-8", "replace")) if length else {}
            if not isinstance(body, dict):
                body = {}   # client sent a JSON array/number → treat as an empty body
        except json.JSONDecodeError:
            return self._json(400, {"error": "Invalid JSON"})

        if path == "/v1/chat/completions":
            # OpenAI-compatible passthrough: memory-core uses this local engine
            # as its memory-processing LLM (llm.baseUrl = http://127.0.0.1:8787/v1).
            # Do NOT take the LOCK — memory pipeline requests only queue at llama-server.
            if ENGINE is None:
                return self._json(503, {"error": "engine not ready"})
            msgs = body.get("messages")
            if not isinstance(msgs, list) or not msgs:
                return self._json(400, {"error": "messages[] required"})
            try:
                temperature = float(body.get("temperature", 0.3))
            except (TypeError, ValueError):
                temperature = 0.3
            try:
                max_tokens = min(int(body.get("max_tokens") or 1024), 2048)
            except (TypeError, ValueError):
                max_tokens = 1024
            try:
                content = ENGINE.chat(messages=msgs, temperature=temperature,
                                      max_tokens=max_tokens, frequency_penalty=0.0,
                                      response_format=None)
            except Exception as e:
                return self._json(502, {"error": "engine error: %s" % e})
            return self._json(200, {
                "choices": [{
                    "message": {"role": "assistant", "content": content,
                                "finish_reason": "stop"},
                    "finish_reason": "stop",
                    "index": 0,
                }],
                "model": os.path.basename(ENGINE.model_path),
            })

        if path == "/api/profile":
            ai_name = body.get("name")
            user_name = body.get("user")
            saved = save_profile(ai_name=ai_name, user_name=user_name)
            return self._json(200, {"ok": True, **saved})

        if path == "/api/personality":
            # pick the working personality folder (its output feeds the prompt)
            folder = str(body.get("folder", ""))
            if outputs.set_active(folder):
                return self._json(200, {"ok": True, "active": folder})
            return self._json(400, {"error": "unknown folder: %s" % folder})

        if path == "/api/personality/save":
            name = str(body.get("name", "")).strip()
            desc = str(body.get("description", "")).strip()
            activate = bool(body.get("activate", True))
            try:
                details = outputs.save_personality(
                    name=name,
                    description=desc,
                    set_as_active=activate,
                )
                return self._json(200, {"ok": True, "details": details, "active": outputs.get_active()})
            except Exception as exc:
                return self._json(400, {"ok": False, "error": str(exc)})

        if path == "/api/personality/delete":
            name = str(body.get("name", "")).strip()
            ok, msg = outputs.delete_personality(name)
            if ok:
                return self._json(200, {"ok": True, "message": msg, "active": outputs.get_active()})
            return self._json(400, {"ok": False, "error": msg})

        if path == "/api/chats/new":
            private = bool(body.get("private"))
            with LOCK:
                had_prev = bool(STATE.get("session_id"))
                reset_to_draft_session(private=private)
            if not private and had_prev:
                tdai_session_end()   # flush the previous session's pipeline
            return self._json(200, {"ok": True, "id": None, "draft": True})

        if path == "/api/chats/load":
            card = load_chat_session(str(body.get("id", "")))
            if not card:
                return self._json(404, {"error": "chat not found"})
            with LOCK:
                STATE["session_id"] = card["id"]
                STATE["chat_name"] = card.get("name")
                STATE["chat_name_source"] = card.get("name_source")
                STATE["history"] = card.get("history", [])
                STATE["turn"] = card.get("turns", 0)
                STATE["private"] = False
                _CAPTURED_TURN_TEXTS.clear()
                for m in STATE["history"]:
                    if m.get("role") == "user" and m.get("content"):
                        _CAPTURED_TURN_TEXTS.add(str(m["content"]).strip())
            return self._json(200, {"ok": True, "name": card.get("name"),
                                    "history": STATE["history"]})

        if path == "/api/chats/rename":
            sid = str(body.get("id", "")).strip()
            new_name = str(body.get("name", "")).strip()
            if not sid or not new_name:
                return self._json(400, {"error": "id and name are required"})
            with LOCK:
                ok = rename_chat_session(sid, new_name)
            if not ok:
                return self._json(404, {"error": "chat not found"})
            return self._json(200, {"ok": True,
                                    "chats": list_chat_sessions(),
                                    "current": STATE.get("session_id"),
                                    "name": STATE.get("chat_name")})

        if path == "/api/chats/delete":
            raw_ids = body.get("ids")
            sids = []
            if isinstance(raw_ids, list):
                sids.extend(str(x or "").strip() for x in raw_ids if str(x or "").strip())
            single_sid = str(body.get("id", "")).strip()
            if single_sid and single_sid not in sids:
                sids.append(single_sid)
            if not sids:
                return self._json(400, {"error": "id or ids[] is required"})
            with LOCK:
                was_current = STATE.get("session_id") in sids
                removed = delete_chat_sessions(sids)
                cur_sid = STATE.get("session_id")
                cur_name = STATE.get("chat_name")
                cur_hist = list(STATE.get("history", []))
            return self._json(200, {"ok": True,
                                    "removed": removed,
                                    "was_current": was_current,
                                    "chats": list_chat_sessions(),
                                    "current": cur_sid,
                                    "name": cur_name,
                                    "history": cur_hist})

        if path == "/api/chat":
            text = str(body.get("message", "")).strip()
            if not text:
                return self._json(400, {"error": "Empty message"})
            try:
                return self._json(200, do_chat(text))
            except Exception as e:
                return self._json(500, {"error": "Engine error: %s" % e})

        if path == "/api/chat/slash":
            cmd_line = str(body.get("command", body.get("message", ""))).strip()
            if not cmd_line:
                return self._json(400, {"error": "Empty command"})
            report = CHAT_ENGINE.execute_line(cmd_line, role=CallerRole.USER, source="API")
            status_code = 200 if report.ok else 400
            return self._json(status_code, {
                "ok": report.ok,
                "output": report.format_output(),
                "trailing_text": report.trailing_text,
                "results": [
                    {
                        "ok": r.ok,
                        "command": r.command,
                        "output": r.output,
                        "error_code": r.error_code,
                        "error_message": r.error_message,
                    }
                    for r in report.results
                ],
                "error": (
                    {
                        "code": report.parse_error.code,
                        "message": report.parse_error.message,
                        "position": report.parse_error.position,
                        "token": report.parse_error.token,
                    }
                    if report.parse_error else None
                ),
            })

        if path == "/api/chat/stream":
            text = str(body.get("message", "")).strip()
            if not text:
                return self._json(400, {"error": "Empty message"})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

            def sse(obj):
                self.wfile.write(("data: " + json.dumps(obj, ensure_ascii=False)
                                  + "\n\n").encode("utf-8"))
                self.wfile.flush()
            try:
                stream_chat(text, sse)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                pass   # user closed the tab or stopped stream — keep the log clean
            except Exception as e:
                try:
                    sse({"type": "error", "error": str(e)})
                except OSError:
                    pass
            return

        if path == "/api/engine/start":
            target_type = str(body.get("type") or body.get("mode") or "local").lower()
            try:
                if target_type == "local":
                    model = body.get("model")
                    st = switch_engine_local(model)
                    return self._json(200, {"ok": True, "status": st})
                elif target_type in ("api", "cloud"):
                    provider = body.get("provider", "gemini")
                    model = body.get("model")
                    key = body.get("key")
                    st = switch_engine_api(provider, model=model, api_key=key)
                    if st.get("running") and model:
                        try:
                            existing = get_api_key(provider)
                            if existing and existing.get("key"):
                                save_api_key(provider, existing["key"], model=model)
                        except Exception:
                            pass
                    return self._json(200, {"ok": True, "status": st})
                else:
                    return self._json(400, {"error": "type must be 'local' or 'api'"})
            except Exception as e:
                return self._json(500, {"error": str(e)})

        if path == "/api/engine/stop":
            try:
                st = stop_engine()
                return self._json(200, {"ok": True, "status": st})
            except Exception as e:
                return self._json(500, {"error": str(e)})

        if path == "/api/engine/keys":
            action = body.get("action", "save").lower()
            provider = body.get("provider")
            if not provider:
                return self._json(400, {"error": "provider is required"})
            if action == "save":
                key = body.get("key", "").strip()
                model = body.get("model")
                if not key:
                    return self._json(400, {"error": "key is required"})
                try:
                    save_api_key(provider, key, model)
                    st = auto_activate_all_apis(preferred_provider=provider.lower())
                    return self._json(200, {"ok": True, "keys": get_masked_keys(), "status": st})
                except Exception as e:
                    return self._json(400, {"error": str(e)})
            elif action == "delete":
                try:
                    delete_api_key(provider)
                    st = auto_activate_all_apis()
                    return self._json(200, {"ok": True, "keys": get_masked_keys(), "status": st})
                except Exception as e:
                    return self._json(400, {"error": str(e)})
            else:
                return self._json(400, {"error": "action must be 'save' or 'delete'"})

        if path == "/api/engine/context_window":
            try:
                size = int(body.get("size", DEFAULT_CONTEXT_WINDOW))
                size = max(MIN_CONTEXT_WINDOW, min(size, MAX_CONTEXT_WINDOW))
                with LOCK:
                    STATE["context_window_size"] = size
                    apply_message_context_window(STATE["history"], size)
                return self._json(200, {"ok": True, "context_window_size": size})
            except Exception as e:
                return self._json(400, {"error": str(e)})

        if path == "/api/tts":
            # text -> WAV (Piper, local). {text, voice?, speed?} — voice
            # omitted = auto by the text's language. Voice load/download on
            # first use may take seconds; the UI shows a speaking indicator.
            text = str(body.get("text", "")).strip()
            if not text:
                return self._json(400, {"error": "Empty text"})
            try:
                raw_speed = body.get("speed", 1.0)
                try:
                    speed_val = float(raw_speed) if raw_speed else 1.0
                except (ValueError, TypeError):
                    speed_val = 1.0
                audio_bytes = tts.speak(text,
                                        voice=body.get("voice") or None,
                                        speed=speed_val)
            except ValueError as e:
                return self._json(400, {"error": str(e)})
            except Exception as e:
                tts.TTS_LOG.warning("synthesis failed: %s", e)
                return self._json(503, {"error": "TTS unavailable: %s" % e})
            is_mp3 = audio_bytes[:3] == b"ID3" or (len(audio_bytes) >= 2 and audio_bytes[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"))
            ctype = "audio/mpeg" if is_mp3 else "audio/wav"
            return self._send(200, audio_bytes, ctype)

        if path == "/api/memories/delete":
            # delete from the UI → delete directly in memory-core
            # (/v2/atomic/delete); lifecycle/restore is managed by the
            # gateway's pipeline itself
            raw_ids = body.get("ids")
            if not isinstance(raw_ids, list) or not raw_ids:
                return self._json(400, {"error": "ids must be a non-empty list"})
            ids = [i for i in raw_ids if isinstance(i, str) and i]
            if not ids:
                return self._json(400, {"error": "invalid ids"})
            ok, err = tdai_delete_memories(ids)
            if not ok:
                return self._json(503, {"error": "memory-core not running: %s" % err})
            return self._json(200, {"ok": True, "removed": len(ids),
                                    "mode": "memory-core"})

        if path == "/api/reset":
            # body {"private": true} → newchat-PRIVATE: reset + disable memory
            # capture until reset back to normal ({"private": false / no body)
            private = bool(body.get("private"))
            with LOCK:
                had_prev = bool(STATE.get("session_id"))
                reset_to_draft_session(private=private)
            if had_prev:
                tdai_session_end()   # fire-and-forget: pipeline flush l0→l1
            return self._json(200, {"ok": True, "private": private, "draft": True})

        if path == "/api/shutdown":
            self._json(200, {"ok": True})
            threading.Timer(0.5, shutdown).start()
            return

        self._send(404, "not found", "text/plain")


MODELS = []


def already_running(port):
    """Is another Memory Assistant instance already listening on this port?"""
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/api/status" % port, timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def kill_orphan_engines():
    """
    Kill orphaned llama-server processes from a previous run (when the console
    is closed abruptly, python dies but its child llama-server survives →
    unowned RAM hog). Only kill processes whose command line contains this
    app's models/ folder.
    """
    escaped_models_dir = MODELS_DIR.replace("'", "''")
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" | "
          f"Where-Object {{ $_.CommandLine -like '*{escaped_models_dir}*' -or "
          "$_.CommandLine -like '*ProjectPAA*models*' -or "
          "$_.CommandLine -like '*memory-assistant*models*' -or "
          "$_.CommandLine -like '*MemoryAssistant*models*' } | "
          "ForEach-Object { Stop-Process -Id $_.ProcessId -Force }")
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                       capture_output=True, timeout=30)
    except Exception:
        pass


def shutdown():
    global ENGINE
    if CHAT_ENGINE:
        CHAT_ENGINE.shutdown()
    if ENGINE_MGR:
        ENGINE_MGR.stop()
    ENGINE = None
    os._exit(0)


class QuietThreadingHTTPServer(ThreadingHTTPServer):
    """Suppress noisy Windows socket abort tracebacks when browser cancels/reloads mid-flight."""
    daemon_threads = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionAbortedError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def main():
    global ENGINE, ENGINE_ERROR, SYSTEM_PROMPT, MODELS, CLOCK

    # trusted clock: web sync (offline → machine time + guard against going
    # backwards), monotonic tick, saves the milestone to disk every 5 minutes
    CLOCK = TrustedClock()
    atexit.register(CLOCK.save)

    def clock_loop():
        while True:
            time.sleep(300)
            CLOCK.resync()

    threading.Thread(target=clock_loop, daemon=True).start()

    # guard against UnicodeEncodeError when stdout is a pipe (background run)
    # instead of a console, and line_buffering so logs appear immediately
    # instead of sitting in the buffer
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except Exception:
            pass

    print("=" * 60)
    print("  Memory Assistant — Standby Engine & Cloud API Gateway")
    print("=" * 60)

    server_logger = get_logger("server_orchestrator")

    # if an instance is already running, just open the browser to it and exit
    for p in range(8787, 8797):
        if already_running(p):
            url = "http://127.0.0.1:%d" % p
            print("[!] App is already running at %s — opening browser." % url)
            webbrowser.open(url)
            return

    prof = load_profile()
    STATE["ai_name"] = prof["name"]
    STATE["user_name"] = prof["user"]

    try:
        with open(PROMPT_FILE, encoding="utf-8") as f:
            SYSTEM_PROMPT = f.read()
    except OSError:
        ENGINE_ERROR = "Could not read %s" % os.path.basename(PROMPT_FILE)
        print("[ERROR]", ENGINE_ERROR)

    # memory-core gateway: optional — without it chat still works
    # (capture/recall silently off), with it there is long-term memory
    mc_ok = ensure_memory_core()   # auto-starts gateway if not already running (run.bat-friendly)
    print("      Memory core     : %s (http://127.0.0.1:8420)"
          % ("running ✔ (auto-started if it was down)" if mc_ok
             else "NOT running — chat still works, without memory"))

    # restore latest chat session — reload or restart preserves conversation history
    saved = list_chat_sessions()
    cur = load_chat_session(saved[0]["id"]) if saved else None
    if cur:
        STATE["session_id"] = cur["id"]
        STATE["chat_name"] = cur.get("name")
        STATE["chat_name_source"] = cur.get("name_source")
        STATE["history"] = cur.get("history", [])
        STATE["turn"] = cur.get("turns", 0)
        print("      Chat session    : restored '%s' (%d turns)"
              % (cur.get("name") or "Untitled chat", STATE["turn"]))
    else:
        reset_to_draft_session()
        print("      Chat session    : draft ready (file created on first message)")

    MODELS = scan_models()
    kill_orphan_engines()
    configured_keys = load_api_keys()

    print("[*] Local GGUF models (%d detected):" % len(MODELS))
    if MODELS:
        for p in MODELS[:4]:
            print("        - %s (%.2f GB)" % (os.path.basename(p), os.path.getsize(p) / 1e9))
    else:
        print("        (No .gguf models found in models/ — Cloud APIs available)")

    print("[*] Cloud APIs configured:")
    if configured_keys:
        for prov, info in configured_keys.items():
            print("        - %s: model=%s (key: active)" % (prov.upper(), info.get("model", "")))
    else:
        print("        (None configured — add keys to 'API key/keys.txt' or via Web UI)")

    # Check MA_AUTO_START env var if user requested auto-loading
    if os.environ.get("MA_AUTO_START") and MODELS:
        chosen = MODELS[0]
        print("[!] MA_AUTO_START detected: Loading %s..." % os.path.basename(chosen))
        try:
            switch_engine_local(chosen)
            atexit.register(stop_engine)
            print("      Engine ready    :", ENGINE.base)
            print("      Model ID        :", ENGINE.model_id)
        except Exception as e:
            print("[ENGINE ERROR]", e)
    elif configured_keys:
        st = auto_activate_all_apis()
        print("      Cloud APIs Ready: All %d configured key(s) auto-activated (0%% VRAM)." % len(configured_keys))
        if ENGINE:
            print("      Active Model    : %s (%s)" % (st.get("model"), (st.get("provider") or "").upper()))
    else:
        print("      Fast launch: AI Engine is in STANDBY mode (0% VRAM).")
        print("      Activate a Local GGUF Model or Cloud API anytime from the Web UI.")

    port = 8787
    for _ in range(10):
        try:
            httpd = QuietThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            port += 1
    else:
        raise SystemExit("Could not find a free port for the web UI.")

    url = "http://127.0.0.1:%d" % port
    print()
    print("  Web Interface  :", url)
    print("  (Press Ctrl+C or close this window to exit)")
    print()

    # TTS voice preload (background, CPU-only) — first speaker click speaks
    # instantly instead of paying the ~4-10s ONNX warmup. Never downloads.
    threading.Thread(target=tts.warmup, daemon=True, name="tts-warmup").start()

    if not os.environ.get("MA_NO_BROWSER"):
        # Auto-open Web UI in default browser
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        shutdown()


if __name__ == "__main__":
    main()
