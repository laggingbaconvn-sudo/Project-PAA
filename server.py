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
        core/outputs.py         → personality folders + emotion slot that
                                  is OVERWRITTEN inside the system prompt
                                  every turn (stable position)
        core/emotionfunc.py     → the tanh emotion math behind that slot
        data/                   → runtime state (clock, logs)

FILE MAP (in order):
    1. Constants + MS_RESPONSE_FORMAT   grammar schema the model must obey
       (user_response + emotion_line: 8 emotion integers 0-100)
    2. TDAI memory-core client          capture / recall / session-end /
                                        list / delete — fire-and-forget:
                                        memory failures NEVER break chat
    3. Globals                          ENGINE, CLOCK, STATE (history,
                                        turn counter, private mode), LOCK
    4. Helpers                          model scanning, parse_user_response,
                                        ReplyStreamExtractor (incremental
                                        JSON string streamer), dump_parse_failure
    5. build_system_prompt              assembles: ms_prompt.txt + temporal
                                        block + emotion slot (via outputs.py,
                                        overwriting the previous position)
    6. Time layer                       TIME_QUESTION_RE, timed_user_text
                                        ([HH:MM] stamps), enforce_time_answer
                                        (deterministic time answers)
    7. Chat pipelines                   do_chat (blocking) and stream_chat
                                        (SSE): recall → generate → parse
                                        (1 retry) → time enforce → emotion
                                        feed → capture → history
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

from core.browser_channel import TrustedClock
from core.engine import Engine, free_port
from core import outputs  # personality folders + emotion slot injection (outputs.py)
from core import tts      # local text-to-speech (Piper, core/tts.py)

# ---------------------------------------------------------------- CONSTANTS + RESPONSE GRAMMAR

ROOT = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
WEB_DIR = os.path.join(ROOT, "web")
MODELS_DIR = os.path.join(ROOT, "models")
PROMPT_FILE = os.path.join(ROOT, "ms_prompt.txt")
DATA_DIR = os.path.join(ROOT, "data")
ENGINE_LOG = os.path.join(DATA_DIR, "engine.log")
PARSE_FAIL_LOG = os.path.join(DATA_DIR, "parse_failures.log")

MAX_HISTORY = 20          # keep the 20 most recent messages in context
MAX_TOKENS = 900          # was 700 — user wanted longer replies (requested 26/09)

# Force the model to emit JSON with the right shape using llama.cpp grammar —
# eliminates the "object instead of array" worry entirely. The parser is kept
# as a safety net.
# emotion_line: OBJECT of 8 emotion axes, each axis a SIGNED integer -100..100
# (bipolar — negative = the axis' bad side; the calibration in ms_prompt.txt
# teaches the model this convention; emotionfunc.py computes on it directly).
MS_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "ms_output",
        "schema": {
            "type": "object",
            "properties": {
                "user_response": {"type": "string"},
                "emotion_line": {
                    "type": "object",
                    "properties": {
                        "Mood":     {"type": "integer", "minimum": -100, "maximum": 100},
                        "Trust":    {"type": "integer", "minimum": -100, "maximum": 100},
                        "Calm":     {"type": "integer", "minimum": -100, "maximum": 100},
                        "Dom":      {"type": "integer", "minimum": -100, "maximum": 100},
                        "Tease":    {"type": "integer", "minimum": -100, "maximum": 100},
                        "Possess":  {"type": "integer", "minimum": -100, "maximum": 100},
                        "Energy":   {"type": "integer", "minimum": -100, "maximum": 100},
                        "Guilt":    {"type": "integer", "minimum": -100, "maximum": 100},
                    },
                    "required": ["Mood", "Trust", "Calm", "Dom", "Tease",
                                 "Possess", "Energy", "Guilt"],
                },
            },
            "required": ["user_response", "emotion_line"],
        },
    },
}

# ---------------------------------------------------------------- memory-core

TDAI_BASE = "http://127.0.0.1:8420"      # memory-core gateway (MemoryCore)
TDAI_SESSION = "memory-assistant"        # fixed session_key for this app
TDAI_MAX_FACTS = 8                       # cap on facts injected per turn (protects the 4096 ctx)
TDAI_MAX_FACT_CHARS = 400                # cap on the length of each fact
TDAI_LOG = logging.getLogger("tdai")


def _tdai_post(path, payload, timeout=10):
    """POST JSON to the memory-core gateway, return the parsed dict. Raises on error."""
    req = urllib.request.Request(
        TDAI_BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def tdai_capture(user_text, assistant_text):
    """
    Push one conversation turn into memory-core (L0 + extraction pipeline
    running in the background). Fire-and-forget: daemon thread + try/except —
    broken memory must NEVER kill chat. Raw text (NOT wrapped in [HH:MM] —
    the pipeline attaches timestamps itself).
    """
    if STATE.get("private"):
        return   # newchat-PRIVATE: capture nothing at all
    def _job():
        try:
            _tdai_post("/capture", {
                "user_content": user_text,
                "assistant_content": assistant_text,
                "session_key": TDAI_SESSION,
            }, timeout=10)
        except Exception as e:
            TDAI_LOG.warning("capture failed: %s", e)
    threading.Thread(target=_job, daemon=True).start()


def tdai_session_end():
    """Tell the pipeline to flush (l0→l1) for the session — called on /api/reset. Fire-and-forget."""
    def _job():
        try:
            _tdai_post("/session/end", {"session_key": TDAI_SESSION}, timeout=60)
        except Exception as e:
            TDAI_LOG.warning("session/end failed: %s", e)
    threading.Thread(target=_job, daemon=True).start()


def tdai_recall(query):
    """
    Fetch relevant memory facts for this chat turn. Returns a list of texts
    (possibly empty). Gateway down / error → silently [] (recall must never
    kill chat). Sources: /recall (context assembled by the framework) +
    /search/memories (L1 BM25).
    """
    facts = []

    def _push(s):
        s = re.sub(r"\s+", " ", str(s)).strip()[:TDAI_MAX_FACT_CHARS]
        if s and s not in facts:
            facts.append(s)

    # 1) /recall — needs BOTH query and session_key (handleRecall requires both);
    #    response: {context, strategy, memory_count, code, message}. context is
    #    a block the framework assembles (persona/scene…) — filter out the
    #    boilerplate tools guide.
    try:
        resp = _tdai_post("/recall", {"query": query, "session_key": TDAI_SESSION},
                          timeout=15)
        if isinstance(resp, dict):
            ctx = resp.get("context")
            if isinstance(ctx, str) and ctx.strip():
                ctx = re.sub(r"<memory-tools-guide>.*?</memory-tools-guide>", "",
                             ctx, flags=re.S).strip()
                if ctx:
                    _push(ctx)
    except Exception as e:
        TDAI_LOG.debug("recall /recall failed: %s", e)

    # 2) /search/memories — BM25 over the L1 store, returns pre-formatted text:
    #    "Found N matching memories:" + each entry "- **[type]** …\n  content".
    try:
        resp = _tdai_post("/search/memories", {"query": query, "limit": 5},
                          timeout=15)
        if isinstance(resp, dict) and resp.get("total"):
            text = resp.get("results")
            if isinstance(text, str):
                for line in text.splitlines():
                    s = line.strip()
                    if not s or s.startswith("Found ") or s.startswith("- **["):
                        continue        # skip the formatter's header + metadata lines
                    _push(s)
    except Exception as e:
        TDAI_LOG.debug("recall /search/memories failed: %s", e)

    return facts[:TDAI_MAX_FACTS]


def tdai_list_memories(limit=100):
    """
    List L1 memories via the gateway's management API (/v2/atomic/query — needs
    Bearer + x-tdai-service-id headers; standalone mode does not check values).
    The API caps at 100 items/page, so fetch multiple pages if needed. Returns
    (entries, total, error). READ-ONLY — never writes directly into the
    gateway's DB.
    """
    headers = {"Content-Type": "application/json",
               "Authorization": "Bearer local",
               # serviceId "default" = the core's original DB (same store as
               # /capture) — a different serviceId creates its own separate,
               # empty DB instance.
               "x-tdai-service-id": "default"}
    try:
        entries, total, offset = [], 0, 0
        while True:
            page = max(1, min(limit - offset, 100))
            req = urllib.request.Request(
                TDAI_BASE + "/v2/atomic/query",
                data=json.dumps({"limit": page, "offset": offset}).encode("utf-8"),
                headers=headers, method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as r:
                resp = json.loads(r.read().decode("utf-8", "replace"))
            data = resp.get("data") or {}
            items = data.get("items") or []
            total = int(data.get("total") or 0)
            for it in items:
                entries.append({
                    "id": it.get("id") or "",
                    "text": it.get("content") or "",
                    "tag": (it.get("type") or "?").upper(),
                    "status": "active",
                    "selected_at": it.get("updated_at") or it.get("created_at") or "",
                })
            offset += len(items)
            # got the requested amount, ran out of data, or hit the 1000 safety cap → stop
            if not items or offset >= min(limit, total) or offset >= 1000:
                break
        entries.sort(key=lambda e: e["selected_at"], reverse=True)
        return entries, total, None
    except Exception as e:
        return [], 0, str(e)


def tdai_delete_memories(ids):
    """Delete memories via the gateway (/v2/atomic/delete). Returns (ok, error)."""
    try:
        req = urllib.request.Request(
            TDAI_BASE + "/v2/atomic/delete",
            data=json.dumps({"ids": ids}).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer local",
                     # "default" = the core's original DB — same store as /capture
                     "x-tdai-service-id": "default"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            resp = json.loads(r.read().decode("utf-8", "replace"))
        if resp.get("code") not in (0, None):
            return False, resp.get("message") or "delete failed"
        return True, None
    except Exception as e:
        return False, str(e)


def ensure_memory_core():
    """
    Auto-start the TDAI memory-core gateway when it is not running, so a
    plain `run.bat` gets FULL memory without touching the launcher or a
    terminal. Spawns Node detached (log -> data/memory-core.log) and waits
    up to ~30s for /health. Returns True when the gateway is reachable.
    """
    try:
        with urllib.request.urlopen(TDAI_BASE + "/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        pass
    mc = os.path.join(os.path.dirname(ROOT), "MemoryCore")
    if not os.path.isdir(os.path.join(mc, "src", "gateway")):
        return False
    log = open(os.path.join(DATA_DIR, "memory-core.log"), "ab")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    subprocess.Popen(["node", "--import", "tsx", "src/gateway/server.ts"],
                     cwd=mc, stdout=log, stderr=subprocess.STDOUT,
                     creationflags=flags)
    for _ in range(20):
        time.sleep(1.5)
        try:
            with urllib.request.urlopen(TDAI_BASE + "/health", timeout=3) as r:
                return r.status == 200
        except Exception:
            continue
    return False


# ------------------------------------------------------------- chat sessions
# Mỗi cuộc trò chuyện = một file chats/<id>.json. Reload trang / restart
# server đều KHÔI PHỤC được hội thoại; New chat tạo mục mới, AI tự đặt tên.

CHATS_DIR = os.path.join(ROOT, "chats")


def _chat_path(sid):
    return os.path.join(CHATS_DIR, sid + ".json")


def new_session_id():
    return "s_" + datetime.now().strftime("%Y%m%d_%H%M%S")


def save_chat_session():
    """Lưu phiên hiện tại sau mỗi lượt (private thì bỏ qua — đúng tính năng)."""
    if STATE.get("private"):
        return
    os.makedirs(CHATS_DIR, exist_ok=True)
    if not STATE.get("session_id"):
        STATE["session_id"] = new_session_id()
    card = {"id": STATE["session_id"],
            "name": STATE.get("chat_name"),
            "turns": STATE["turn"],
            "history": STATE["history"],
            "updated_at": datetime.now().isoformat(timespec="seconds")}
    with open(_chat_path(STATE["session_id"]), "w", encoding="utf-8") as f:
        json.dump(card, f, ensure_ascii=False, indent=1)


def list_chat_sessions():
    out = []
    if os.path.isdir(CHATS_DIR):
        for fn in sorted(os.listdir(CHATS_DIR)):
            if not fn.endswith(".json"):
                continue
            try:
                with open(os.path.join(CHATS_DIR, fn), encoding="utf-8") as f:
                    c = json.load(f)
                out.append({"id": c["id"],
                            "name": c.get("name") or "Untitled chat",
                            "turns": c.get("turns", 0),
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


def start_new_session():
    STATE["session_id"] = new_session_id()
    STATE["chat_name"] = None
    STATE["history"] = []
    STATE["turn"] = 0
    save_chat_session()


def maybe_autoname():
    """AI tự đặt tên mục (chạy nền 1 lần khi đủ 2 lượt, private bỏ qua)."""
    if STATE.get("chat_name") or STATE["turn"] < 2 or STATE.get("private"):
        return
    def _job():
        try:
            tail = json.dumps(STATE["history"][-6:], ensure_ascii=False)[:1500]
            name = ENGINE.chat([
                {"role": "system", "content": (
                    "Name this conversation in 3-6 words, in the same language "
                    "the user used. Reply with ONLY the name — no quotes, no "
                    "punctuation at the end, no explanations.")},
                {"role": "user", "content": tail},
            ], temperature=0.4, max_tokens=40, frequency_penalty=0.0,
               response_format=None)
            name = name.strip("\"'\n\r").strip()[:48]
            if name:
                STATE["chat_name"] = name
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

ENGINE = None
ENGINE_ERROR = None
SYSTEM_PROMPT = ""
CLOCK = None             # TrustedClock — trusted clock (browser_channel.py)

STATE = {"history": [], "turn": 0, "private": False,
        "session_id": None, "chat_name": None}
LOCK = threading.Lock()   # the engine handles only one chat turn at a time


# ---------------------------------------------------------------- HELPERS

def scan_models():
    """Scan the models/ folder — every .gguf file except mmproj (aux vision file)."""
    found = []
    for dirpath, _, files in os.walk(MODELS_DIR):
        for f in files:
            if f.lower().endswith(".gguf") and not f.lower().startswith("mmproj"):
                p = os.path.join(dirpath, f)
                found.append((os.path.getsize(p), p))
    found.sort(reverse=True)          # the real model is almost always the largest file
    return [p for _, p in found]


def parse_user_response(raw):
    """
    Tolerant parser for the model's output. Returns (user_response, ok,
    emotion_line) — emotion_line is the 8-axis emotion form the model updates
    itself (may be None; outputs.py handles the fallback).
    """
    s = raw.strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S).strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```\s*$", "", s)

    obj = None
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        i, j = s.find("{"), s.rfind("}")
        if i != -1 and j > i:
            try:
                obj = json.loads(s[i:j + 1])
            except json.JSONDecodeError:
                obj = None

    if isinstance(obj, dict):
        resp = obj.get("user_response")
        emo = obj.get("emotion_line")
        if isinstance(resp, str) and resp.strip():
            return resp, True, (emo if isinstance(emo, (str, dict)) else None)
    if isinstance(raw, str) and raw.strip() and not s.startswith("{"):
        return raw.strip(), False, None   # JSON unparseable — the caller decides
    return None, False, None


class ReplyStreamExtractor:
    """
    Extract `user_response` from the INCREMENTAL JSON stream. feed() takes
    each delta and returns the newly decodable portion of text (unescapes
    \\n, \\" and \\uXXXX — even when a sequence is cut mid-way). raw() gives
    the whole raw text for parse_user_response to process at the end of the
    turn.
    """

    def __init__(self):
        self._raw = []
        self._buf = ""
        self._stage = "search"   # search → colon → open_quote → in_string → done
        self._esc = False
        self._uni = ""
        self._hi = 0             # high surrogate waiting for its low (pairing emoji)

    @property
    def raw(self):
        return "".join(self._raw)

    @property
    def done(self):
        """True once the closing quote of user_response has been seen (reply finalized)."""
        return self._stage == "done"

    def feed(self, delta):
        self._raw.append(delta)
        if self._stage == "done":
            return ""
        self._buf += delta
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
                    # pair surrogate pairs (emoji \uD83D\uDE00) — emitting a lone
                    # surrogate makes json.dumps(...).encode("utf-8") at the SSE
                    # layer die mid-turn (UnicodeEncodeError) — confirmed during review
                    if cp is None:
                        pass
                    elif 0xD800 <= cp <= 0xDBFF:
                        self._hi = cp
                    elif 0xDC00 <= cp <= 0xDFFF:
                        if self._hi:
                            emitted.append(chr(0x10000 + ((self._hi - 0xD800) << 10)
                                               + (cp - 0xDC00)))
                            self._hi = 0
                        # low without a preceding high → drop (cannot be encoded)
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
    base = SYSTEM_PROMPT + "\n\n---\n\n" + temporal
    # emotion slot: the active personality folder injects (1) the CHARACTER
    # block — so the AI knows who it is playing — and (2) the live emotion
    # line, OVERWRITING the exact old position (outputs.py handles everything —
    # an emotion error must not kill chat)
    try:
        desc = outputs.get_active_description()
        base = outputs.inject_character(base, desc)
        line = outputs.build_emotion_line()
        base = outputs.inject_into_system_prompt(base, line)
    except Exception as exc:
        logging.getLogger("server").warning("emotion slot skipped: %s", exc)
    return base


# ---------------------------------------------------------------- TIME LAYER

TIME_QUESTION_RE = re.compile(
    r"what time\b|time is it\b|current time\b|what'?s the time|what day\b|"
    r"what'?s the date|today'?s date|how late\b"
    r"|mấy giờ|bao nhiêu giờ|giờ hiện tại|thời gian|ngày mấy|hôm nay ngày|"
    r"thứ mấy|hôm nay thứ",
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
    contain the current time → replace it with the standard template. A 2B
    model sometimes still parrots an old time despite the directive; the
    correct time naturally always wins (philosophy: the framework handles
    facts, the model handles language). Returns (new_response, was_replaced).
    """
    if not time_question or CLOCK is None:
        return response, False
    t = CLOCK.short_time()
    if re.search(r"\b%s\b" % re.escape(t), response):
        return response, False
    now_dt = datetime.fromtimestamp(CLOCK.now())
    vi = bool(re.search(r"[ăâđêôơưáàảãạấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]",
                        user_text.lower()))
    if vi:
        wd = ["thứ Hai", "thứ Ba", "thứ Tư", "thứ Năm", "thứ Sáu", "thứ Bảy", "Chủ nhật"][now_dt.weekday()]
        response = "Bây giờ là %s (UTC+7), %s, %s nhé." % (
            t, wd, now_dt.strftime("%Y-%m-%d"))
    else:
        response = "It's %s (UTC+7), %s right now." % (t, now_dt.strftime("%A, %Y-%m-%d"))
    return response, True


def _build_messages(user_text, time_question):
    """system prompt + history + (recall memory) + user message with a time stamp."""
    messages = [{"role": "system", "content": build_system_prompt()}] + STATE["history"]
    facts = tdai_recall(user_text)     # gateway down → silently []
    if facts:
        messages.append({"role": "system", "content": _memory_message(facts)})
    messages.append({"role": "user", "content": timed_user_text(user_text, time_question)})
    return messages


# ---------------------------------------------------------------- CHAT PIPELINES

def do_chat(user_text):
    """One full chat turn: recall memory → call the model → parse JSON →
    retry once on bad format → capture the turn into memory-core (fire-and-forget)."""
    time_question = is_time_question(user_text)
    with LOCK:
        messages = _build_messages(user_text, time_question)
        # temperature 0.7 for a natural voice; the grammar constraint forces the
        # correct JSON shape at the engine layer; if JSON still fails there is
        # the retry mechanism below
        raw = ENGINE.chat(messages, temperature=0.7, max_tokens=MAX_TOKENS,
                          response_format=MS_RESPONSE_FORMAT)
        response, ok, emo_raw = parse_user_response(raw)
        retried = False
        raw2 = None

        if not ok:
            # model broke format → nudge it once, then let it fix itself
            retried = True
            messages += [
                {"role": "assistant", "content": raw[-800:]},
                {"role": "user", "content": (
                    "Your previous output was not pure JSON. Re-output EXACTLY ONE "
                    "JSON object in the required format, with nothing outside the JSON."
                )},
            ]
            raw2 = ENGINE.chat(messages, temperature=0.3, max_tokens=MAX_TOKENS,
                               response_format=MS_RESPONSE_FORMAT)
            response, ok, emo_raw = parse_user_response(raw2)

        if response is None:
            # user_response unreadable → treat as an invalid payload:
            # do NOT capture this turn (per spec: never fabricate a reply)
            ok = False
            response = ("⚠ Model returned malformed JSON after 2 attempts — nothing "
                        "from this turn was saved to memory"
                        " (raw output written to parse_failures.log).")

        # final deterministic layer: asked the time but reply is wrong/missing it → replace with the template
        time_overridden = False
        if ok and time_question:
            response, time_overridden = enforce_time_answer(user_text, response, True)

        # emotion: prefer the emotion_line field from the JSON (grammar forces
        # it to be present); if the model did not emit the bare form in the
        # reply, fall back to extracting it from the text
        emotion_line = None
        if ok:
            try:
                if emo_raw:
                    emotion_line = outputs.parse_model_emotion(emo_raw)
                if emotion_line is None:
                    response, emotion_line = outputs.extract_and_feed(response)
            except Exception as exc:
                logging.getLogger("server").warning("emotion feed skipped: %s", exc)

        if not ok:
            dump_parse_failure(user_text, raw, raw2 if retried else None)

        STATE["history"].append({"role": "user", "content": user_text})
        STATE["history"].append({"role": "assistant", "content": response})
        del STATE["history"][:-MAX_HISTORY]
        STATE["turn"] += 1

        if ok:
            tdai_capture(user_text, response)
        save_chat_session()
        maybe_autoname()   # fire-and-forget, non-blocking
        return {
            "reply": response,
            "memories": [],          # TDAI pipeline extracts in the background — no longer per-turn
            "parse_ok": ok,
            "retried": retried,
            "time_overridden": time_overridden,
            "private": bool(STATE.get("private")),
            "turn": STATE["turn"],
        }


def stream_chat(user_text, sse):
    """
    One STREAMING chat turn: the reply streams out delta by delta via
    sse({"type":"delta"}), finally sse({"type":"done"}) carries the same
    payload as /api/chat. If the streamed turn has a bad format → retry
    without streaming as before (the client replaces the in-flight text with
    the final reply from the done event).
    """
    with LOCK:
        time_question = is_time_question(user_text)
        messages = _build_messages(user_text, time_question)
        extractor = ReplyStreamExtractor()
        reply_done_sent = False
        for delta in ENGINE.chat_stream(messages, temperature=0.7,
                                        max_tokens=MAX_TOKENS,
                                        response_format=MS_RESPONSE_FORMAT):
            piece = extractor.feed(delta)
            if piece:
                sse({"type": "delta", "text": piece})
            # reply finalized → notify the client IMMEDIATELY (only user_response
            # is left in the schema, so this is also when the model stops
            # generating text)
            if not reply_done_sent and extractor.done:
                reply_done_sent = True
                sse({"type": "reply_done"})
        raw = extractor.raw
        response, ok, emo_raw = parse_user_response(raw)
        retried = False
        raw2 = None
        if not ok:
            retried = True
            messages += [
                {"role": "assistant", "content": raw[-800:]},
                {"role": "user", "content": (
                    "Your previous output was not pure JSON. Re-output EXACTLY ONE "
                    "JSON object in the required format, with nothing outside the JSON."
                )},
            ]
            raw2 = ENGINE.chat(messages, temperature=0.3, max_tokens=MAX_TOKENS,
                               response_format=MS_RESPONSE_FORMAT)
            response, ok, emo_raw = parse_user_response(raw2)
        if response is None:
            ok = False
            response = ("⚠ Model returned malformed JSON after 2 attempts — nothing "
                        "from this turn was saved to memory"
                        " (raw output written to parse_failures.log).")

        # final deterministic layer (same as do_chat)
        time_overridden = False
        if ok and time_question:
            response, time_overridden = enforce_time_answer(user_text, response, True)

        # emotion: prefer the emotion_line field from the JSON; fall back to extracting it from the text
        emotion_line = None
        if ok:
            try:
                if emo_raw:
                    emotion_line = outputs.parse_model_emotion(emo_raw)
                if emotion_line is None:
                    response, emotion_line = outputs.extract_and_feed(response)
            except Exception as exc:
                logging.getLogger("server").warning("emotion feed skipped: %s", exc)

        if not ok:
            dump_parse_failure(user_text, raw, raw2 if retried else None)

        STATE["history"].append({"role": "user", "content": user_text})
        STATE["history"].append({"role": "assistant", "content": response})
        del STATE["history"][:-MAX_HISTORY]
        STATE["turn"] += 1

        if ok:
            tdai_capture(user_text, response)
        save_chat_session()
        maybe_autoname()   # fire-and-forget, non-blocking

        sse({"type": "done", "reply": response, "memories": [],
             "parse_ok": ok, "retried": retried,
             "time_overridden": time_overridden,
             "private": bool(STATE.get("private")), "turn": STATE["turn"]})


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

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
            return self._json(200, {"id": STATE.get("session_id"),
                                    "name": STATE.get("chat_name"),
                                    "history": STATE["history"],
                                    "private": bool(STATE.get("private"))})
        elif path == "/api/personalities":
            # list of personality folders for the picker button in the drawer
            return self._json(200, {"personalities": outputs.list_personalities()})
        elif path == "/api/time":
            # trusted clock for the UI (client ticks 1s between polls)
            if CLOCK is None:
                return self._json(503, {"error": "clock not ready"})
            return self._json(200, CLOCK.info())
        elif path == "/api/status":
            model_name = os.path.basename(ENGINE.model_path) if ENGINE else None
            self._json(200, {
                "running": ENGINE is not None,
                "error": ENGINE_ERROR,
                "model": model_name,
                "models_available": [os.path.basename(p) for p in MODELS],
                "turns": STATE["turn"],
                "memories_total": 0,   # TDAI pipeline — counted via /api/memories
                "private": bool(STATE.get("private")),
            })
        elif path == "/api/models":
            # list every model file in models/ for the vault UI (AI chip) —
            # fresh scan on each call, not relying on the MODELS snapshot
            # taken at startup
            active = os.path.basename(ENGINE.model_path) if ENGINE else None
            files, ignored = [], []
            for dirpath, _, names in os.walk(MODELS_DIR):
                for n in sorted(names):
                    p = os.path.join(dirpath, n)
                    low = n.lower()
                    if low.endswith(".gguf") and not low.startswith("mmproj"):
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

        if path == "/api/personality":
            # pick the working personality folder (its output feeds the prompt)
            folder = str(body.get("folder", ""))
            if outputs.set_active(folder):
                return self._json(200, {"ok": True, "active": folder})
            return self._json(400, {"error": "unknown folder: %s" % folder})

        if path == "/api/chats/new":
            private = bool(body.get("private"))
            with LOCK:
                STATE["private"] = private
                start_new_session()
            if not private:
                tdai_session_end()   # flush the previous session's pipeline
            return self._json(200, {"ok": True, "id": STATE["session_id"]})

        if path == "/api/chats/load":
            card = load_chat_session(str(body.get("id", "")))
            if not card:
                return self._json(404, {"error": "chat not found"})
            with LOCK:
                STATE["session_id"] = card["id"]
                STATE["chat_name"] = card.get("name")
                STATE["history"] = card.get("history", [])
                STATE["turn"] = card.get("turns", 0)
            return self._json(200, {"ok": True, "name": card.get("name"),
                                    "history": STATE["history"]})

        if path == "/api/chat":
            text = str(body.get("message", "")).strip()
            if not text:
                return self._json(400, {"error": "Empty message"})
            if ENGINE is None:
                return self._json(503, {"error": ENGINE_ERROR or "Engine not ready"})
            try:
                return self._json(200, do_chat(text))
            except Exception as e:
                return self._json(500, {"error": "Engine error: %s" % e})

        if path == "/api/chat/stream":
            text = str(body.get("message", "")).strip()
            if not text:
                return self._json(400, {"error": "Empty message"})
            if ENGINE is None:
                return self._json(503, {"error": ENGINE_ERROR or "Engine not ready"})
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
            except (BrokenPipeError, ConnectionAbortedError):
                pass   # user closed the tab mid-stream — fine, keep the log clean
            except Exception as e:
                try:
                    sse({"type": "error", "error": "Engine error: %s" % e})
                except OSError:
                    pass
            return

        if path == "/api/tts":
            # text -> WAV (Piper, local). {text, voice?, speed?} — voice
            # omitted = auto by the text's language. Voice load/download on
            # first use may take seconds; the UI shows a speaking indicator.
            text = str(body.get("text", "")).strip()
            if not text:
                return self._json(400, {"error": "Empty text"})
            try:
                wav = tts.speak(text,
                                voice=body.get("voice") or None,
                                speed=body.get("speed") or 1.0)
            except ValueError as e:
                return self._json(400, {"error": str(e)})
            except Exception as e:
                tts.TTS_LOG.warning("synthesis failed: %s", e)
                return self._json(503, {"error": "TTS unavailable: %s" % e})
            return self._send(200, wav, "audio/wav")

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
                STATE["history"].clear()
                STATE["turn"] = 0
                STATE["private"] = private
                start_new_session()   # New chat = mục mới trong danh sách
            tdai_session_end()   # fire-and-forget: pipeline flush l0→l1
            return self._json(200, {"ok": True, "private": private})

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
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" | "
          "Where-Object { $_.CommandLine -like '*memory-assistant*models*' -or "
          "$_.CommandLine -like '*MemoryAssistant*models*' } | "
          "ForEach-Object { Stop-Process -Id $_.ProcessId -Force }")
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                       capture_output=True, timeout=30)
    except Exception:
        pass


def shutdown():
    if ENGINE:
        ENGINE.stop()
    os._exit(0)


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

    print("=" * 56)
    print("  Memory Assistant — local AI with long-term memory")
    print("=" * 56)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    # if an instance is already running, just open the browser to it and exit
    for p in range(8787, 8797):
        if already_running(p):
            url = "http://127.0.0.1:%d" % p
            print("[!] App is already running at %s — just opening the browser, not loading the model again." % url)
            webbrowser.open(url)
            return

    try:
        with open(PROMPT_FILE, encoding="utf-8") as f:
            SYSTEM_PROMPT = f.read()
    except OSError:
        ENGINE_ERROR = "Could not read ms_prompt.txt"
        print("[ERROR]", ENGINE_ERROR)

    # memory-core gateway: optional — without it chat still works
    # (capture/recall silently off), with it there is long-term memory
    mc_ok = ensure_memory_core()   # tự bật gateway nếu chưa chạy (run.bat-friendly)
    print("      Memory core     : %s (http://127.0.0.1:8420)"
          % ("running ✔ (auto-started if it was down)" if mc_ok
             else "NOT running — chat still works, without memory"))

    # khôi phục phiên chat gần nhất — reload trang/restart không mất hội thoại
    saved = list_chat_sessions()
    cur = load_chat_session(saved[0]["id"]) if saved else None
    if cur:
        STATE["session_id"] = cur["id"]
        STATE["chat_name"] = cur.get("name")
        STATE["history"] = cur.get("history", [])
        STATE["turn"] = cur.get("turns", 0)
        print("      Chat session    : restored '%s' (%d turns)"
              % (cur.get("name") or "Untitled chat", STATE["turn"]))
    else:
        start_new_session()

    MODELS = scan_models()
    if not MODELS:
        ENGINE_ERROR = ("No model found in the models/ folder. "
                        "Drop a .gguf file in there and run again.")
        print("[ERROR]", ENGINE_ERROR)
    else:
        kill_orphan_engines()   # clean up llama-server corpses from the previous run if any
        chosen = MODELS[0]
        print("[1/2] Models found in models/:")
        for p in MODELS:
            tag = "  ← in use" if p == chosen else ""
            print("      - %s (%.2f GB)%s" % (os.path.basename(p),
                                              os.path.getsize(p) / 1e9, tag))
        print("[2/2] Loading model (first time may take ~30-60 seconds)...")
        eng = None
        for attempt in (1, 2):   # 2nd attempt guards against losing the port race
            try:
                eng = Engine(chosen, ctx_size=8192, threads=4, log_file=ENGINE_LOG)
                eng.start()
                break
            except RuntimeError as e:
                if eng:
                    eng.stop()
                if attempt == 2:
                    ENGINE_ERROR = str(e)
                    print("[ENGINE ERROR]", e)
                    break
                print("[!] Engine died on startup (%s) — retrying on a different port..." % e)
        if eng is not None and ENGINE_ERROR is None:
            ENGINE = eng
            atexit.register(eng.stop)
            print("      Engine ready    :", eng.base)
            print("      Model ID        :", eng.model_id)

    port = 8787
    for _ in range(10):
        try:
            httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            port += 1
    else:
        raise SystemExit("Could not find a free port for the web UI.")

    url = "http://127.0.0.1:%d" % port
    print()
    print("  Chat interface :", url)
    print("  (Ctrl+C or close this window to stop the app)")
    print()

    # TTS voice preload (background, CPU-only) — first speaker click speaks
    # instantly instead of paying the ~4-10s ONNX warmup. Never downloads.
    threading.Thread(target=tts.warmup, daemon=True, name="tts-warmup").start()

    if ENGINE is not None:
        # Warmup: burn one tiny request with the exact system prompt to warm
        # the KV cache before the user's first message (saves ~30s of
        # prompt-eval on the first turn)
        def warmup():
            try:
                ENGINE.chat([{"role": "system", "content": build_system_prompt()},
                             {"role": "user", "content": "ping"}], max_tokens=1)
                print("      KV cache warmed ✔")
            except Exception as e:
                print("      (warmup skipped: %s)" % e)
        threading.Timer(0.5, warmup).start()
        if not os.environ.get("MA_NO_BROWSER"):
            # MA_NO_BROWSER=1 → do not auto-open a tab (useful for background runs / frequent restarts)
            threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        shutdown()


if __name__ == "__main__":
    main()
