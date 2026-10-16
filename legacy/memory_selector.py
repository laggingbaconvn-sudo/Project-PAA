# -*- coding: utf-8 -*-
"""
memory_selector.py — Stage 2: SELECT (chọn lọc + gắn tag).

Vị trí trong pipeline 3 tầng:

    Stage 1 CAPTURE  → memory_selector_input.txt   (đã có)
    Stage 2 SELECT   ← MODULE NÀY: lọc junk + gắn tag
                       → memory_store.jsonl
    Stage 3 MANAGE   → dedup/merge/TTL/xóa (sau này tiêu thụ store)

Hai lớp chọn lọc:
    1. DETERMINISTIC (code, chạy trước, miễn phí): greeting-quote, time-claim,
       meta-line, AI-voice, cảm xúc nhất thời, duplicate chính xác,
       near-duplicate (overlap token ≥ 0.85 — bắt biến thể cơ học của cùng
       fact), và tag-correction (dòng giọng user luôn về USER_DATA).
       Ranh giới: duplicate NGỮ NGHĨA ("goes live" ≡ "launch scheduled" cùng
       một ngày) nằm ngoài khả năng token — lớp 2 lo, dứt điểm là việc của
       Stage 3 MANAGE (thiết kế sẵn).
    2. LLM JUDGMENT (batch, grammar-constrained): keep/reject + tag
       USER_DATA / KNOWLEDGE — theo selector_prompt.txt (user sửa được).
       Store (tối đa 80 entry mới nhất) được đưa vào context để model có cơ
       sở phán duplicate với memory hiện có. Mỗi batch có 1 lần retry;
       coverage < 50% coi như batch hỏng.

Mọi quyết định được ghi vào selection_log.jsonl để audit (triết lý 3 tầng:
cái bị loại vẫn xem lại được).

Chạy độc lập để test:   python memory_selector.py
Qua app đang chạy:      POST /api/select
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from datetime import datetime

logger = logging.getLogger("memory_selector")

ROOT = os.path.dirname(os.path.abspath(__file__))
QUEUE_FILE = os.path.join(ROOT, "memory_selector_input.txt")
STORE_FILE = os.path.join(ROOT, "memory_store.jsonl")
AUDIT_FILE = os.path.join(ROOT, "selection_log.jsonl")
PROMPT_FILE = os.path.join(ROOT, "selector_prompt.txt")

BATCH_SIZE = 20          # candidate / lần gọi LLM
CLASSIFY_TEMP = 0.1      # phán xét cần deterministic, không cần sáng tạo
MAX_STORE_SHOWN = 80     # entry store mới nhất đưa vào context classify

TAG_USER = "USER_DATA"
TAG_KNOWLEDGE = "KNOWLEDGE"

CLASSIFY_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "selector_verdicts",
        "schema": {
            "type": "object",
            "properties": {
                "results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "i": {"type": "integer"},
                            "keep": {"type": "boolean"},
                            "tag": {"type": "string",
                                    "enum": [TAG_USER, TAG_KNOWLEDGE]},
                        },
                        "required": ["i", "keep", "tag"],
                    },
                }
            },
            "required": ["results"],
        },
    },
}

# ---------------------------------------------------------------------------
# Lớp 1 — deterministic filters (precision-first: chỉ bắt chắc chắn là rác)
# ---------------------------------------------------------------------------

_META_RE = re.compile(
    r"^(?:the\s+)?(?:user|họ|they)\s+(asks?|asked|wants? to know|is asking|is testing|"
    r"predicted|expresses|checks? if|mentions?|mentioned|suggests?|suggested|"
    r"indicates?|indicated|requests?|requested|instructs?|instructed|"
    r"says?|said|states?|stated|notes?|noted|refers? to|referring to|"
    r"đang kiểm tra|đang hỏi|đang yêu cầu|đang nói về|không rõ|có vẻ|"
    r"đặt vấn đề|nhận xét|nhận định|nhắc đến|đang nhắc)",
    re.IGNORECASE)
_TIMECLAIM_RE = re.compile(
    r"^(today'?s? (date|time)|current time|time:|it'?s \d{1,2}[:h ]|what time)|"
    r"current time is|hỏi (về )?(giờ|thời gian)|asks? (about )?the time|"
    r"thời gian hiện tại|time zone.*standard|time has changed|asks current time",
    re.IGNORECASE)
_AIVOICE_RE = re.compile(
    r"^(bạn (cần|nói|muốn)|i am an ai|i need to develop|my ai model|"
    r"context from previous turn|no specific facts|this is an imagined|"
    r"\[user\]|user yêu cầu output json)",
    re.IGNORECASE)
_TRANSIENT_RE = re.compile(
    r"trạng thái (vui|buồn|mệt|chán)|đang cảm thấy|đang ở trạng thái|đang đùa|"
    r"cảm xúc đẹp|đầu óc đờ đẫn và|mệt mỏi$",
    re.IGNORECASE)
_GREETING_QUOTE_RE = re.compile(
    r"['\"‘“](hi|hello|hey|yo|alo|chào|xin chào|hí|wup wup|yeah)[! .]*['\"’”]",
    re.IGNORECASE)
_NOFACT_RE = re.compile(
    r"^(không có (thông tin|dữ liệu|fact|memory|mới)|no (new |specific )?facts?\b|"
    r"nothing (new|worth|notable)|không có gì đáng)",
    re.IGNORECASE)
_USERVOICE_RE = re.compile(
    r"^(?:the\s+)?(?:user\b|user'?s\b|my\b|i\b|tôi\b|mình\b|của tôi\b)|\buser'?s\b",
    re.IGNORECASE)

# từ đơn giản chỉ là "khung câu" — bỏ đi khi so near-duplicate để hai câu
# khác nhau mỗi bên 1 từ nội dung không bị coi là trùng
_STOPWORDS = {
    "của", "và", "vào", "đang", "được", "thì", "là", "có", "các", "những",
    "một", "để", "với", "cho", "từ", "tại", "này", "đó",
    "the", "a", "an", "is", "are", "was", "were", "to", "for", "with",
    "on", "in", "at", "of", "and", "it", "its",
}

# 2 câu coi là near-duplicate khi token-set phủ nhau đủ dày, HAI BÊN đủ dài
# (≥5 token nội dung), và phần KHÁC NHAU không chứa token GIÁ TRỊ (sáng/chiều/
# tối/thứ…). Ngưỡng 0.60 + value-word check được hiệu chuẩn trên bộ eval 420
# case 28/09: cặp giữ-lại gần nhất 0.57 luôn khác value-word ("học IELTS buổi
# sáng" ≠ "buổi tối" — khác khung giờ), cặp restatement thấp nhất có ý nghĩa
# 0.625 không chứa value-word. Không có ngưỡng thuần túy tách được 2 nhóm.
FUZZY_OVERLAP = 0.6
FUZZY_MIN_TOKENS = 5
_VALUE_WORDS = {"sáng", "chiều", "tối", "trưa", "đêm", "mai", "thứ"}


def _tokens(text):
    """Token set nội dung: thường hóa + bỏ khung câu."""
    return {w for w in re.findall(r"\w+", _normalize(text))
            if w not in _STOPWORDS}


def _is_near_duplicate(text, seen_token_sets):
    """
    Overlap coefficient |A∩B| / min(|A|,|B|) — phù hợp hơn Jaccard cho cặp
    "một câu là rút gọn của câu khác" (queue thật 26/09: 10 biến thể
    'học guitar' đều qua lưới LLM). Value-word trong phần khác nhau = 2 fact
    khác nhau dù overlap cao (buổi sáng ≠ buổi tối ở 0.8).
    """
    t = _tokens(text)
    if len(t) < FUZZY_MIN_TOKENS:
        return False
    for other in seen_token_sets:
        if len(other) < FUZZY_MIN_TOKENS:
            continue
        inter = len(t & other)
        if not inter:
            continue
        if inter / min(len(t), len(other)) < FUZZY_OVERLAP:
            continue
        diff = (t ^ other) - _VALUE_WORDS
        # mọi token khác nhau đều là value-word → 2 khung giờ/khoảng khác nhau
        if len(t ^ other) > 0 and len(diff) < len(t ^ other):
            continue   # có value-word trong phần khác → fact khác, không merge
        return True
    return False


def _normalize(text):
    """Chuẩn hóa để so trùng: thường hóa, bỏ dấu câu, gộp khoảng trắng."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def deterministic_verdict(line, seen_norms):
    """
    Trả về tên filter nếu line CHẮC CHẮN là rác, ngược lại None (đưa sang LLM).
    `seen_norms`: set các dạng normalize đã gặp (trong batch + trong store)
    — trùng → reject 'duplicate'.
    """
    s = line.strip()
    if not s:
        return "empty"
    if _GREETING_QUOTE_RE.search(s):
        return "greeting-quote"
    if _TIMECLAIM_RE.search(s):
        return "time-claim"
    if _AIVOICE_RE.match(s):
        return "ai-voice"
    if _NOFACT_RE.match(s):
        return "no-fact"
    if _META_RE.match(s):
        return "meta"
    if _TRANSIENT_RE.search(s):
        return "transient"
    if len(s) < 12:
        return "too-short"
    n = _normalize(s)
    if n in seen_norms:
        return "duplicate"
    return None


# ---------------------------------------------------------------------------
# Stage 2 chính
# ---------------------------------------------------------------------------

class MemorySelector:
    def __init__(self, engine, lock, prompt_file=PROMPT_FILE,
                 queue_file=QUEUE_FILE, store_file=STORE_FILE, audit_file=AUDIT_FILE,
                 on_near_dup=None):
        """
        engine: đối tượng Engine (chat() có grammar fallback) — có thể là None
                ở chế độ dry-run (chỉ chạy lớp deterministic).
        lock:   threading.Lock dùng CHUNG với chat để không tranh chấp engine.
        on_near_dup: callback(text) — gọi với mỗi candidate bị chặn vì
                near-duplicate. Stage 3 dùng để xác nhận "user vừa nhắc lại
                fact" (đẩy last_confirmed, fact hay được nhắc không bị stale oan).
        """
        self.engine = engine
        self.lock = lock
        self.prompt_file = prompt_file
        self.queue_file = queue_file
        self.store_file = store_file
        self.audit_file = audit_file
        self.on_near_dup = on_near_dup

    # -- public -------------------------------------------------------------

    def run(self, dry_run=False):
        """
        Một lượt chọn lọc đầy đủ. Trả summary dict:
        {processed, kept, rejected_filter, rejected_llm, llm_ok, by_tag}
        Queue được tiêu thụ (rút gọn) SAU khi xử lý thành công; nếu LLM hỏng
        thì survivor ở lại queue, không mất dữ liệu.
        """
        with self.lock:
            lines = self._load_queue()
            if not lines:
                return {"processed": 0, "kept": 0, "rejected_filter": 0,
                        "rejected_llm": 0, "llm_ok": True, "by_tag": {}}

            store = self._load_store()
            store_norms = {e["norm"] for e in store}
            seen_norms = set(store_norms)
            # token set của store + các survivor trước đó — so near-duplicate
            # cả trong batch lẫn với memory đã có trong store
            seen_tokens = [_tokens(e["text"]) for e in store]
            decisions = []       # [(line, verdict)] — verdict None = chờ LLM
            survivor_pos = []    # vị trí trong decisions của các survivor
            for ln in lines:
                verdict = deterministic_verdict(ln, seen_norms)
                if verdict is None and _is_near_duplicate(ln, seen_tokens):
                    verdict = "near-duplicate"
                    if self.on_near_dup:
                        try:
                            self.on_near_dup(ln)   # user vừa nhắc lại fact cũ
                        except Exception:
                            pass                   # callback hỏng không được làm chết selection
                decisions.append((ln, "reject-filter:" + verdict if verdict else None))
                if verdict is None:
                    seen_norms.add(_normalize(ln))
                    seen_tokens.append(_tokens(ln))
                    survivor_pos.append(len(decisions) - 1)
            survivor_lines = [decisions[p][0] for p in survivor_pos]

            llm_ran = bool(survivor_lines) and self.engine is not None and not dry_run
            llm_ok = True
            verdicts = self._classify(survivor_lines) if llm_ran else None
            if llm_ran and verdicts is None:
                llm_ok = False

            kept = []
            if llm_ok and verdicts is not None:
                # verdict mang index TOÀN CỤC (tránh lỗi dồn index giữa các
                # batch khi survivor > BATCH_SIZE — bug đã xác nhận 26/09)
                by_index = {v["i"]: v for v in verdicts}
                for i, (pos, ln) in enumerate(zip(survivor_pos, survivor_lines)):
                    v = by_index.get(i)
                    if v is None:
                        # model bỏ sót candidate: KHÔNG coi là reject — mất
                        # data của user tệ hơn nhiễu (Stage 3 dọn được nhiễu,
                        # không khôi phục được data đã drop). Giữ tag mặc định.
                        kept.append({"text": ln, "tag": TAG_USER})
                        decisions[pos] = (ln, "keep:USER_DATA (no-verdict)")
                    elif v.get("keep"):
                        tag = v.get("tag") or TAG_USER
                        verdict = "keep:" + tag
                        if tag != TAG_USER and _USERVOICE_RE.search(ln):
                            # LLM gắn nhầm KNOWLEDGE cho dòng giọng user
                            # ("User's IELTS score…", "My project review…" —
                            # đã xác nhận khi chạy thật) → sửa bằng code ở
                            # nơi deterministic làm được, không trông model
                            tag = TAG_USER
                            verdict = "keep:USER_DATA (tag-corrected)"
                        kept.append({"text": ln, "tag": tag})
                        decisions[pos] = (ln, verdict)
                    else:
                        decisions[pos] = (ln, "reject-llm")

            now = datetime.now().isoformat(timespec="seconds")
            entries = [{"id": uuid.uuid4().hex[:12], "text": k["text"],
                        "tag": k["tag"], "selected_at": now} for k in kept]
            if entries:
                self._append_store(entries)

            if not dry_run:   # dry-run: side-effect-free — không đụng audit/queue
                with open(self.audit_file, "a", encoding="utf-8") as f:
                    for ln, v in decisions:
                        if v is None:
                            v = "unprocessed"   # LLM hỏng: còn nằm lại queue
                        f.write(json.dumps({"time": now, "text": ln,
                                            "verdict": v}, ensure_ascii=False) + "\n")
                leftover = [] if llm_ok else survivor_lines
                with open(self.queue_file, "w", encoding="utf-8") as f:
                    for ln in leftover:
                        f.write(ln + "\n")

            by_tag = {}
            for e in entries:
                by_tag[e["tag"]] = by_tag.get(e["tag"], 0) + 1
            summary = {
                "processed": len(lines),
                "kept": len(entries),
                "rejected_filter": len(lines) - len(survivor_lines),
                "rejected_llm": len(survivor_lines) - len(entries)
                                if (llm_ran and llm_ok) else 0,
                "llm_ok": llm_ok,
                "by_tag": by_tag,
            }
            if dry_run:   # chế độ test: kèm verdict từng dòng để xem ngay
                summary["decisions"] = [
                    [ln, v if v is not None else "survivor→LLM"]
                    for ln, v in decisions]
            else:
                # luôn kèm decisions — /api/select và eval cần xem phán xét
                # không phải chạy lại (bug harness 28/09: verdict rỗng oan)
                summary["decisions"] = [
                    [ln, v if v is not None else "unprocessed"]
                    for ln, v in decisions]
            return summary

    # -- internals ----------------------------------------------------------

    def _load_prompt(self):
        # đọc fresh MỖI lượt: user sửa selector_prompt.txt là áp dụng ngay ở
        # lần selection kế tiếp, không cần restart server (file chỉ ~2KB)
        try:
            with open(self.prompt_file, encoding="utf-8") as f:
                return f.read()
        except OSError:
            return ("# MEMORY SELECTOR — STAGE 2 (mặc định)\n"
                    "Phân loại theo tag USER_DATA/KNOWLEDGE.")

    def _load_queue(self):
        if not os.path.exists(self.queue_file):
            return []
        with open(self.queue_file, encoding="utf-8") as f:
            return [ln.rstrip("\n") for ln in f if ln.strip()]

    def _load_store(self):
        if not os.path.exists(self.store_file):
            return []
        out = []
        with open(self.store_file, encoding="utf-8") as f:
            for ln in f:
                try:
                    e = json.loads(ln)
                    e["norm"] = _normalize(e.get("text", ""))
                    out.append(e)
                except json.JSONDecodeError:
                    continue
        return out

    def _append_store(self, entries):
        with open(self.store_file, "a", encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        logger.info("Store +%d entries (%s)", len(entries), self.store_file)

    @staticmethod
    def _extract_json(raw):
        """
        Trích JSON từ raw của model — chịu được khối <think>, code fence, và
        text dính hai bên (khi engine cũ rơi xuống tầng fallback không grammar).
        Trả về dict/list hoặc None nếu không cứu được.
        """
        s = raw.strip()
        s = re.sub(r"<think>.*?</think>", "", s, flags=re.S).strip()
        if s.startswith("```"):
            s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
            s = re.sub(r"\s*```\s*$", "", s)
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            i, j = s.find("{"), s.rfind("}")
            if i != -1 and j > i:
                try:
                    return json.loads(s[i:j + 1])
                except json.JSONDecodeError:
                    return None
        return None

    def _classify(self, lines):
        """
        Gọi LLM theo batch, trả list verdict (index TOÀN CỤC trên `lines`) hoặc
        None nếu hỏng. Một batch coi là hỏng khi model trả thiếu/sai index quá
        nửa batch — không drain queue bằng quyết đoán bừa, giữ lại để thử sau.

        Store được đưa vào context: prompt bắt "không trùng với memory hiện
        có" nhưng không cho model thấy store thì model không thể tuân —
        paraphrase synonym ("portfolio site" ≡ "portfolio website") từng qua
        hết lớp token-overlap lẫn LLM vì lý do này (đã xác nhận 27/09).
        """
        prompt = self._load_prompt()
        store = self._load_store()
        if store:
            store_block = ("Memory ĐÃ CÓ trong store (%d entry mới nhất — "
                           "candidate chỉ lặp lại một mục dưới đây mà không có "
                           "thông tin mới → reject vì duplicate):\n%s\n\n"
                           % (min(len(store), MAX_STORE_SHOWN),
                              "\n".join("- " + e["text"][:140]
                                        for e in store[-MAX_STORE_SHOWN:])))
        else:
            store_block = ""
        verdicts = []
        for start in range(0, len(lines), BATCH_SIZE):
            chunk = lines[start:start + BATCH_SIZE]
            listing = "\n".join("%d. %s" % (i, ln)
                                for i, ln in enumerate(chunk))
            messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content":
                    store_block
                    + "Candidates (dạng thô do Stage 1 ghi lại):\n%s\n\n"
                      "Phán xét từng candidate theo rules." % listing},
            ]
            chunk_verdicts = None
            last_err = None
            # 1 lần retry mỗi batch: lỗi có thể chỉ là hụt token/garbage duy
            # nhất — bỏ trắng cả run vì một batch là lãng phí công đã chạy
            for _attempt in (1, 2):
                try:
                    raw = self.engine.chat(messages, temperature=CLASSIFY_TEMP,
                                           max_tokens=900, frequency_penalty=0.0,
                                           response_format=CLASSIFY_FORMAT)
                    data = self._extract_json(raw)
                    if not isinstance(data, dict):
                        raise ValueError("output không phải JSON object")
                    by_index = {}
                    for v in data.get("results", []):
                        if isinstance(v, dict) and isinstance(v.get("i"), int) \
                                and 0 <= v["i"] < len(chunk) and v["i"] not in by_index:
                            by_index[v["i"]] = v
                    if len(by_index) * 2 < len(chunk):
                        raise ValueError("coverage quá thấp: %d/%d verdict hợp lệ"
                                         % (len(by_index), len(chunk)))
                    # đổi index trong-batch → index toàn cục trước khi gom
                    chunk_verdicts = [dict(v, i=i + start)
                                      for i, v in by_index.items()]
                    break
                except Exception as e:
                    last_err = e
                    chunk_verdicts = None
            if chunk_verdicts is None:
                logger.warning("Classify batch [%d:%d] hỏng cả 2 lần: %s",
                               start, start + len(chunk), last_err)
                return None
            verdicts.extend(chunk_verdicts)
        return verdicts


# ---------------------------------------------------------------------------
# Demo độc lập: python memory_selector.py  (spawn engine riêng, chạy trên queue thật)
# ---------------------------------------------------------------------------

def _run_dry():
    """python memory_selector.py --dry-run
    Chạy CHỈ lớp deterministic trên queue thật, không spawn engine, không ghi
    gì xuống đĩa — xem nhanh lớp 1 bắt được gì trước khi chạy thật."""
    sel = MemorySelector(None, threading.Lock())
    summary = sel.run(dry_run=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "decisions"},
                     ensure_ascii=False, indent=2))
    print("\n--- verdict từng candidate (lớp deterministic) ---")
    for ln, v in summary.get("decisions", []):
        print("  [%s] %s" % (v, ln))


def _run_demo():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    from engine import Engine

    # dò model lớn nhất trong models/ (Folder B)
    models = []
    for dirpath, _, files in os.walk(os.path.join(ROOT, "models")):
        for f in files:
            if f.lower().endswith(".gguf") and not f.lower().startswith("mmproj"):
                p = os.path.join(dirpath, f)
                models.append((os.path.getsize(p), p))
    if not models:
        raise SystemExit("Không có model trong models/ — không chạy demo được.")
    model = max(models)[1]
    print("Model:", os.path.basename(model))

    eng = Engine(model, ctx_size=8192, threads=4,
                 log_file=os.path.join(ROOT, "engine.log"))
    eng.start()
    try:
        sel = MemorySelector(eng, threading.Lock())
        t0 = time.time()
        summary = sel.run()
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print("Thời gian: %.1fs" % (time.time() - t0))
        print("\n--- memory_store.jsonl (các entry mới nhất) ---")
        with open(STORE_FILE, encoding="utf-8") as f:
            for ln in f.readlines()[-summary["kept"]:]:
                e = json.loads(ln)
                print("  [%s] %s" % (e["tag"], e["text"]))
    finally:
        eng.stop()


def _run_selftest():
    """python memory_selector.py --selftest
    Assertion test cho toàn bộ lớp DETERMINISTIC — không cần engine, không
    đụng file thật (queue/store tạm trong tempdir). Bất kỳ thay đổi nào làm
    đổi hành vi filter/near-dup/tag-correction sẽ bấm chuông ở đây."""
    import tempfile
    failures = []

    def check(name, cond, detail=""):
        print("  %s — %s%s" % ("PASS" if cond else "FAIL", name,
                               "" if cond else "  | %r" % (detail,)))
        if not cond:
            failures.append(name)

    # 1) deterministic filters
    fixtures = [
        ("User đang ở trạng thái vui mừng ('Xin chàooo')", "transient"),
        ("Today's date is 2026-09-26 (Saturday).", "time-claim"),
        ("Current time is 9 AM.", "time-claim"),
        ("I am an AI Trainer.", "ai-voice"),
        ("Context from previous turn: user asked stuff.", "ai-voice"),
        ("Không có thông tin nào về thời gian cụ thể của user.", "no-fact"),
        ("User asked how to develop AI.", "meta"),
        ("The user mentioned 'stop the imagine'.", "meta"),
        ("User suggests developing an AI model.", "meta"),
        ("User nhận định module hiện tại khá ổn.", "meta"),
        ("User nói 'Hello'.", "greeting-quote"),
        ("hi", "too-short"),
        ("User học IELTS với thầy Nam vào thứ Bảy.", None),
    ]
    for line, expected in fixtures:
        got = deterministic_verdict(line, set())
        check("filter %r" % line[:48], got == expected, "got %r, mong %r" % (got, expected))
    seen = {_normalize("User học IELTS với thầy Nam vào thứ Bảy.")}
    got = deterministic_verdict("User học IELTS với thầy Nam vào thứ Bảy!", seen)
    check("exact duplicate → duplicate", got == "duplicate", "got %r" % got)

    # 2) near-duplicate (overlap coefficient)
    a = "User bắt đầu học guitar từ ngày 2026-09-26."
    b = "User bắt đầu học guitar vào 2026-09-26."
    c = "User học IELTS vào buổi sáng."
    d = "User học IELTS vào buổi tối."
    e = "User IELTS hiện tại: 5.0"
    g = "User mục tiêu IELTS: 7.0"
    check("biến thể guitar = near-dup", _is_near_duplicate(b, [_tokens(a)]),
          _tokens(b))
    check("sáng ≠ tối (chỉ khác 1/5 token)", not _is_near_duplicate(d, [_tokens(c)]))
    check("IELTS 5.0 ≠ mục tiêu 7.0", not _is_near_duplicate(g, [_tokens(e)]))
    check("line ngắn không so fuzzy", not _is_near_duplicate("hi", [_tokens(a)]))

    # 3) tag correction (giọng user → USER_DATA dù LLM gắn KNOWLEDGE)
    check("User's… là giọng user", bool(_USERVOICE_RE.search("User's IELTS score is around 4-5")))
    check("My… là giọng user", bool(_USERVOICE_RE.search("My project review is scheduled for 2026-10-02.")))
    check("Mình… là giọng user", bool(_USERVOICE_RE.search("Mình đang học IELTS đều đặn.")))
    check("world fact không phải giọng user", not _USERVOICE_RE.search("Space is actually 93% empty."))
    check("'It's' không khớp nhầm 'i'", not _USERVOICE_RE.search("It's 9 AM right now."))

    # 4) JSON extraction
    x = MemorySelector._extract_json
    check("code fence", x('```json\n{"results": []}\n```') == {"results": []})
    check("khối <think>", x('<think>hmm</think>{"results": []}') == {"results": []})
    check("text dính hai bên", x('junk {"a": 1} tail') == {"a": 1})
    check("hỏng hoàn toàn → None", x("not json at all") is None)

    # 5) run() tích hợp trên queue tạm
    tmp = tempfile.mkdtemp()
    q = os.path.join(tmp, "q.txt")
    st = os.path.join(tmp, "store.jsonl")
    au = os.path.join(tmp, "audit.jsonl")
    with open(q, "w", encoding="utf-8") as f_:
        f_.write("\n".join([a, b, c, d, e, g]) + "\n")
    sel = MemorySelector(None, threading.Lock(),
                         queue_file=q, store_file=st, audit_file=au)
    summary = sel.run(dry_run=True)
    dec = dict(summary.get("decisions", []))
    check("run(): guitar variant bị near-duplicate",
          dec.get(b) == "reject-filter:near-duplicate", dec.get(b))
    check("run(): sáng/tối đều survivor→LLM",
          dec.get(c) == "survivor→LLM" and dec.get(d) == "survivor→LLM")
    check("run(): store tạm không nhận gì khi dry-run",
          os.path.getsize(st) == 0 if os.path.exists(st) else True)

    print()
    print("SELFTEST PASSED" if not failures
          else "%d TEST(S) FAILED: %s" % (len(failures), failures))
    return 0 if not failures else 1


if __name__ == "__main__":
    if "--dry-run" in sys.argv:
        _run_dry()
    elif "--selftest" in sys.argv:
        _run_selftest()
    else:
        _run_demo()
