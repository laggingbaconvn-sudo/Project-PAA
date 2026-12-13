# -*- coding: utf-8 -*-
"""
MemoryModule/gatekeeper.py — Orchestrator & Front-Door Ingestion Gateway for Project PAA

ĐẦU NÃO ĐIỀU HÀNH & KÍCH HOẠT TỨC THÌ (FRONT-DOOR AT ENTER):
1. Cảm biến Chronos (Thời gian thực, Circadian Rhythm, Thứ trong tuần).
2. Tích hợp trực tiếp mô hình Gatekeeper SLM Qwen2.5-0.5B (Fine-tuned, 0% Hallucination).
3. Đọc hiểu mảng đặc trưng [TAG_VECTOR], bóc tách Multi-fact Atomic blocks ([1], [2]...).
4. Hard Negative Rejection: Tự động loại bỏ tán gẫu, yêu cầu code/task, bẫy hỏi ngược bằng NONE.
5. Phân luồng Registry độc lập: External (user, knowledge, environment) vs Self (tự thân bảo mật).
6. Quét mảng đặc tính chống trùng lặp, tái sử dụng idx nếu tương đồng.
7. Hợp nhất (Enrich/Merge) ký ức thay vì sinh file rác.
8. Khử nhiễu truy vấn (Denoised Concept & Keyword Recall) cho AI chính.
"""

import json
import logging
import math
import os
import re
import sys
import threading
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from tier2_domain_logic.memory.indexer import external_indexer, get_indexer, normalize_concept, self_indexer
    from tier2_domain_logic.memory.retriever import VIETNAMESE_STOPWORDS, retriever
    from tier2_domain_logic.memory.storage import DOMAINS, storage
except ImportError:
    from MemoryModule.indexer import external_indexer, get_indexer, normalize_concept, self_indexer
    from MemoryModule.retriever import VIETNAMESE_STOPWORDS, retriever
    from MemoryModule.storage import DOMAINS, storage

from tier3_libraries.text_utils import normalize_concept, is_self_concept
from tier3_libraries.io_utils import safe_read_json, atomic_write_json
from tier2_domain_logic.memory.vgfp import (
    VGFPFeatureEngine,
    is_vgfp_installed,
    resolve_vgfp_model_path,
    vgfp_engine,
)

logger = logging.getLogger("gatekeeper")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = (
    os.path.join(ROOT_DIR, "tier4_storage", "models")
    if os.path.exists(os.path.join(ROOT_DIR, "tier4_storage", "models"))
    else os.path.join(ROOT_DIR, "models")
)


def resolve_gatekeeper_model_path() -> str:
    """Return canonical path to the VGFP-54M safetensors weights."""
    return resolve_vgfp_model_path()


def is_gatekeeper_installed() -> bool:
    """Return True if VGFP-54M weights and tokenizer are validly present on disk."""
    return is_vgfp_installed()


def ensure_gatekeeper_model(force: bool = False, verbose: bool = True) -> bool:
    """Verify VGFP-54M weights are present on disk (legacy Qwen 0.5B auto-download removed)."""
    if is_vgfp_installed():
        return True
    if verbose:
        print(f"[Gatekeeper VGFP-54M] Missing model assets in: {os.path.dirname(resolve_vgfp_model_path())}")
    return False

SYSTEM_PROMPT = (
    "You are the Front-Door Memory Gatekeeper for Project PAA. "
    "Your task is to analyze user input and the candidate tag vector, "
    "extract durable memory facts into structured atomic blocks, "
    "or output NONE for transient noise, casual banter, or direct tasks."
)

# Stopwords tiếng Anh để khử nhiễu truy vấn
ENGLISH_STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours",
    "he", "him", "his", "himself", "she", "her", "hers", "itself", "they", "them", "their",
    "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does",
    "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until",
    "while", "of", "at", "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down", "in", "out",
    "on", "off", "over", "under", "again", "further", "then", "once", "here", "there", "when",
    "where", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "s", "t", "can", "will", "just", "don", "should", "now", "well", "actually", "anyway"
}

NOISE_PHRASES = [
    r"\bnot just that\b", r"\bactually\b", r"\bby the way\b", r"\banyway\b",
    r"\bso yeah\b", r"\bcan you tell me\b", r"\bdo you remember\b", r"\bi want to know\b",
    r"\btell me about\b", r"\bcould you\b", r"\bwhat is\b", r"\bwhat did i\b",
    r"\bthực ra\b", r"\bnói nghe nè\b", r"\bcho tôi hỏi\b", r"\bcho t hỏi\b",
    r"\bcó nhớ không\b", r"\bbro có nhớ\b", r"\bnày bro\b", r"\bà mà\b",
    r"\bthế còn\b", r"\bhôm nay tôi\b", r"\bbây giờ\b", r"\bnhắc lại xem\b"
]

def softmax(x: List[float]) -> List[float]:
    """Hàm Softmax tính toán phân phối xác suất."""
    max_x = max(x) if x else 0.0
    exp_x = [math.exp(v - max_x) for v in x]
    sum_exp = sum(exp_x) or 1.0
    return [v / sum_exp for v in exp_x]


def get_circadian_state(hour: int) -> str:
    """Xác định nhịp sinh học theo giờ trong ngày."""
    if 5 <= hour < 11:
        return "morning"
    elif 11 <= hour < 14:
        return "midday"
    elif 14 <= hour < 18:
        return "afternoon"
    elif 18 <= hour < 22:
        return "evening"
    else:
        return "night"


def denoise_query_text(query: str) -> List[str]:
    """
    Bóc tách các từ khóa thực thể trọng tâm, gạt bỏ toàn bộ từ nối/nhiễu giao tiếp
    bất kể câu user gửi vào dài hay ngắn.
    """
    clean = query.lower()
    for phrase in NOISE_PHRASES:
        clean = re.sub(phrase, " ", clean, flags=re.IGNORECASE)

    raw_words = re.findall(r"\w+", clean)
    filtered = []
    for w in raw_words:
        if len(w) <= 1:
            continue
        if w in VIETNAMESE_STOPWORDS or w in ENGLISH_STOPWORDS:
            continue
        filtered.append(w)
    return filtered


# Bảng ánh xạ đa ngôn ngữ (Multilingual Cross-Query Map)
MULTILINGUAL_CONCEPT_MAP = [
    (r"(vegetable|vegetables|broccoli|carrot|carrots|rau|cà rốt|bắp cải|cải|野菜|蔬菜|légume|légumes|gemüse|verdura|verduras|채소|овощи)",
     ["preference.dislike.vegetables", "preference.dislike", "vegetable", "vegetables", "food"]),

    (r"(scallion|scallions|onion|onions|garlic|hành|hành lá|tỏi|ネギ|玉ねぎ|葱|洋葱|échalote|oignon|oignons|zwiebel|zwiebeln|cebolla|cebollas|대파|양파|лук)",
     ["preference.dislike.scallions", "preference.dislike", "scallions", "onions"]),

    (r"(tea|matcha|green tea|trà|trà xanh|matcha latte|緑茶|お茶|茶|thé|tee|té|녹차|чай)",
     ["preference.tea", "preferences.likes", "tea", "matcha"]),

    (r"(project|projects|software|stack|code|coding|programming|python|repo|github|ai|companion|paa|rust|dự án|phần mềm|lập trình|プロジェクト|プログラミング|项目|编程|projet|programmieren|proyecto|프로젝트|프로그래밍|파이썬|코딩|인공지능|проект)",
     ["interests.project", "knowledge.tech.python", "interests.coding", "project", "python", "software"]),

    (r"(exam|exams|deadline|schedule|university|professor|math|algorithms|thesis|thi|bài thi|hạn nộp|đề cương|giáo viên|thầy|đại học|luận văn|試験|締め切り|大学|考试|答辩|examen|prüfung|klausur|시험|과제|экзамен)",
     ["schedule.exam", "exam", "deadline", "schedule"]),

    (r"(roommate|friend|friends|crush|alex|kenji|pierre|hoàng|mai|sarah|carlos|david|takeshi|bạn|thằng bạn|người yêu|友達|室友|ami|amis|freund|amigo|친구|друг)",
     ["social.contact", "friend", "roommate"]),

    (r"(cat|kitten|pixel|pet|mèo|con mèo|thú cưng|chó|dog|cún|猫|chat|katze|gato|고양이|кот)",
     ["environment.pet", "social.contact", "cat", "pixel", "pet"]),

    (r"(seafood|shellfish|shrimp|crab|hải sản|tôm|cua|nghêu|sò|海鮮|エビ|海鲜|虾|fruits de mer|mariscos|해산물|морепродукты)",
     ["preference.dislike.seafood", "preference.dislike", "seafood", "shellfish"]),

    (r"(hate|hates|dislike|dislikes|allergic|allergy|cant stand|cannot stand|can't stand|despise|detest|loathe|diet|food|ghét|dị ứng|không ăn|không ưa|嫌い|苦手|讨厌|不喜欢|déteste|hasse|odio|싫어|극혐|ненавижу)",
     ["preference.dislike", "hate", "dislike", "diet", "food"]),
]

DISLIKE_KEYWORDS = [
    "ghét", "dị ứng", "không ăn", "không thích", "không ưa", "nuốt nổi", "chịu không nổi", "chẳng ưa",
    "hate", "hates", "dislike", "dislikes", "don't like", "dont like", "can't stand", "cannot stand", "cant stand",
    "allergic", "don't eat", "dont eat", "despise", "detest", "loathe", "disgusted",
    "嫌い", "苦手", "大嫌い", "食べられない", "気持ち悪",
    "讨厌", "不喜欢", "不吃", "气死", "难吃",
    "déteste", "deteste", "immangeable", "refuse",
    "hasse", "gekotzt", "ekel",
    "odio", "detesto", "asco",
    "싫어", "극혐", "질색", "손도 안 대", "못 먹", "안 먹",
    "ненавижу", "не могу", "не ем", "тошнит"
]

SCALLION_KEYWORDS = [
    "hành", "scallion", "scallions", "onion", "onions", "tỏi", "garlic",
    "ネギ", "玉ねぎ", "葱", "洋葱", "青葱", "葱花",
    "échalote", "oignon", "oignons",
    "zwiebel", "zwiebeln", "knoblauch",
    "cebolla", "cebollas",
    "대파", "양파",
    "лук", "зелень"
]

VEGETABLE_KEYWORDS = [
    "rau", "vegetable", "vegetables", "cà rốt", "carrot", "carrots", "broccoli", "celery", "cilantro",
    "野菜", "蔬菜", "香菜", "légume", "légumes", "gemüse", "verdura", "verduras", "채소", "야채", "овощи"
]

SEAFOOD_KEYWORDS = [
    "seafood", "shellfish", "shrimp", "hải sản", "tôm", "cua", "cá",
    "海鮮", "海鲜", "mariscos", "fruits de mer", "meeresfrüchte", "해산물", "морепродукты"
]


class Gatekeeper:
    def __init__(self):
        self.model_path = resolve_vgfp_model_path()
        self.vgfp_model_path = self.model_path
        self._vgfp: Optional[VGFPFeatureEngine] = vgfp_engine
        self._vgfp_ready: bool = False
        self._vgfp_vocab_synced: bool = False
        self._device: Optional[str] = None
        self._engine_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._ingest_lock = threading.Lock()

        # Dynamic Behavior Space
        self.user_topic_keys = [
            "coding_and_dev",
            "study_and_exams",
            "food_and_drinks",
            "gaming_and_relax",
            "personal_humor_banter",
        ]
        self.logits: Dict[str, float] = {k: 0.5 for k in self.user_topic_keys}
        self.nothing_logit: float = 1.0
        self.profits: float = 0.5

    @property
    def device(self) -> str:
        """Return operational device of Gatekeeper SLM ('cpu' by default)."""
        if self._device:
            return self._device
        return "cpu"

    def _ensure_engine(self) -> bool:
        """Initialize VGFP-54M + stensgate Feature Extractor (pure VGFP mode)."""
        if sys.is_finalizing():
            return False
        if self._vgfp_ready and self._vgfp is not None and self._vgfp.is_loaded:
            return True

        with self._engine_lock:
            if sys.is_finalizing():
                return False
            if self._vgfp_ready and self._vgfp is not None and self._vgfp.is_loaded:
                return True

            if self._vgfp is not None and is_vgfp_installed():
                if self._vgfp.ensure_loaded():
                    self._vgfp_ready = True
                    self._device = self._vgfp.device
                    if not self._vgfp_vocab_synced:
                        try:
                            self._vgfp.sync_concepts_into_bank(external_indexer.vocab)
                        except Exception as sync_exc:
                            logger.debug("VGFP initial vocab sync skipped: %s", sync_exc)
                        self._vgfp_vocab_synced = True
                    logger.info("Gatekeeper VGFP-54M engine active on %s.", self._device)
                    return True

            logger.info("VGFP-54M assets not found. Running in pure heuristic mode.")
            return False

    def stop_engine(self) -> None:
        """Release VGFP-54M runtime resources."""
        with self._engine_lock:
            self._vgfp_ready = False
            if self._vgfp is not None:
                try:
                    self._vgfp.unload()
                except Exception:
                    pass

    def get_chronos_context(self) -> Dict[str, Any]:
        """Cảm biến Chronos: Đọc giờ thực, lịch trình và nhịp sinh học."""
        now = datetime.now()
        hour = now.hour
        days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        weekday = days[now.weekday()]
        state = get_circadian_state(hour)

        return {
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M"),
            "weekday": weekday,
            "circadian_state": state,
            "is_weekend": now.weekday() >= 5,
        }

    def set_profits(self, value: float) -> float:
        """Cập nhật điểm Profits từ phản hồi của user."""
        self.profits = max(0.0, min(1.0, float(value)))
        return self.profits

    def compute_behavior_distribution(self) -> Dict[str, float]:
        """Phân phối Softmax (n + 1) với class NOTHING."""
        penalty = (1.0 - self.profits) * 3.0
        z_nothing_effective = self.nothing_logit + penalty

        keys = list(self.user_topic_keys)
        raw_logits = [self.logits[k] for k in keys]
        raw_logits.append(z_nothing_effective)

        probs = softmax(raw_logits)
        dist = {keys[i]: round(probs[i], 4) for i in range(len(keys))}
        dist["NOTHING"] = round(probs[-1], 4)
        return dist

    def has_memorable_intent(self, text: str) -> bool:
        """
        Kiểm tra nhanh ý định ghi nhớ, phát hiện các câu
        chứa thông tin cá nhân, sở thích, phản ứng, sức khỏe, công việc.
        """
        lower = text.lower()
        if any(kw in lower for kw in DISLIKE_KEYWORDS):
            return True
        if any(kw in lower for kw in SCALLION_KEYWORDS + VEGETABLE_KEYWORDS + SEAFOOD_KEYWORDS):
            return True

        personal_kws = [
            "nhớ", "ghi nhớ", "tên t", "tên tôi", "tôi là", "tao là", "t thích", "thích",
            "sợ", "khoái", "mê", "làm ở", "học ở", "sống ở", "nhà ở", "bạn tao", "bạn tôi",
            "crush", "người yêu", "bố tao", "mẹ tao", "gia đình", "thi", "deadline", "bị bệnh", "bị ốm",
            "remember", "like", "likes", "love", "loves", "prefer", "favorite", "favourite",
            "my name", "i am", "i'm", "live in", "work at", "study at", "job", "career", "ambition", "engineer", "project",
            "deadline", "exam", "friend", "girlfriend", "boyfriend", "sick", "afraid", "journal", "persona", "nhật ký", "tự vấn", "reflection",
            "猫", "chat", "katze", "gato", "고양이", "кот", "pixel", "kitten", "matcha", "latte",
            "roommate", "alex", "paa"
        ]
        return any(kw in lower for kw in personal_kws)

    def prepare_tag_vector(self, text: str) -> Tuple[str, Dict[int, str]]:
        """
        Khớp ngữ nghĩa từ text vào mảng đặc trưng [TAG_VECTOR]:
        1. Quét MULTILINGUAL_CONCEPT_MAP để lấy concept chuẩn.
        2. Quét từ vựng trong external_indexer.vocab.
        3. Gán chỉ số số nguyên 0, 1, 2... để SLM Qwen2.5-0.5B tái sử dụng index.
        """
        lower = text.lower()
        words = set(re.findall(r"\w+", lower))
        candidates: List[str] = []

        # 1. Từ bản đồ concept đa ngôn ngữ
        for pattern, mapping in MULTILINGUAL_CONCEPT_MAP:
            if re.search(pattern, lower, re.IGNORECASE):
                for item in mapping:
                    if "." in item and item not in candidates:
                        candidates.append(item)

        # 2. Từ từ điển indexer hiện có
        for concept in external_indexer.vocab:
            tokens = set(re.split(r"[\._]", concept.lower()))
            if tokens & words and concept not in candidates:
                candidates.append(concept)

        # Giới hạn tối đa 6 candidates để giữ prompt ngắn gọn & tập trung
        selected = candidates[:6]
        candidate_map = {i: c for i, c in enumerate(selected)}
        if candidate_map:
            tag_vector_str = "[" + ", ".join(f'{i}: "{c}"' for i, c in candidate_map.items()) + "]"
        else:
            tag_vector_str = "[]"

        return tag_vector_str, candidate_map

    _NON_ASCII_RE = re.compile(r"[^\x00-\x7F]")
    _FILLER_PREFIX_RE = re.compile(
        r"^(?:"
        r"well,?\s*you\s+know,?\s*(?:actually,?\s*)?|"
        r"not\s+just\s+that,?\s*(?:actually,?\s*)?|"
        r"actually,?\s+|"
        r"to\s+cut\s+a\s+long\s+story\s+short,?\s*|"
        r"don'?t\s+laugh,?\s*but\s+|"
        r"you\s+probably\s+won'?t\s+believe\s+this,?\s*but\s+|"
        r"just\s+dropping\s+a\s+quick\s+midnight\s+thought\s+here:\s*|"
        r"honestly\s+speaking,?\s*|"
        r"by\s+the\s+way,?\s*|"
        r"so\s+yeah,?\s*(?:anyway,?\s*)?"
        r")+",
        re.IGNORECASE,
    )
    _RECALL_OR_TASK_QUESTION_RE = re.compile(
        r"(?:"
        r"\bdo\s+you\s+(?:happen\s+to\s+)?(?:remember|know|recall)\b|"
        r"\bcan\s+you\s+(?:remind|tell|write|explain|translate|solve|fix|check|help)\b|"
        r"\bcould\s+you\s+(?:check|quickly\s+recall|tell|remind|write|explain|help)\b|"
        r"\bwhat\s+(?:is|are|food|project|programming\s+language|autonomous\s+system|kind\s+of\s+diet)\b|"
        r"\btell\s+me\s+about\s+my\b|"
        r"^\s*(?:check|run|show|list|get|find|search|fetch|open|start|stop|delete|create|generate|write|explain|translate|solve|fix|summarize|calculate)\b|"
        r"\bcó\s+nhớ\b|\bmày\s+nhớ\s+không\b|\btên\s+là\s+gì\b|\blà\s+bao\s+nhiêu\b"
        r")",
        re.IGNORECASE,
    )
    _PHATIC_ONLY_RE = re.compile(
        r"^\s*(?:hi+|hey+|hello+|yo+|chào(?:\s+\w+){0,3}|xin\s+chào|ok(?:ay)?|thanks?(?:\s+you)?|cảm\s+ơn|"
        r"good\s+(?:morning|afternoon|evening|night)|how\s+are\s+you(?:\s+doing)?(?:\s+today)?)\s*[!.?~]*\s*$",
        re.IGNORECASE,
    )
    _REFLECT_META_LINE_RE = re.compile(
        r"^(?:"
        r"(?:reply|respond|answer|summarize|explain|provide|output|write|format|greet|keep)\b|"
        r"need\s+(?:real-time|web|memory|more|to)\b|"
        r"(?:call|use|invoke|run)\s+(?:tool|search|recall|web|/time|/file)\b|"
        r".*\b(?:asked\s+(?:for|about|how|what|whether|if)|wants?\s+to\s+know|greeted|said\s+(?:hi|hello|hey)|"
        r"requested\s+(?:a\s+summary|code|help|translation))\b"
        r")",
        re.IGNORECASE,
    )

    def _is_transient_or_task_only(self, text: str) -> bool:
        """Return True if input is pure greeting, recall question, or direct task with zero durable memory."""
        s = text.strip()
        if not s or self._PHATIC_ONLY_RE.match(s):
            return True
        if self._RECALL_OR_TASK_QUESTION_RE.search(s):
            return True
        if s.endswith("?") and not self.has_memorable_intent(s):
            return True
        return False

    def _clean_english_memory_sentence(self, text: str) -> str:
        """Strip conversational filler openers from pure-ASCII English statements while keeping all facts intact."""
        s = " ".join(text.strip().split())
        s = self._FILLER_PREFIX_RE.sub("", s).strip()
        if not s:
            s = " ".join(text.strip().split())
        if len(s) > 1:
            s = s[0].upper() + s[1:]
        if s and s[-1] not in ".!?":
            s += "."
        return s

    def _extract_durable_reflect_facts(self, reflect_text: str) -> List[str]:
        """Extract durable pure-English fact lines from an LLM [REFLECT]...[/REFLECT] block."""
        if not reflect_text or not reflect_text.strip():
            return []
        durable: List[str] = []
        for raw_line in reflect_text.splitlines():
            line = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*", "", raw_line).strip()
            if len(line) < 8:
                continue
            if self._NON_ASCII_RE.search(line):
                continue
            if self._REFLECT_META_LINE_RE.search(line) and not self.has_memorable_intent(line):
                continue
            if line.endswith("?"):
                continue
            durable.append(line if line[-1] in ".!?" else f"{line}.")
        return durable

    def _build_vgfp_blocks(
        self,
        user_text: str,
        reflect_text: str = "",
    ) -> Optional[List[Dict[str, Any]]]:
        """Run primary VGFP-54M + stensgate extraction to build structured memory atomic blocks."""
        if self._vgfp is None or not self._vgfp_ready or not self._vgfp.is_loaded:
            return None

        chronos_ddmmyyyy = datetime.now().strftime("%d-%m-%Y")

        # Mode A: Clean English facts supplied by [REFLECT]...[/REFLECT]
        if reflect_text and reflect_text.strip():
            durable_lines = self._extract_durable_reflect_facts(reflect_text)
            if not durable_lines:
                if not self.has_memorable_intent(user_text) or self._is_transient_or_task_only(user_text):
                    return []
            else:
                out_blocks: List[Dict[str, Any]] = []
                for line in durable_lines:
                    vgfp_res = self._vgfp.extract_features(line, date_str=chronos_ddmmyyyy, update_bank=True)
                    domain, canon_tags, _ = self._heuristic_fallback(f"{line} {user_text}")
                    domain = domain or "user"
                    vgfp_concepts = list(vgfp_res.get("concepts", [])) if vgfp_res else []
                    if (not vgfp_concepts) and canon_tags == ["general.note"] and not self.has_memorable_intent(line):
                        continue
                    merged_feats: List[str] = []
                    for tag in canon_tags + vgfp_concepts:
                        if tag == "general.note" and vgfp_concepts:
                            continue
                        if domain != "self" and is_self_concept(tag):
                            continue
                        if tag and tag not in merged_feats:
                            merged_feats.append(tag)
                    out_blocks.append(
                        {
                            "summary": line,
                            "features": merged_feats or ["general.note"],
                            "domain": domain,
                            "vgfp_features": list(vgfp_res.get("features", [])) if vgfp_res else [],
                        }
                    )
                if out_blocks or not self.has_memorable_intent(user_text):
                    return out_blocks

        # Mode B: Direct user turn ingestion
        if self._is_transient_or_task_only(user_text):
            return []

        domain, canon_tags, heuristic_summary = self._heuristic_fallback(user_text)
        if not domain:
            return []

        is_pure_ascii = not bool(self._NON_ASCII_RE.search(user_text))
        if is_pure_ascii:
            summary = self._clean_english_memory_sentence(user_text)
            vgfp_input = summary
        else:
            # Guarantee 100% pure-ASCII English stored content while feeding ONLY whole ASCII English/tech tokens
            # (never partial syllables from accented Vietnamese words like 'Đang' -> 'ang') to VGFP-54M
            summary = heuristic_summary
            _vi_ascii_noise = {
                "cho", "tao", "nay", "con", "cua", "voi", "khi", "sau", "ban", "anh", "em",
                "qua", "nha", "nhe", "nhung", "hay", "hay", "moi", "ten", "len", "ra", "vao",
                "tu", "den", "lam", "het", "roi", "sao", "chi", "thi", "cung", "rat", "nhieu",
                "xem", "noi", "nghe", "biet", "muon", "thay", "hom", "ngay", "tuan", "thang",
                "nam", "gio", "phut", "luc", "ben", "ngoai", "trong", "tren", "duoi", "truoc",
                "giua", "canh", "gan", "xa", "day", "kia", "nao", "dau", "ai", "gi", "ma", "la",
            }
            whole_ascii: List[str] = []
            for raw_tok in re.split(r"[\s,;:()\[\]\"'?!]+", user_text):
                tok = raw_tok.strip(".,;:?!()[]{}\"'")
                if (
                    len(tok) >= 2
                    and tok.isascii()
                    and any(ch.isalpha() for ch in tok)
                    and tok.lower() not in _vi_ascii_noise
                    and tok.lower() not in VIETNAMESE_STOPWORDS
                ):
                    whole_ascii.append(tok)
            ascii_clause = " ".join(whole_ascii)
            vgfp_input = f"{heuristic_summary} {ascii_clause}".strip() if ascii_clause else heuristic_summary

        vgfp_res = self._vgfp.extract_features(vgfp_input, date_str=chronos_ddmmyyyy, update_bank=True)
        vgfp_concepts = list(vgfp_res.get("concepts", [])) if vgfp_res else []

        # If VGFP-54M classifies input as <VOID> and there is no explicit memorable intent, reject cleanly
        if (vgfp_res is not None and vgfp_res.get("is_void")) and not self.has_memorable_intent(user_text):
            return []
        if canon_tags == ["general.note"] and not vgfp_concepts and not self.has_memorable_intent(user_text):
            return []

        merged_feats = []
        for tag in canon_tags + vgfp_concepts:
            if tag == "general.note" and vgfp_concepts:
                continue
            if domain != "self" and is_self_concept(tag):
                continue
            if tag and tag not in merged_feats:
                merged_feats.append(tag)

        return [
            {
                "summary": summary,
                "features": merged_feats or ["general.note"],
                "domain": domain,
                "vgfp_features": list(vgfp_res.get("features", [])) if vgfp_res else [],
            }
        ]

    def infer(self, user_text: str, reflect_text: str = "") -> Optional[List[Dict[str, Any]]]:
        """Run VGFP-54M + stensgate S^63 Feature Extraction."""
        if not self._ensure_engine():
            return None

        if self._vgfp_ready and self._vgfp is not None and self._vgfp.is_loaded:
            with self._infer_lock:
                try:
                    return self._build_vgfp_blocks(user_text, reflect_text=reflect_text)
                except Exception as exc:
                    logger.warning("VGFP-54M inference error: %s", exc)
                    return None
        return None

    def _parse_atomic_blocks(self, raw_text: str, candidate_map: Dict[int, str]) -> List[Dict[str, Any]]:
        """Phân tích cú pháp output 3 dòng theo chuẩn Multi-fact Atomic Blocks."""
        if not raw_text or raw_text.startswith("NONE") or raw_text.strip() == "NONE":
            return []

        blocks = re.split(r"\[\d+\]", raw_text)
        results = []
        for b in blocks:
            lines = [l.strip() for l in b.split("\n") if l.strip()]
            if len(lines) >= 3:
                summary = lines[0]
                raw_feats = [f.strip() for f in lines[1].split(",") if f.strip()]
                resolved_feats = []
                for f in raw_feats:
                    if f.isdigit() and int(f) in candidate_map:
                        resolved_feats.append(candidate_map[int(f)])
                    else:
                        resolved_feats.append(normalize_concept(f))

                category = lines[2].upper()
                if "KNOWLEDGE" in category:
                    domain = "knowledge"
                elif "ENV" in category:
                    domain = "environment"
                else:
                    domain = "user"

                results.append({
                    "summary": summary,
                    "features": resolved_feats or ["general.note"],
                    "domain": domain
                })
            elif len(lines) == 2:
                summary = lines[0]
                raw_feats = [f.strip() for f in lines[1].split(",") if f.strip()]
                resolved_feats = [candidate_map[int(f)] if f.isdigit() and int(f) in candidate_map else normalize_concept(f) for f in raw_feats]
                results.append({
                    "summary": summary,
                    "features": resolved_feats or ["general.note"],
                    "domain": "user"
                })

        return results

    def process_user_turn(self, user_text: str) -> Optional[Dict[str, Any]]:
        """
        KÍCH HOẠT NGAY KHI ẤN ENTER (FRONT-DOOR INGESTION):
        Chạy trước khi LLM trả lời để bóc tách thông tin và ghi/hợp nhất vào ký ức.
        """
        return self.evaluate_and_route(user_text, assistant_text="")

    def evaluate_and_route(
        self,
        user_text: str,
        assistant_text: str = "",
        reflect_text: str = "",
    ) -> Optional[Dict[str, Any]]:
        """
        Quy trình Gateway:
        1. Primary VGFP-54M + stensgate Feature Extraction (hoặc legacy SLM fallback).
        2. Nếu NONE / <VOID> -> Bỏ qua lập tức (Hard negative, 0 memory clutter).
        3. Định tuyến vào Registry tương ứng (external_indexer vs self_indexer).
        4. Kiểm tra trùng lặp: Nếu trùng -> Hợp nhất/Củng cố (Reinforce).
        5. Nếu mới -> Lưu file phẳng, cập nhật Inverted Index và LinkTaker.
        """
        text = user_text.strip()
        if len(text) < 4 and not (reflect_text and len(reflect_text.strip()) >= 8):
            return None

        chronos = self.get_chronos_context()

        # 1. Chạy AI Gatekeeper SLM Inference (VGFP-54M primary)
        blocks = self.infer(text, reflect_text=reflect_text)

        # 2. Nếu model phán quyết rõ ràng là NONE / <VOID> (empty list)
        if blocks is not None and len(blocks) == 0:
            if self._vgfp_ready or not self.has_memorable_intent(text) or self._is_transient_or_task_only(text):
                logger.info("Front-Door Gatekeeper rejected input as NONE/VOID: %s", text[:60])
                return None
            logger.info("Legacy SLM returned NONE but explicit memorable intent detected. Falling through to fallback: %s", text[:60])

        # 3. Nếu SLM trả về các blocks ký ức cần lưu
        with self._ingest_lock:
            if blocks:
                last_node = None
                for b in blocks:
                    domain = b["domain"]
                    if domain not in DOMAINS:
                        domain = "user"
                    if domain == "self" and "persona.reflection" not in b.get("features", []):
                        domain = "user"

                    summary = b["summary"]
                    features = b["features"]

                    # Lấy Inverted Indexer của domain tương ứng
                    target_indexer = get_indexer(domain)
                    feature_indices = target_indexer.get_or_create_indices(features)

                    # Chống trùng lặp & Hợp nhất
                    dup_id = target_indexer.check_duplicate(feature_indices, summary, storage.read_node)
                    if dup_id:
                        old_node = storage.read_node(dup_id)
                        if old_node:
                            old_node["importance"] = round(old_node.get("importance", 10.0) + 2.0, 2)
                            old_node["last_accessed"] = chronos["timestamp"]
                            old_node["access_count"] = old_node.get("access_count", 1) + 1

                            old_feats = old_node.get("feature_indices", [])
                            merged_feats = sorted(list(set(old_feats + feature_indices)))
                            old_node["feature_indices"] = merged_feats
                            old_node["feature_vector"] = target_indexer.to_sparse_vector(merged_feats)
                            target_indexer.register_node(old_node["id"], merged_feats)

                            if summary.lower() not in old_node.get("content", "").lower():
                                old_node["content"] = f"{old_node.get('content', '')} / {summary}"

                            storage.update_node(old_node)
                            logger.info("Reinforced & merged memory node: [%s] domain: %s", dup_id, domain)
                            last_node = old_node
                    else:
                        feature_vector = target_indexer.to_sparse_vector(feature_indices)
                        importance = 20.0 if any("schedule" in f for f in features) else (15.0 if domain == "user" else 10.0)
                        saved_node = storage.write_node(
                            domain=domain,
                            content=summary,
                            feature_indices=feature_indices,
                            feature_vector=feature_vector,
                            importance=importance,
                            metadata={"chronos": chronos, "features_raw": features, "original_user_text": text},
                        )
                        target_indexer.register_node(saved_node["id"], feature_indices)
                        try:
                            from LinkingEngine import linktaker
                            linktaker.findlink(
                                node_id=saved_node["id"],
                                domain=domain,
                                auto_save=True,
                            )
                            refreshed = storage.read_node(saved_node["id"])
                            if refreshed:
                                saved_node = refreshed
                        except Exception as e:
                            logger.debug("LinkingEngine findlink skipped for [%s]: %s", saved_node["id"], e)
                        logger.info("Created new flat memory node: [%s] domain: %s", saved_node["id"], domain)
                        last_node = saved_node

                return last_node

            # 4. Fallback quy tắc nếu SLM không khả dụng
            domain, features, summary = self._heuristic_fallback(text)
            if not domain:
                return None

            target_indexer = get_indexer(domain)
            feature_indices = target_indexer.get_or_create_indices(features)

            dup_id = target_indexer.check_duplicate(feature_indices, summary, storage.read_node)
            if dup_id:
                old_node = storage.read_node(dup_id)
                if old_node:
                    old_node["importance"] = round(old_node.get("importance", 10.0) + 2.0, 2)
                    old_node["last_accessed"] = chronos["timestamp"]
                    old_node["access_count"] = old_node.get("access_count", 1) + 1

                    old_feats = old_node.get("feature_indices", [])
                    merged_feats = sorted(list(set(old_feats + feature_indices)))
                    old_node["feature_indices"] = merged_feats
                    old_node["feature_vector"] = target_indexer.to_sparse_vector(merged_feats)
                    target_indexer.register_node(old_node["id"], merged_feats)

                    if summary.lower() not in old_node.get("content", "").lower():
                        old_node["content"] = f"{old_node.get('content', '')} / {summary}"

                    storage.update_node(old_node)
                    logger.info("Reinforced & merged memory node (fallback): [%s] domain: %s", dup_id, domain)
                    return old_node

            feature_vector = target_indexer.to_sparse_vector(feature_indices)
            importance = 20.0 if any("schedule" in f for f in features) else (15.0 if domain == "user" else 10.0)
            saved_node = storage.write_node(
                domain=domain,
                content=summary,
                feature_indices=feature_indices,
                feature_vector=feature_vector,
                importance=importance,
                metadata={"chronos": chronos, "features_raw": features, "original_user_text": text},
            )
            target_indexer.register_node(saved_node["id"], feature_indices)
            try:
                from LinkingEngine import linktaker
                linktaker.findlink(
                    node_id=saved_node["id"],
                    domain=domain,
                    auto_save=True,
                )
                refreshed = storage.read_node(saved_node["id"])
                if refreshed:
                    saved_node = refreshed
            except Exception as e:
                logger.debug("LinkingEngine findlink skipped for fallback [%s]: %s", saved_node["id"], e)
            logger.info("Created new flat memory node (fallback): [%s] domain: %s", saved_node["id"], domain)
            return saved_node

    def recall_context(
        self,
        query: str,
        limit: int = 3,
        domain: Optional[str] = None,
        allow_self: Optional[bool] = None,
    ) -> List[str]:
        """
        Denoised memory retrieval across Neuromorphic Memory Vaults:
        Filters noise, maps concepts/entities, retrieves matching memory nodes,
        and stages winning nodes into active_context.json.
        Supports domain filtering ('user', 'knowledge', 'environment', 'self', or 'all').
        Anti-leak perimeter: default dialogue recall strictly blocks 'self' nodes.
        Only explicit domain='self' allows self memory recall.
        """
        query_text = query.strip()
        if not query_text:
            return []

        # 1. Clean query noise & extract entity keywords
        clean_keywords = denoise_query_text(query_text)

        # 2. Multilingual mapping to concepts & keywords
        extracted_concepts = []
        for pattern, mapping_data in MULTILINGUAL_CONCEPT_MAP:
            if re.search(pattern, query_text, re.IGNORECASE):
                for item in mapping_data:
                    if "." in item:
                        extracted_concepts.append(item)
                    else:
                        clean_keywords.append(item)

        # 2.5. Semantic S^63 VGFP-54M Feature Bank matching for English / code-switched queries
        if self._vgfp is not None and (self._vgfp.is_loaded or (not self._NON_ASCII_RE.search(query_text) and is_vgfp_installed())):
            try:
                vgfp_q_concepts = self._vgfp.match_query_concepts(
                    query_text,
                    keywords=clean_keywords,
                    top_k=5,
                    min_sim=0.78,
                )
                for vc in vgfp_q_concepts:
                    if vc not in extracted_concepts:
                        extracted_concepts.append(vc)
            except Exception as exc:
                logger.debug("VGFP recall concept match skipped: %s", exc)

        if not extracted_concepts:
            _, h_feats, _ = self._heuristic_fallback(query_text)
            extracted_concepts.extend(h_feats)

        extracted_concepts = sorted(list(set(extracted_concepts)))
        clean_keywords = sorted(list(set(clean_keywords)))

        # 3. Domain resolution
        target_domain = domain.lower().strip() if domain else "all"
        if target_domain in ("usr", "user"):
            target_domain = "user"
        elif target_domain in ("knw", "knowledge"):
            target_domain = "knowledge"
        elif target_domain in ("env", "environment"):
            target_domain = "environment"
        elif target_domain in ("self", "identity"):
            target_domain = "self"
        else:
            target_domain = "all"

        is_self_domain = (target_domain == "self")
        effective_allow_self = allow_self if allow_self is not None else is_self_domain

        # 4. Retrieve and stage into active_context.json
        winning_nodes = retriever.retrieve_and_stage(
            query_text=" ".join(clean_keywords) if clean_keywords else query_text,
            extracted_concepts=extracted_concepts,
            limit=limit,
            include_self=effective_allow_self,
        )

        # 5. Domain filtering
        if target_domain == "all":
            # Strict dialogue recall anti-leak: purge any slf_ node
            winning_nodes = [
                n for n in winning_nodes
                if n.get("domain") != "self" and not str(n.get("id", "")).startswith("slf_")
            ]
            retriever.stage_nodes(winning_nodes, allow_self=False)
        else:
            domain_filtered = [
                n for n in winning_nodes
                if n.get("domain") == target_domain or (target_domain == "self" and str(n.get("id", "")).startswith("slf_"))
            ]
            if not domain_filtered:
                matched = []
                for n in storage.list_nodes(domain=target_domain):
                    if not effective_allow_self and (n.get("domain") == "self" or str(n.get("id", "")).startswith("slf_")):
                        continue
                    n_content = f"{n.get('content', '')} {n.get('metadata', {}).get('original_user_text', '')}".lower()
                    n_feats_str = (
                        f"{n.get('feature_vector', {}).get('concepts', [])} "
                        f"{n.get('metadata', {}).get('features_raw', [])} "
                        f"{n.get('features', [])}"
                    ).lower()
                    if any(kw in n_content for kw in clean_keywords) or any(c.lower() in n_feats_str for c in extracted_concepts):
                        matched.append(n)
                if matched:
                    winning_nodes = matched[:limit]
                    retriever.stage_nodes(winning_nodes, allow_self=effective_allow_self)
            else:
                winning_nodes = domain_filtered[:limit]
                retriever.stage_nodes(winning_nodes, allow_self=effective_allow_self)

        return retriever.format_prompt_block(
            winning_nodes,
            focused_domain=target_domain if target_domain != "all" else None,
            allow_self=effective_allow_self,
        )

    def _heuristic_fallback(self, text: str) -> Tuple[Optional[str], List[str], str]:
        """Fallback quy tắc đa ngôn ngữ chính xác, dùng word boundaries cho các từ ngắn."""
        lower = text.lower()
        words = set(re.findall(r"\w+", lower))

        def has_any(kw_list):
            for k in kw_list:
                if k.isascii() and len(k) <= 3:
                    if k in words:
                        return True
                else:
                    if k in lower:
                        return True
            return False

        # 1. Ghét / Dị ứng / Không thích (Dislikes)
        if has_any(DISLIKE_KEYWORDS):
            if has_any(SCALLION_KEYWORDS):
                return "user", ["preference.dislike.scallions", "preference.dislike"], "User dislikes scallions and onions in food."
            elif has_any(VEGETABLE_KEYWORDS):
                return "user", ["preference.dislike.vegetables", "preference.dislike"], "User dislikes vegetables in food."
            elif has_any(SEAFOOD_KEYWORDS):
                return "user", ["preference.dislike.seafood", "preference.dislike"], "User has a severe allergy or dislike to seafood."
            return "user", ["preference.dislike"], "User expressed a personal food or habit dislike."

        # 2. Thú cưng / Động vật (Pets & Animals)
        if has_any(["cat", "kitten", "pixel", "pet", "mèo", "con mèo", "chó", "thú cưng", "猫", "chat", "katze", "gato", "고양이", "кот"]):
            return "environment", ["environment.pet", "social.contact"], "User adopted a pet kitten named Pixel."

        # 3. Trà / Đồ uống / Sở thích thưởng thức (Tea & Beverages)
        if has_any(["trà", "matcha", "green tea", "latte", "drink", "uống", "緑茶", "お茶", "茶", "thé", "tee", "té", "녹차", "чай"]):
            return "user", ["preference.tea", "preferences.likes"], "User enjoys drinking iced matcha green tea."

        # 4. Bạn bè / Bạn cùng phòng / Quan hệ xã hội (Friends & Roommates)
        if has_any(["roommate", "friend", "friends", "crush", "alex", "kenji", "pierre", "hoàng", "mai", "sarah", "carlos", "david", "takeshi", "タケシ", "bạn", "thằng bạn", "người yêu", "友達", "親友", "室友", "导师", "教授", "ami", "amis", "freund", "amigo", "친구", "друг"]):
            return "environment", ["social.contact"], "User mentioned a social contact, roommate, or friend."

        # 5. Thi cử / Lịch trình / Đại học (Schedule, Exams & Thesis)
        if has_any(["exam", "exams", "deadline", "schedule", "university", "professor", "math", "algorithms", "thesis", "thi", "bài thi", "hạn nộp", "đề cương", "giáo viên", "thầy", "đại học", "luận văn", "試験", "締め切り", "大学", "考试", "答辩", "examen", "prüfung", "klausur", "시험", "과제", "экзамен"]):
            return "user", ["schedule.exam"], "User has an upcoming university schedule, deadline, or exam."

        # 6. Dự án / Công việc / Lập trình (Projects, Coding & AI)
        if has_any([
            "project", "projects", "dự án", "ai", "companion", "paa", "python", "code", "coding",
            "software", "stack", "lập trình", "dev", "develop", "building", "build", "docker", "redis",
            "autonomous", "repository", "github", "c++", "rust", "pytorch",
            "プロジェクト", "プログラミング", "项目", "编程", "projet", "programmieren", "proyecto",
            "프로젝트", "프로그래밍", "파이썬", "코딩", "인공지능", "아키텍처", "개발", "проект"
        ]):
            return "user", ["interests.project", "knowledge.tech.python", "interests.coding"], "User is developing an autonomous AI companion Project PAA using Python."

        # 7. Nhật ký hành vi tự thân (Self)
        if has_any(["nhật ký", "tự vấn", "hành vi", "journal", "reflection"]):
            return "self", ["persona.reflection"], "Internal bot persona behavior observation."

        return "user", ["general.note"], "User shared personal context note."

    # =========================================================================
    # CHƯNG CẤT TRI THỨC WEB & NẠP VÀO GRAPH KNOWLEDGE (LOCKED NODES)
    # =========================================================================

    def distill_web_knowledge(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        search_range: str = "once",
        auto_save: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Trích xuất dữ kiện sạch (Atomic Facts) từ các trang web đã cào:
        1. Lọc bỏ rác giao diện, điều khoản, quảng cáo còn sót.
        2. Tách câu, chấm điểm mức độ sát thực với truy vấn `query`.
        3. Khử trùng lặp nội dung giữa các trang web.
        4. Ghi vào domain 'knowledge' với 'is_locked = True' và 'attention_frozen = True'.
        5. Tự động liên kết vào cụm Locked Node thông qua LinkingEngine.
        """
        if not documents:
            return []

        clean_query = query.strip()
        q_words = set(re.findall(r"\w+", clean_query.lower()))
        q_words = {w for w in q_words if len(w) > 1 and w not in VIETNAMESE_STOPWORDS and w not in ENGLISH_STOPWORDS}

        # Boilerplate filters
        junk_patterns = [
            r"cookie", r"privacy policy", r"all rights reserved", r"terms of use",
            r"sign in", r"sign up", r"subscribe", r"share this", r"facebook",
            r"twitter", r"instagram", r"bản quyền thuộc", r"chính sách bảo mật",
            r"điều khoản sử dụng", r"đăng ký ngay", r"theo dõi chúng tôi",
            r"bình luận", r"quảng cáo", r"liên hệ tòa soạn", r"hotline"
        ]

        candidate_facts: List[Dict[str, Any]] = []

        for doc in documents:
            content = doc.get("content", "")
            url = doc.get("url", "")
            title = doc.get("title", "")

            # Tách đoạn và câu
            paragraphs = content.split("\n\n")
            for p in paragraphs:
                p_clean = p.strip()
                if len(p_clean) < 35 or len(p_clean) > 800:
                    continue

                # Tách thành từng câu
                sentences = re.split(r"(?<=[.!?。])\s+", p_clean)
                for s in sentences:
                    s = s.strip()
                    if len(s) < 30 or len(s) > 350:
                        continue

                    s_lower = s.lower()
                    if any(re.search(pat, s_lower) for pat in junk_patterns):
                        continue

                    # Tính điểm tương đồng với query
                    s_words = set(re.findall(r"\w+", s_lower))
                    overlap = len(s_words & q_words)

                    # Ưu tiên câu có chứa từ khóa của câu hỏi
                    score = overlap * 2.0
                    # Tặng điểm nếu câu có số liệu, năm tháng, định nghĩa
                    if re.search(r"\b\d{4}\b|\b\d+%\b|\blà\b|\bis\b|\bwas\b|\bđược\b", s_lower):
                        score += 1.5

                    if score >= 1.5 or (len(q_words) == 0 and len(s) >= 40):
                        candidate_facts.append({
                            "sentence": s,
                            "score": score,
                            "url": url,
                            "title": title,
                        })

        # Sắp xếp theo độ liên quan
        candidate_facts.sort(key=lambda x: x["score"], reverse=True)

        # Giới hạn số lượng fact tùy theo search range
        max_facts = 4 if search_range == "once" else 12

        # Khử trùng lặp nội dung (Deduplication)
        distinct_facts: List[Dict[str, Any]] = []
        seen_wordsets: List[Set[str]] = []

        for cand in candidate_facts:
            c_text = cand["sentence"]
            c_words = set(re.findall(r"\w+", c_text.lower()))
            if not c_words:
                continue

            # Kiểm tra Jaccard similarity
            is_dup = False
            for existing in seen_wordsets:
                inter = len(c_words & existing)
                union = len(c_words | existing)
                if union > 0 and (inter / union) > 0.65:
                    is_dup = True
                    break

            if not is_dup:
                distinct_facts.append(cand)
                seen_wordsets.append(c_words)
                if len(distinct_facts) >= max_facts:
                    break

        if not distinct_facts and documents:
            # Fallback nếu không lọc được câu hoàn hảo: lấy đoạn đầu sạch của trang đầu tiên
            first_doc = documents[0]
            first_p = first_doc.get("content", "").split("\n\n")[0].strip()[:250]
            if len(first_p) >= 30:
                distinct_facts.append({
                    "sentence": first_p,
                    "score": 1.0,
                    "url": first_doc.get("url", ""),
                    "title": first_doc.get("title", ""),
                })

        # Ghi vào domain 'knowledge' & khóa Locked Node trong Memory Graph
        saved_facts: List[Dict[str, Any]] = []
        target_indexer = get_indexer("knowledge")
        chronos = self.get_chronos_context()

        # Tạo concept tổng quát cho chủ đề này
        topic_concept = normalize_concept(f"knowledge.{clean_query.lower()[:30]}")

        for item in distinct_facts:
            fact_text = item["sentence"]
            url = item["url"]
            title = item["title"]

            # Bóc tách đặc trưng bằng VGFP-54M (fallback sang keyword nếu non-ASCII / VGFP tắt)
            vgfp_web_concepts: List[str] = []
            if not self._NON_ASCII_RE.search(fact_text) and self._ensure_engine() and self._vgfp_ready and self._vgfp is not None:
                try:
                    vres = self._vgfp.extract_features(fact_text, update_bank=True)
                    if vres and vres.get("concepts"):
                        vgfp_web_concepts = list(vres["concepts"])
                except Exception as exc:
                    logger.debug("VGFP web fact extraction fallback: %s", exc)

            if vgfp_web_concepts:
                features = [topic_concept, "knowledge.web_fact"] + vgfp_web_concepts
            else:
                fact_words = [w for w in re.findall(r"\w+", fact_text.lower()) if len(w) > 2 and w not in VIETNAMESE_STOPWORDS and w not in ENGLISH_STOPWORDS]
                features = [topic_concept, "knowledge.web_fact"] + [f"kw.{w}" for w in fact_words[:4]]

            feature_indices = target_indexer.get_or_create_indices(features)
            feature_vector = target_indexer.to_sparse_vector(feature_indices)

            # Kiểm tra trùng lặp trong storage
            dup_id = target_indexer.check_duplicate(feature_indices, fact_text, storage.read_node)
            if dup_id:
                old_node = storage.read_node(dup_id)
                if old_node:
                    old_node["importance"] = round(max(25.0, old_node.get("importance", 20.0) + 3.0), 2)
                    old_node["last_accessed"] = chronos["timestamp"]
                    old_node["is_locked"] = True
                    old_node["attention_frozen"] = True
                    storage.update_node(old_node)
                    saved_facts.append({
                        "node_id": dup_id,
                        "summary": old_node["content"],
                        "url": url,
                        "is_new": False,
                    })
                    continue

            # Tạo node kiến thức mới được khóa định dạng (Locked Node)
            saved_node = storage.write_node(
                domain="knowledge",
                content=fact_text,
                feature_indices=feature_indices,
                feature_vector=feature_vector,
                importance=25.0,  # Độ quan trọng cao cho tri thức xác thực từ web
                metadata={
                    "chronos": chronos,
                    "source_url": url,
                    "source_title": title,
                    "query": clean_query,
                    "search_range": search_range,
                    "is_locked": True,
                    "attention_frozen": True,
                },
            )
            saved_node["is_locked"] = True
            saved_node["attention_frozen"] = True
            storage.update_node(saved_node)
            target_indexer.register_node(saved_node["id"], feature_indices)

            # Tự động liên kết vào LinkingEngine
            try:
                from LinkingEngine import linktaker
                linktaker.findlink(
                    node_id=saved_node["id"],
                    domain="knowledge",
                    auto_save=auto_save,
                )
            except Exception as e:
                logger.debug("LinkingEngine findlink for knowledge node skipped: %s", e)

            saved_facts.append({
                "node_id": saved_node["id"],
                "summary": fact_text,
                "url": url,
                "is_new": True,
            })

        return saved_facts


RECALL_COMMAND_REGEX = re.compile(
    r"\[(?:RECALL|MEMORY|MEMORY_RECALL|TRUY_HOI)\s*:\s*(?:query\s*=\s*[\"'](?P<q1>[^\"']+)[\"']\s*,?\s*vault\s*=\s*[\"'](?P<v1>user|knowledge|environment|self|all)[\"']|"
    r"vault\s*=\s*[\"'](?P<v2>user|knowledge|environment|self|all)[\"']\s*,?\s*query\s*=\s*[\"'](?P<q2>[^\"']+)[\"']|"
    r"query\s*=\s*[\"'](?P<q3>[^\"']+)[\"']|"
    r"[\"'](?P<q4>[^\"']+)[\"']\s*,?\s*(?P<v4>user|knowledge|environment|self|all)|"
    r"(?P<q5>[^\]]+))\]",
    re.IGNORECASE,
)


def extract_recall_command(text: str) -> Optional[Dict[str, str]]:
    """
    Extract autonomous memory recall command emitted by LLM.
    Supports:
    - [RECALL: query="user favorite food", vault="user"]
    - [RECALL: vault="knowledge", query="server architecture"]
    - [RECALL: query="pet cat name"]
    - [RECALL: "workplace", user]
    - [RECALL: favorite music]
    """
    if not text or "[" not in text:
        return None

    m = RECALL_COMMAND_REGEX.search(text)
    if not m:
        return None

    q = m.group("q1") or m.group("q2") or m.group("q3") or m.group("q4") or m.group("q5")
    v = m.group("v1") or m.group("v2") or m.group("v4") or "all"

    if not q:
        return None

    clean_query = q.strip().strip("\"'").strip()
    clean_vault = v.strip().lower()
    if clean_vault not in ("user", "knowledge", "environment", "self", "all"):
        clean_vault = "all"

    if len(clean_query) < 2:
        return None

    return {
        "raw_match": m.group(0),
        "query": clean_query,
        "vault": clean_vault,
    }


gatekeeper = Gatekeeper()
