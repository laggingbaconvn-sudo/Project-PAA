# -*- coding: utf-8 -*-
"""
MemoryModule/gatekeeper.py — Orchestrator & Front-Door Ingestion Engine for Project PPA

ĐẦU NÃO ĐIỀU HÀNH & KÍCH HOẠT TỨC THÌ (FRONT-DOOR AT ENTER):
1. Cảm biến Chronos (Thời gian thực, Circadian Rhythm, Thứ trong tuần).
2. Phân phối Softmax (n + 1) với lớp NOTHING.
3. Nhận diện ý định song ngữ Anh - Việt (không bỏ sót thông tin sở thích, cá nhân).
4. Phân luồng Registry độc lập: External (user, knowledge, environment) vs Self (tự thân).
5. Quét mảng đặc tính chống trùng lặp, tái sử dụng idx nếu tương đồng.
6. Hợp nhất (Enrich/Merge) ký ức thay vì sinh file rác.
7. Khử nhiễu truy vấn (Denoised Concept & Keyword Recall) dù câu ngắn hay dài.
"""

import json
import logging
import math
import os
import re
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from core.engine import Engine
from MemoryModule.indexer import external_indexer, get_indexer, self_indexer
from MemoryModule.retriever import VIETNAMESE_STOPWORDS, retriever
from MemoryModule.storage import DOMAINS, storage

logger = logging.getLogger("gatekeeper")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
SLM_MODEL_NAME = "gatekeeper-qwen05b-q8_0.gguf"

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


class Gatekeeper:
    def __init__(self):
        self.model_path = os.path.join(MODELS_DIR, SLM_MODEL_NAME)
        self._engine: Optional[Engine] = None
        self._engine_lock = threading.Lock()
        self._infer_lock = threading.Lock()

        # Dynamic Behavior Space
        self.user_topic_keys = [
            "coding_and_dev",
            "study_and_exams",
            "food_and_drinks",
            "gaming_and_relax",
            "personal_humor_banter",
            "emotions_and_venting",
        ]
        self.logits: Dict[str, float] = {k: 0.5 for k in self.user_topic_keys}
        self.nothing_logit: float = 1.0
        self.profits: float = 0.5

    def _ensure_engine(self) -> Optional[Engine]:
        """Khởi động CPU SLM Qwen 0.5B nếu model file tồn tại."""
        if self._engine is not None:
            return self._engine

        with self._engine_lock:
            if self._engine is not None:
                return self._engine

            if not os.path.isfile(self.model_path):
                logger.debug("SLM model file not found at %s. Using heuristic gatekeeper.", self.model_path)
                return None

            try:
                logger.info("Initializing Gatekeeper SLM: %s", self.model_path)
                eng = Engine(
                    model_path=self.model_path,
                    ctx_size=1024,
                    threads=2,
                    n_gpu_layers=0,
                )
                eng.start()
                self._engine = eng
                logger.info("Gatekeeper SLM ready on CPU.")
                return self._engine
            except Exception as e:
                logger.warning("Failed to start Gatekeeper SLM: %s. Using heuristic fallback.", e)
                return None

    def stop_engine(self) -> None:
        """Dọn dẹp tài nguyên engine."""
        with self._engine_lock:
            if self._engine:
                try:
                    self._engine.stop()
                except Exception:
                    pass
                self._engine = None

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
        Kiểm tra ý định ghi nhớ song ngữ (Anh - Việt), phát hiện các câu
        chứa thông tin cá nhân, sở thích, phản ứng, sức khỏe, công việc.
        """
        lower = text.lower()
        # Từ khóa tiếng Việt
        vi_kws = [
            "nhớ", "ghi nhớ", "tên t", "tên tôi", "tôi là", "tao là", "t thích", "thích",
            "ghét", "dị ứng", "không ăn", "sợ", "khoái", "mê", "không ưa", "làm ở", "học ở",
            "sống ở", "nhà ở", "bạn tao", "bạn tôi", "crush", "người yêu", "bố tao", "mẹ tao",
            "gia đình", "thi", "deadline", "bị bệnh", "bị ốm", "bị sốt", "rau", "hành",
            "thức ăn", "món ăn"
        ]
        # Từ khóa tiếng Anh
        en_kws = [
            "remember", "hate", "hates", "dislike", "dislikes", "don't like", "dont like",
            "can't stand", "allergic", "don't eat", "dont eat", "like", "likes", "love",
            "loves", "prefer", "favorite", "favourite", "my name", "i am", "i'm", "live in",
            "work at", "study at", "job", "project", "deadline", "exam", "friend",
            "girlfriend", "boyfriend", "vegetable", "vegetables", "food", "scallion",
            "onion", "sick", "afraid"
        ]
        return any(kw in lower for kw in vi_kws) or any(kw in lower for kw in en_kws)

    def process_user_turn(self, user_text: str) -> Optional[Dict[str, Any]]:
        """
        KÍCH HOẠT NGAY KHI ẤN ENTER (FRONT-DOOR INGESTION):
        Chạy trước khi LLM trả lời để bóc tách thông tin và ghi/hợp nhất vào ký ức.
        """
        return self.evaluate_and_route(user_text, assistant_text="")

    def evaluate_and_route(
        self, user_text: str, assistant_text: str = ""
    ) -> Optional[Dict[str, Any]]:
        """
        Quy trình chuẩn:
        1. Bóc tách đặc trưng (bằng AI SLM hoặc Rule-based song ngữ).
        2. Chọn Registry phù hợp (External vs Self).
        3. Đi qua mảng đặc trưng kiểm tra tương đồng (tái sử dụng idx nếu có, chưa có mới append).
        4. Kiểm tra trùng lặp: Nếu trùng -> Hợp nhất/Củng cố (Reinforce), tuyệt đối không đẻ file rác.
        5. Nếu mới -> Lưu file phẳng vào domain tương ứng.
        """
        text = user_text.strip()
        if len(text) < 4:
            return None

        chronos = self.get_chronos_context()
        dist = self.compute_behavior_distribution()

        # Nếu NOTHING chiếm ưu thế (>= 75%), kiềm chế nhưng bảo toàn câu có ý định cá nhân
        if dist.get("NOTHING", 0) >= 0.75 and not self.has_memorable_intent(text):
            return None

        # 1. Bóc tách bằng con AI Qwen 0.5B hoặc Fallback song ngữ
        eng = self._ensure_engine()
        raw_output = None
        if eng:
            try:
                system_prompt = (
                    "You are the Gateway Memory Engine. Your job is to analyze the conversation and output pure JSON.\n"
                    "CRITICAL RULES:\n"
                    "1. The 'summary' field MUST ALWAYS BE IN CONCISE ENGLISH, regardless of what language the user speaks. "
                    "Write exactly 1 factual English sentence (e.g., 'User dislikes vegetables in food.', 'User is developing Project PPA.').\n"
                    "2. The 'features' list must contain canonical normalized English concepts (e.g., ['preference.dislike.vegetables', 'preference.dislike']).\n"
                    "3. 'domain' must be one of: 'user', 'knowledge', 'environment', 'self'.\n"
                    "4. If trivial chitchat with no personal/factual value, output {\"remember\": false}."
                )
                short_assistant = (assistant_text or 'Understood.').strip()[:300]
                user_msg = f"[Time: {chronos['date']} {chronos['time']}, {chronos['weekday']}, {chronos['circadian_state']}]\nUser: {text}\nAssistant: {short_assistant}"
                prompt = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                ]
                with self._infer_lock:
                    resp = eng.chat(prompt, max_tokens=150, temperature=0.1)
                text_resp = resp.strip()
                match = re.search(r"\{.*\}", text_resp, re.DOTALL)
                if match:
                    raw_output = json.loads(match.group(0))
                else:
                    raw_output = json.loads(text_resp)
            except Exception as e:
                logger.warning("AI Gatekeeper inference error: %s, using fallback.", e)
                raw_output = None

        if raw_output:
            if not raw_output.get("remember", False) and not self.has_memorable_intent(text):
                return None
            domain = raw_output.get("domain", "user")
            raw_feats = raw_output.get("features", ["general.note"])
            if isinstance(raw_feats, str):
                features = [raw_feats]
            elif isinstance(raw_feats, list):
                features = [str(f).strip() for f in raw_feats if f]
            else:
                features = ["general.note"]
            if not features:
                features = ["general.note"]
            summary = raw_output.get("summary", text)

            # Nếu model trả về features chung chung (general.note) nhưng câu có ý định cụ thể -> Bổ sung qua heuristic
            h_domain, h_features, h_summary = self._heuristic_fallback(text)
            if features == ["general.note"] and h_features != ["general.note"]:
                features = h_features
                if summary == text and h_summary != text:
                    summary = h_summary
        else:
            domain, features, summary = self._heuristic_fallback(text)
            if not domain:
                return None

        # RÀNG BUỘC KIẾN TRÚC: DƯỚI BỀ MẶT TOÀN BỘ KÝ ỨC LƯU BẰNG TIẾNG ANH SÚC TÍCH
        has_vietnamese = bool(re.search(r"[àáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ]", summary.lower()))
        if has_vietnamese or summary == text:
            h_domain, h_features, h_summary = self._heuristic_fallback(text)
            summary = h_summary
            if features == ["general.note"] and h_features != ["general.note"]:
                features = h_features

        if domain not in DOMAINS:
            domain = "user"

        # 2. CHỌN REGISTRY ĐỘC LẬP: External (user, knowledge, env) vs Self (tự thân)
        target_indexer = get_indexer(domain)

        # 3. QUÉT MẢNG ĐẶC TRƯNG: Đi qua mảng kiểm tra tương đồng trước khi append
        feature_indices = target_indexer.get_or_create_indices(features)

        # 4. CHỐNG TRÙNG LẶP & CỦNG CỐ/HỢP NHẤT KÝ ỨC (Không tạo file rác)
        dup_id = target_indexer.check_duplicate(feature_indices, summary, storage.read_node)
        if dup_id:
            old_node = storage.read_node(dup_id)
            if old_node:
                old_node["importance"] = round(old_node.get("importance", 10.0) + 2.0, 2)
                old_node["last_accessed"] = chronos["timestamp"]
                old_node["access_count"] = old_node.get("access_count", 1) + 1

                # Hợp nhất đặc tính mới
                old_feats = old_node.get("feature_indices", [])
                merged_feats = sorted(list(set(old_feats + feature_indices)))
                old_node["feature_indices"] = merged_feats
                old_node["feature_vector"] = target_indexer.to_sparse_vector(merged_feats)
                target_indexer.register_node(old_node["id"], merged_feats)

                # Nếu nội dung mới bổ sung thêm chi tiết (ví dụ thêm vegetable vào sở thích ăn)
                if summary.lower() not in old_node.get("content", "").lower():
                    old_node["content"] = f"{old_node.get('content', '')} / {summary}"

                storage.update_node(old_node)
                logger.info("Reinforced & merged memory node: [%s] domain: %s", dup_id, domain)
                return old_node

        # 5. GHI FILE PHẲNG VẬT LÝ NẾU LÀ THÔNG TIN MỚI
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

        # Đăng ký vào Inverted Index của Registry tương ứng
        target_indexer.register_node(saved_node["id"], feature_indices)
        logger.info("Created new flat memory node: [%s] domain: %s", saved_node["id"], domain)
        return saved_node

    def recall_context(self, query: str, limit: int = 3) -> List[str]:
        """
        TRÍCH XUẤT TRUY HỒI KHỬ NHIỄU (DENOISED RECALL):
        Dù prompt của user dài hay ngắn, lọc sạch noise và từ đệm,
        trích xuất các concept trọng tâm và kéo các ký ức liên quan vào active_context.json.
        """
        query_text = query.strip()
        if not query_text:
            return []

        # 1. Khử nhiễu text và lấy danh sách từ khóa thực thể
        clean_keywords = denoise_query_text(query_text)

        # 2. Trích xuất concepts truy vấn từ AI hoặc Fallback
        extracted_concepts = []
        eng = self._ensure_engine()
        if eng:
            try:
                chronos = self.get_chronos_context()
                prompt = [
                    {"role": "system", "content": "You are the Memory Search Extractor. Extract normalized English query concepts (e.g. preference.dislike, preference.tea, knowledge.tech) to retrieve relevant memories."},
                    {"role": "user", "content": f"Query: {query_text}\nKeywords: {', '.join(clean_keywords)}"}
                ]
                with self._infer_lock:
                    resp = eng.chat(prompt, max_tokens=100, temperature=0.1)
                text_resp = resp.strip()
                m = re.search(r"\{.*\}", text_resp, re.DOTALL)
                if m:
                    parsed = json.loads(m.group(0))
                    extracted_concepts = parsed.get("features", [])
            except Exception as e:
                logger.debug("AI query concept extraction error: %s", e)

        if not extracted_concepts:
            _, extracted_concepts, _ = self._heuristic_fallback(query_text)

        # 3. Tìm kiếm và nạp vào active_context.json
        winning_nodes = retriever.retrieve_and_stage(
            query_text=" ".join(clean_keywords) if clean_keywords else query_text,
            extracted_concepts=extracted_concepts,
            limit=limit,
        )
        return retriever.format_prompt_block(winning_nodes)

    def _heuristic_fallback(self, text: str) -> Tuple[Optional[str], List[str], str]:
        """Fallback quy tắc song ngữ Anh - Việt nếu model chưa bật."""
        lower = text.lower()

        # 1. Ghét / Dị ứng / Không thích (Dislikes)
        if any(w in lower for w in ["ghét", "dị ứng", "không thích", "không ăn", "hate", "dislike", "allergic", "don't like", "dont like"]):
            if any(w in lower for w in ["rau", "vegetable", "vegetables", "cà rốt", "carrot"]):
                return "user", ["preference.dislike.vegetables", "preference.dislike"], "User dislikes vegetables in food."
            elif any(w in lower for w in ["hành", "scallion", "onion", "tỏi", "garlic"]):
                return "user", ["preference.dislike.scallions", "preference.dislike"], "User dislikes scallions and onions in food."
            return "user", ["preference.dislike"], "User expressed a personal food or habit dislike."

        # 2. Thích / Sở thích (Likes & Hobbies)
        if any(w in lower for w in ["thích", "khoái", "mê", "like", "love", "prefer", "favorite"]):
            if any(w in lower for w in ["trà", "matcha", "tea"]):
                return "user", ["preference.tea", "preferences.likes"], "User likes tea and matcha."
            elif any(w in lower for w in ["code", "python", "lập trình", "dev"]):
                return "user", ["interests.coding", "preferences.likes"], "User likes coding and software development."
            return "user", ["preferences.likes"], "User expressed a positive interest or hobby."

        # 3. Dự án / Công việc (Projects & Work)
        if any(w in lower for w in ["project", "dự án", "ai", "work", "làm việc", "công việc"]):
            return "user", ["interests.project", "knowledge.tech"], "User is working on a technical project or AI software."

        # 4. Thi cử / Lịch trình (Schedule & Exams)
        if any(w in lower for w in ["thi", "kiểm tra", "deadline", "exam", "schedule"]):
            return "user", ["schedule.exam"], "User has an upcoming schedule, deadline, or exam."

        # 5. Mối quan hệ bạn bè / xã hội
        if any(w in lower for w in ["thằng", "con bé", "bạn tao", "bạn tôi", "crush", "người yêu", "friend"]):
            return "environment", ["social.contact"], "User mentioned a social contact or friend."

        # 6. Nhật ký hành vi tự thân (Self)
        if any(w in lower for w in ["nhật ký", "tự vấn", "hành vi", "journal", "reflection"]):
            return "self", ["persona.reflection"], "Internal bot persona behavior observation."

        return "user", ["general.note"], "User shared personal context note."


gatekeeper = Gatekeeper()
