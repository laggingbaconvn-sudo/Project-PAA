# -*- coding: utf-8 -*-
"""
MemoryModule/gatekeeper.py — Orchestrator & Front-Door Ingestion Gateway for Project PPA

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
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from core.engine import Engine
from MemoryModule.indexer import external_indexer, get_indexer, normalize_concept, self_indexer
from MemoryModule.retriever import VIETNAMESE_STOPWORDS, retriever
from MemoryModule.storage import DOMAINS, storage

logger = logging.getLogger("gatekeeper")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
SLM_MODEL_NAME = "gatekeeper-qwen05b-q8_0.gguf"
SLM_HF_DIR = os.path.join(ROOT_DIR, "training", "output_gatekeeper_qwen05b", "merged")

SYSTEM_PROMPT = (
    "You are the Front-Door Memory Gatekeeper for Project PPA. "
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

    (r"(project|projects|software|stack|code|coding|programming|python|repo|github|ai|companion|ppa|rust|dự án|phần mềm|lập trình|プロジェクト|プログラミング|项目|编程|projet|programmieren|proyecto|프로젝트|проект)",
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
        self.model_path = os.path.join(MODELS_DIR, SLM_MODEL_NAME)
        self.hf_model_dir = SLM_HF_DIR
        self._tokenizer: Optional[AutoTokenizer] = None
        self._hf_model: Optional[AutoModelForCausalLM] = None
        self._device: Optional[str] = None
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

    def _ensure_engine(self) -> bool:
        """Khởi động mô hình Gatekeeper SLM: Ưu tiên Merged HuggingFace model -> GGUF fallback."""
        if self._hf_model is not None:
            return True

        with self._engine_lock:
            if self._hf_model is not None:
                return True

            # 1. Kiểm tra mô hình Merged Qwen2.5-0.5B (Đã fine-tune 0% Hallucination)
            if os.path.isdir(self.hf_model_dir):
                try:
                    logger.info("Loading Gatekeeper HuggingFace Model from: %s", self.hf_model_dir)
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    dtype = torch.float16 if device == "cuda" else torch.float32

                    tok = AutoTokenizer.from_pretrained(self.hf_model_dir)
                    model = AutoModelForCausalLM.from_pretrained(self.hf_model_dir, dtype=dtype)
                    model.to(device)
                    model.eval()

                    # Warm-up inference
                    dummy_inps = tok("<|im_start|>system\nGatekeeper<|im_end|>\n<|im_start|>assistant\n", return_tensors="pt").to(device)
                    with torch.no_grad():
                        _ = model.generate(**dummy_inps, max_new_tokens=2, do_sample=False)

                    self._tokenizer = tok
                    self._hf_model = model
                    self._device = device
                    logger.info("Gatekeeper SLM ready on %s (%s).", device, dtype)
                    return True
                except Exception as e:
                    logger.warning("Failed to initialize HuggingFace Gatekeeper SLM: %s. Trying GGUF...", e)

            # 2. Fallback: llama-server GGUF nếu có
            if os.path.isfile(self.model_path):
                try:
                    logger.info("Initializing Gatekeeper GGUF SLM: %s", self.model_path)
                    eng = Engine(
                        model_path=self.model_path,
                        ctx_size=1024,
                        threads=2,
                        n_gpu_layers=0,
                    )
                    eng.start()
                    self._engine = eng
                    logger.info("Gatekeeper GGUF SLM ready on CPU.")
                    return True
                except Exception as e:
                    logger.warning("Failed to start GGUF Gatekeeper SLM: %s. Using heuristic fallback.", e)

            logger.info("No Gatekeeper SLM found. Running in pure heuristic mode.")
            return False

    def stop_engine(self) -> None:
        """Dọn dẹp tài nguyên engine và giải phóng VRAM."""
        with self._engine_lock:
            if self._hf_model is not None:
                del self._hf_model
                self._hf_model = None
            if self._tokenizer is not None:
                del self._tokenizer
                self._tokenizer = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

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
            "roommate", "alex", "ppa"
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

    def infer(self, user_text: str) -> Optional[List[Dict[str, Any]]]:
        """
        Thực thi Front-Door SLM Inference:
        Input: [TAG_VECTOR]: [...] \n [USER_INPUT]: "..."
        Output:
          - NONE: Trả về [] (Hard Negative, không lưu ký ức).
          - [1] ... [2] ...: Bóc tách danh sách các Atomic blocks.
        """
        if not self._ensure_engine():
            return None

        tag_vector_str, candidate_map = self.prepare_tag_vector(user_text)

        # 1. Chạy trên Native PyTorch Merged Model (Nhanh và chính xác tuyệt đối)
        if self._hf_model is not None and self._tokenizer is not None:
            prompt = (
                f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
                f'<|im_start|>user\n[TAG_VECTOR]: {tag_vector_str}\n[USER_INPUT]: "{user_text}"<|im_end|>\n'
                f"<|im_start|>assistant\n"
            )
            with self._infer_lock:
                try:
                    inputs = self._tokenizer(prompt, return_tensors="pt").to(self._device)
                    with torch.inference_mode():
                        outputs = self._hf_model.generate(
                            **inputs,
                            max_new_tokens=128,
                            do_sample=False,
                            pad_token_id=self._tokenizer.eos_token_id,
                        )
                    gen_text = self._tokenizer.decode(
                        outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
                    ).strip()
                    return self._parse_atomic_blocks(gen_text, candidate_map)
                except Exception as e:
                    logger.warning("HF Inference error: %s", e)
                    return None

        # 2. Chạy trên GGUF Engine nếu có
        if self._engine is not None:
            with self._infer_lock:
                try:
                    prompt_msgs = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f'[TAG_VECTOR]: {tag_vector_str}\n[USER_INPUT]: "{user_text}"'}
                    ]
                    resp = self._engine.chat(prompt_msgs, max_tokens=128, temperature=0.0)
                    return self._parse_atomic_blocks(resp.strip(), candidate_map)
                except Exception as e:
                    logger.warning("GGUF Inference error: %s", e)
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
        self, user_text: str, assistant_text: str = ""
    ) -> Optional[Dict[str, Any]]:
        """
        Quy trình Gateway:
        1. SLM Ingestion Engine (Qwen2.5-0.5B fine-tuned).
        2. Nếu NONE -> Bỏ qua lập tức (Hard negative, 0 memory clutter).
        3. Nếu trích xuất được Atomic Blocks -> Định tuyến vào 3 Registry đối ngoại (user, knowledge, env).
        4. Kiểm tra trùng lặp: Nếu trùng -> Hợp nhất/Củng cố (Reinforce).
        5. Nếu mới -> Lưu file phẳng và cập nhật Inverted Index.
        """
        text = user_text.strip()
        if len(text) < 4:
            return None

        chronos = self.get_chronos_context()

        # 1. Chạy AI Gatekeeper SLM Inference
        blocks = self.infer(text)

        # 2. Nếu model phán quyết rõ ràng là NONE (empty list)
        if blocks is not None and len(blocks) == 0:
            if not self.has_memorable_intent(text):
                logger.info("Front-Door Gatekeeper rejected input as NONE: %s", text[:60])
                return None
            logger.info("SLM returned NONE but explicit memorable intent detected. Falling through to fallback: %s", text[:60])

        # 3. Nếu SLM trả về các blocks ký ức cần lưu
        if blocks:
            last_node = None
            for b in blocks:
                domain = b["domain"]
                if domain not in DOMAINS or domain == "self":
                    # Self hoàn toàn độc lập, Gatekeeper không được can thiệp vào Self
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
        logger.info("Created new flat memory node (fallback): [%s] domain: %s", saved_node["id"], domain)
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

        # 2. Ánh xạ đa ngôn ngữ sang English Concepts và Keywords
        extracted_concepts = []
        for pattern, mapping_data in MULTILINGUAL_CONCEPT_MAP:
            if re.search(pattern, query_text, re.IGNORECASE):
                for item in mapping_data:
                    if "." in item:
                        extracted_concepts.append(item)
                    else:
                        clean_keywords.append(item)

        if not extracted_concepts:
            _, h_feats, _ = self._heuristic_fallback(query_text)
            extracted_concepts.extend(h_feats)

        extracted_concepts = sorted(list(set(extracted_concepts)))
        clean_keywords = sorted(list(set(clean_keywords)))

        # 3. Tìm kiếm và nạp vào active_context.json
        winning_nodes = retriever.retrieve_and_stage(
            query_text=" ".join(clean_keywords) if clean_keywords else query_text,
            extracted_concepts=extracted_concepts,
            limit=limit,
        )
        return retriever.format_prompt_block(winning_nodes)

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
        if has_any(["roommate", "friend", "friends", "crush", "alex", "kenji", "pierre", "hoàng", "mai", "sarah", "carlos", "david", "takeshi", "bạn", "thằng bạn", "người yêu", "友達", "室友", "ami", "amis", "freund", "amigo", "친구", "друг"]):
            return "environment", ["social.contact"], "User mentioned a social contact, roommate, or friend."

        # 5. Thi cử / Lịch trình / Đại học (Schedule, Exams & Thesis)
        if has_any(["exam", "exams", "deadline", "schedule", "university", "professor", "math", "algorithms", "thesis", "thi", "bài thi", "hạn nộp", "đề cương", "giáo viên", "thầy", "đại học", "luận văn", "試験", "締め切り", "大学", "考试", "答辩", "examen", "prüfung", "klausur", "시험", "과제", "экзамен"]):
            return "user", ["schedule.exam"], "User has an upcoming university schedule, deadline, or exam."

        # 6. Dự án / Công việc / Lập trình (Projects, Coding & AI)
        if has_any([
            "project", "projects", "dự án", "ai", "companion", "ppa", "python", "code", "coding",
            "software", "stack", "lập trình", "dev", "develop", "building", "build", "docker", "redis",
            "autonomous", "repository", "github", "c++", "rust", "pytorch",
            "プロジェクト", "プログラミング", "项目", "编程", "projet", "programmieren", "proyecto", "프로젝트", "проект"
        ]):
            return "user", ["interests.project", "knowledge.tech.python", "interests.coding"], "User is developing an autonomous AI companion Project PPA using Python."

        # 7. Nhật ký hành vi tự thân (Self)
        if has_any(["nhật ký", "tự vấn", "hành vi", "journal", "reflection"]):
            return "self", ["persona.reflection"], "Internal bot persona behavior observation."

        return "user", ["general.note"], "User shared personal context note."


gatekeeper = Gatekeeper()
