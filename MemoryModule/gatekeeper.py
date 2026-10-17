# -*- coding: utf-8 -*-
"""
MemoryModule/gatekeeper.py — Chronos Sensor, (n + 1) Softmax & AI Ingestion Orchestrator

ĐẦU NÃO ĐIỀU HÀNH TỔNG THỂ:
Kết nối chặt chẽ 3 tầng độc lập:
  1. Tầng Nhận Diện (indexer.py): Quản lý từ điển 1D & Inverted Index.
  2. Tầng File Vật Lý (storage.py): Ghi và đọc các node phẳng.
  3. Tầng Lấy File (retriever.py): Bốc node qua Maximum Feature Coverage ra phòng chờ active_context.json.

Tích hợp model AI: models/gatekeeper-qwen05b-q8_0.gguf chạy trên CPU (0MB VRAM).
"""

import json
import logging
import math
import os
import re
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from MemoryModule.indexer import indexer
from MemoryModule.retriever import retriever
from MemoryModule.storage import DOMAINS, storage

logger = logging.getLogger("gatekeeper")


def get_circadian_state(hour: int) -> str:
    """Xác định trạng thái nhịp sinh học."""
    if 23 <= hour or hour < 5:
        return "late_night"       # Đêm muộn (cú đêm, code khuya, nhạy cảm)
    elif 5 <= hour < 11:
        return "early_morning"    # Sáng sớm (bắt đầu ngày mới)
    elif 11 <= hour < 17:
        return "afternoon"        # Chiều (năng động, công việc)
    else:
        return "evening"          # Tối (nghỉ ngơi, tâm sự)


def softmax(logits: List[float]) -> List[float]:
    """Hàm Softmax ổn định số học."""
    max_l = max(logits)
    exp_vals = [math.exp(x - max_l) for x in logits]
    total = sum(exp_vals)
    return [v / total for v in exp_vals]


class Gatekeeper:
    def __init__(self):
        # n đặc trưng hành vi của User
        self.user_topic_keys: List[str] = [
            "coding_and_dev",
            "study_and_exams",
            "food_and_drinks",
            "gaming_and_relax",
            "personal_humor_banter",
            "emotions_and_venting",
        ]
        self.logits: Dict[str, float] = {k: 1.0 for k in self.user_topic_keys}
        self.nothing_logit: float = 1.0

        # Điểm phản hồi ngoại tại Profits [0.0, 1.0]
        self.profits: float = 0.8

        # Đường dẫn tới model Qwen 0.5B fine-tuned
        self.model_path = os.path.abspath(
            os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "gatekeeper-qwen05b-q8_0.gguf")
        )
        self._engine = None
        self._engine_lock = threading.Lock()
        self._infer_lock = threading.Lock()

    def _ensure_engine(self):
        """Khởi động tiến trình llama-server cho con Qwen 0.5B trên CPU nếu có file model (Thread-safe)."""
        if self._engine is not None:
            return self._engine

        with self._engine_lock:
            if self._engine is None and os.path.isfile(self.model_path):
                try:
                    from core.engine import Engine
                    self._engine = Engine(
                        model_path=self.model_path,
                        ctx_size=2048,
                        threads=4,
                        n_gpu_layers=0,  # 100% CPU: 0MB VRAM
                    )
                    self._engine.start(timeout=30)
                    logger.info("Gatekeeper AI Engine started on CPU (port %d)", self._engine.port)
                except Exception as e:
                    logger.warning("Failed to start Gatekeeper SLM: %s. Falling back to rule parser.", e)
                    self._engine = None
            return self._engine

    def stop_engine(self):
        """Dừng tiến trình engine khi tắt app (Thread-safe)."""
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
        """
        Phân phối Softmax (n + 1) với class NOTHING.
        Khi Profits tụt về 0, NOTHING sẽ phình to chiếm >= 70% để kiềm chế phán đoán sai.
        """
        penalty = (1.0 - self.profits) * 5.0
        z_nothing_effective = self.nothing_logit + penalty

        keys = list(self.user_topic_keys)
        raw_logits = [self.logits[k] for k in keys]
        raw_logits.append(z_nothing_effective)

        probs = softmax(raw_logits)
        dist = {keys[i]: round(probs[i], 4) for i in range(len(keys))}
        dist["NOTHING"] = round(probs[-1], 4)
        return dist

    def reinforce_topic(self, topic: str, delta: float = 0.2) -> None:
        """Khuếch đại nhẹ logit khi dự đoán đúng về thói quen của bro."""
        if topic in self.logits:
            self.logits[topic] += delta
            self.nothing_logit = max(0.1, self.nothing_logit - (delta * 0.2))

    def evaluate_and_route(
        self, user_text: str, assistant_text: str = ""
    ) -> Optional[Dict[str, Any]]:
        """
        Bóc tách thông tin bằng model AI -> kiểm tra trùng lặp qua indexer -> ghi file phẳng qua storage.
        """
        text = user_text.strip()
        if len(text) < 4:
            return None

        chronos = self.get_chronos_context()
        dist = self.compute_behavior_distribution()

        # Nếu NOTHING chiếm ưu thế (>= 60%), kiềm chế các câu chém gió thông thường
        # Nhưng vẫn giữ các câu chứa thông tin cá nhân/sở thích/quan hệ/sức khỏe/công việc quan trọng
        if dist.get("NOTHING", 0) >= 0.60:
            personal_intent = any(kw in text.lower() for kw in [
                "nhớ", "ghi nhớ", "tên t", "tôi là", "tao là", "t thích", "thích",
                "ghét", "dị ứng", "không ăn", "sợ", "làm ở", "học ở", "sống ở", "nhà ở",
                "bạn tao", "crush", "người yêu", "bố tao", "mẹ tao", "thi", "deadline",
                "bị bệnh", "bị ốm", "bị sốt"
            ])
            if not personal_intent:
                return None

        # 1. Bóc tách bằng con AI Qwen 0.5B fine-tuned (Serialized Inference)
        eng = self._ensure_engine()
        raw_output = None
        if eng:
            try:
                system_prompt = (
                    "You are the Gateway Engine. Analyze the conversation, extract normalized English features, "
                    "decide the memory domain (user, environment, knowledge, self), or output remember: false."
                )
                short_assistant = (assistant_text or 'Oke bro.').strip()[:300]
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

        # 2. Xử lý kết quả từ AI hoặc Heuristic fallback
        if raw_output:
            if not raw_output.get("remember", False):
                # Là chém gió/rác -> Bỏ qua không lưu!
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
        else:
            # Heuristic fallback nếu chưa bật model
            domain, features, summary = self._heuristic_fallback(text)
            if not domain:
                return None

        if domain not in DOMAINS:
            domain = "user"

        # 3. TẦNG NHẬN DIỆN: Chuyển concept thành feature indices
        feature_indices = indexer.get_or_create_indices(features)

        # 4. TẦNG CHỐNG TRÙNG LẶP: Check trùng siêu tốc bằng Inverted Index
        dup_id = indexer.check_duplicate(feature_indices, summary, storage.read_node)
        if dup_id:
            # Đã tồn tại ký ức tương tự -> Củng cố điểm (Reinforce), không đẻ file rác!
            old_node = storage.read_node(dup_id)
            if old_node:
                old_node["importance"] = round(old_node.get("importance", 10.0) * 1.3, 2)
                old_node["last_accessed"] = chronos["timestamp"]
                old_node["access_count"] = old_node.get("access_count", 1) + 1

                # Củng cố nơ-ron: Hợp nhất các feature index mới nếu có (Synaptic Plasticity)
                old_feats = old_node.get("feature_indices", [])
                merged_feats = sorted(list(set(old_feats + feature_indices)))
                if merged_feats != old_feats:
                    old_node["feature_indices"] = merged_feats
                    old_node["feature_vector"] = indexer.to_sparse_vector(merged_feats)
                    indexer.register_node(old_node["id"], merged_feats)

                storage.update_node(old_node)
                logger.info("Reinforced & enriched memory node: [%s] (synaptic plasticity)", dup_id)
                return old_node

        # 5. TẦNG FILE VẬT LÝ: Ghi file phẳng vào thư mục domain kèm vector đặc tính
        feature_vector = indexer.to_sparse_vector(feature_indices)
        importance = 20.0 if "schedule.exam" in "".join(features) else (15.0 if domain == "user" else 10.0)
        saved_node = storage.write_node(
            domain=domain,
            content=summary,
            feature_indices=feature_indices,
            feature_vector=feature_vector,
            importance=importance,
            metadata={"chronos": chronos, "features_raw": features, "original_user_text": text},
        )

        # 6. Đăng ký ID file mới vào Inverted Index
        indexer.register_node(saved_node["id"], feature_indices)
        logger.info("Created new flat memory node: [%s] domain: %s", saved_node["id"], domain)

        return saved_node

    def recall_context(self, query: str, limit: int = 3) -> List[str]:
        """
        TẦNG LẤY FILE: Trích xuất concept từ query của user (qua model AI hoặc heuristic),
        sau đó gọi retriever bốc các node có độ phủ cao nhất ném vào active_context.json.
        """
        extracted_concepts = []
        eng = self._ensure_engine()
        if eng:
            try:
                chronos = self.get_chronos_context()
                prompt = [
                    {"role": "system", "content": "You are the Gateway Engine. Analyze the conversation, extract normalized English features, decide the memory domain (user, environment, knowledge, self), or output remember: false."},
                    {"role": "user", "content": f"[Time: {chronos['date']} {chronos['time']}, {chronos['weekday']}, {chronos['circadian_state']}]\nUser: {query}\nAssistant: Để tao nhớ xem."}
                ]
                with self._infer_lock:
                    resp = eng.chat(prompt, max_tokens=150, temperature=0.1)
                text_resp = resp.strip()
                m = re.search(r"\{.*\}", text_resp, re.DOTALL)
                if m:
                    parsed = json.loads(m.group(0))
                    extracted_concepts = parsed.get("features", [])
            except Exception as e:
                logger.debug("AI query concept extraction error: %s", e)

        if not extracted_concepts:
            _, extracted_concepts, _ = self._heuristic_fallback(query)

        winning_nodes = retriever.retrieve_and_stage(
            query_text=query, extracted_concepts=extracted_concepts, limit=limit
        )
        return retriever.format_prompt_block(winning_nodes)

    def _heuristic_fallback(self, text: str) -> Tuple[Optional[str], List[str], str]:
        """Fallback quy tắc nếu model chưa kịp bật."""
        lower = text.lower()
        if any(w in lower for w in ["thích", "khoái", "mê"]):
            return "user", ["preference.likes"], text
        elif any(w in lower for w in ["ghét", "dị ứng", "không thích"]):
            return "user", ["preference.dislike"], text
        elif any(w in lower for w in ["thi", "kiểm tra", "deadline"]):
            return "user", ["schedule.exam"], text
        elif any(w in lower for w in ["thằng", "con bé", "bạn tao", "crush"]):
            return "environment", ["social.contact"], text
        elif any(w in lower for w in ["code", "thuật toán", "python"]):
            return "knowledge", ["knowledge.tech"], text
        return "user", ["general.note"], text


gatekeeper = Gatekeeper()
