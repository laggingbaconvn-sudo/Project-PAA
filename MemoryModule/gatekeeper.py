# -*- coding: utf-8 -*-
"""
MemoryModule/gatekeeper.py — Chronos Sensor, Dynamic Router & (n + 1) Softmax Gatekeeper

Implements:
  1. Chronos Sensor: Real-time clock, weekday, circadian rhythm detection (Late night, morning, etc.)
  2. Softmax (n + 1) Single-User Overfitting with NOTHING class
     - Governed by external `Profits` score: when Profits -> 0, NOTHING swells to >= 70%
  3. Dynamic Tree Router: Assigns memory to (user, knowledge, environment, self) with subpath & characteristic
  4. Memory Recall: Fetches context-aware memories with chronological grounding
"""

import json
import logging
import math
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from MemoryModule.vault_manager import DOMAINS, vault

logger = logging.getLogger("gatekeeper")


def get_circadian_state(hour: int) -> str:
    """Classify user circadian state based on local time."""
    if 23 <= hour or hour < 5:
        return "late_night"       # Đêm muộn (cú đêm, code khuya, nhạy cảm)
    elif 5 <= hour < 11:
        return "early_morning"    # Sáng sớm (bắt đầu ngày mới)
    elif 11 <= hour < 17:
        return "afternoon"        # Chiều (năng động, công việc)
    else:
        return "evening"          # Tối (nghỉ ngơi, tâm sự)


def softmax(logits: List[float]) -> List[float]:
    """Compute numerically stable softmax over a list of logits."""
    max_l = max(logits)
    exp_vals = [math.exp(x - max_l) for x in logits]
    total = sum(exp_vals)
    return [v / total for v in exp_vals]


class Gatekeeper:
    def __init__(self):
        # User behavioral logits (n items)
        self.user_topic_keys: List[str] = [
            "coding_and_dev",
            "study_and_exams",
            "food_and_drinks",
            "gaming_and_relax",
            "personal_humor_banter",
            "emotions_and_venting",
        ]
        # Base logits for n topics
        self.logits: Dict[str, float] = {k: 1.0 for k in self.user_topic_keys}
        # Nothing logit (the n+1 th class)
        self.nothing_logit: float = 1.0

        # External feedback score (Profits: 0.0 to 1.0, default 0.8)
        self.profits: float = 0.8

        # Local Engine for AI Gatekeeper (Qwen 0.5B fine-tuned)
        self.model_path = os.path.abspath(os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "gatekeeper-qwen05b-q8_0.gguf"))
        self._engine = None


    def _ensure_engine(self):
        """Lazily start the local gatekeeper SLM on CPU."""
        if self._engine is None and os.path.isfile(self.model_path):
            try:
                from core.engine import Engine
                self._engine = Engine(
                    model_path=self.model_path,
                    ctx_size=2048,
                    threads=4,
                    n_gpu_layers=0,  # Run on CPU: 0MB VRAM usage!
                )
                self._engine.start(timeout=30)
                logger.info("Gatekeeper AI Engine started on CPU (port %d)", self._engine.port)
            except Exception as e:
                logger.warning("Failed to start Gatekeeper SLM: %s. Falling back to heuristics.", e)
                self._engine = None
        return self._engine

    def stop_engine(self):
        """Stop local gatekeeper engine process."""
        if self._engine:
            try:
                self._engine.stop()
            except Exception:
                pass
            self._engine = None

    def get_chronos_context(self) -> Dict[str, Any]:
        """Read real-world system clock, calendar, and circadian state."""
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
        """Update external Profits score [0.0, 1.0] from user feedback."""
        self.profits = max(0.0, min(1.0, float(value)))
        return self.profits

    def compute_behavior_distribution(self) -> Dict[str, float]:
        """
        Compute the (n + 1) Softmax distribution:
        P = Softmax([z_1, z_2, ..., z_n, z_NOTHING])
        When Profits drops to 0, z_NOTHING swells dynamically so P(NOTHING) >= 70%.
        """
        # When profits drops, amplify NOTHING logit
        penalty = (1.0 - self.profits) * 5.0
        z_nothing_effective = self.nothing_logit + penalty

        keys = list(self.user_topic_keys)
        raw_logits = [self.logits[k] for k in keys]
        raw_logits.append(z_nothing_effective)

        probs = softmax(raw_logits)

        dist: Dict[str, float] = {keys[i]: round(probs[i], 4) for i in range(len(keys))}
        dist["NOTHING"] = round(probs[-1], 4)
        return dist

    def reinforce_topic(self, topic: str, delta: float = 0.2) -> None:
        """Nudge logit of a recognized topic slightly up upon validation."""
        if topic in self.logits:
            self.logits[topic] += delta
            # Simultaneously suppress NOTHING slightly when valid prediction succeeds
            self.nothing_logit = max(0.1, self.nothing_logit - (delta * 0.2))

    def evaluate_and_route(
        self, user_text: str, assistant_text: str = ""
    ) -> Optional[Dict[str, Any]]:
        """
        Analyze a chat turn using the fine-tuned Gatekeeper AI model
        (with graceful fallback to heuristic rules).
        """
        text = user_text.strip()
        if len(text) < 4:
            return None

        chronos = self.get_chronos_context()
        dist = self.compute_behavior_distribution()

        # If NOTHING probability is dominant (>= 60%), suppress speculative memories
        if dist.get("NOTHING", 0) >= 0.60 and not any(kw in text.lower() for kw in ["nhớ", "ghi nhớ", "tên t", "tôi là", "t thích"]):
            return None

        # 1. Try AI-powered inference via local fine-tuned Qwen 0.5B model
        eng = self._ensure_engine()
        if eng:
            try:
                system_prompt = (
                    "You are the Gateway Engine. Analyze the conversation, extract normalized English features, "
                    "decide the memory domain (user, environment, knowledge, self), or output remember: false."
                )
                user_msg = f"[Time: {chronos['date']} {chronos['time']}, {chronos['weekday']}, {chronos['circadian_state']}]\nUser: {text}\nAssistant: {assistant_text or 'Oke bro.'}"
                prompt = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                ]
                resp = eng.chat(prompt, max_tokens=150, temperature=0.1)
                data = json.loads(resp.strip())

                if not data.get("remember", False):
                    # Model judged this as chitchat / noise -> Do not store!
                    return None

                domain = data.get("domain", "user")
                if domain not in DOMAINS:
                    domain = "user"

                features = data.get("features", ["general.note"])
                summary = data.get("summary", text)
                characteristic = features[0].replace(".", "_") if features else "note"
                subpath = domain

                saved = vault.save_memory(
                    domain=domain,
                    subpath=subpath,
                    characteristic=characteristic,
                    content=summary,
                    tags=features,
                    importance=15.0 if domain == "user" else 10.0,
                    metadata={"chronos": chronos, "ai_classified": True},
                )
                logger.info("AI Gatekeeper saved memory node: [%s] domain: %s", saved.get("id"), domain)
                return saved
            except Exception as e:
                logger.warning("AI Gatekeeper inference failed: %s, falling back to heuristics.", e)


        # Determine domain and characteristic
        lower = text.lower()
        domain = "user"
        subpath = "general"
        characteristic = "fact"
        tags = []
        importance = 10.0

        # Pattern: Personal profile / likes
        if any(w in lower for w in ["tôi thích", "t thích", "tao thích", "mê", "gu của"]):
            domain = "user"
            subpath = "preferences"
            characteristic = "likes"
            tags = ["preference", "likes"]
            importance = 15.0
        elif any(w in lower for w in ["ghét", "dị ứng", "không thích", "bực"]):
            domain = "user"
            subpath = "preferences"
            characteristic = "dislikes"
            tags = ["preference", "dislikes"]
            importance = 15.0
        elif any(w in lower for w in ["thi", "kiểm tra", "deadline", "hạn chót", "bài tập"]):
            domain = "user"
            subpath = "schedule"
            characteristic = "exam_deadline"
            tags = ["schedule", "exam", "deadline"]
            importance = 20.0
        elif any(w in lower for w in ["ăn", "uống", "sushi", "cà phê", "quán"]):
            domain = "user"
            subpath = "food"
            characteristic = "eating_habits"
            tags = ["food", "lifestyle"]
        elif any(w in lower for w in ["bạn t", "thằng", "con bé", "crush", "anh ấy", "cô ấy", "sếp"]):
            domain = "environment"
            subpath = "people"
            characteristic = "acquaintance"
            tags = ["social", "contact"]
        elif any(w in lower for w in ["code", "python", "lập trình", "hàm", "thuật toán"]):
            domain = "knowledge"
            subpath = "programming"
            characteristic = "tech_notes"
            tags = ["code", "programming"]

        # Save to Vault
        content = f"[{chronos['date']} {chronos['time']}] {text}"
        saved = vault.save_memory(
            domain=domain,
            subpath=subpath,
            characteristic=characteristic,
            content=content,
            tags=tags,
            importance=importance,
            metadata={"chronos": chronos},
        )
        return saved

    def recall_context(self, query: str, limit: int = 5) -> List[str]:
        """
        Retrieve relevant memory nodes across the vaults to form prompt context.
        Prioritizes user profile memories, then relevant knowledge/environment.
        """
        all_mems = vault.list_all_memories(limit=100)
        if not all_mems:
            return []

        query_words = set(re.findall(r"\w+", query.lower()))
        scored: List[Tuple[float, Dict[str, Any]]] = []

        for m in all_mems:
            content = m.get("content", "").lower()
            tags = set(m.get("tags", []))
            imp = m.get("importance", 10.0)

            # Match score
            hits = sum(1 for w in query_words if w in content or w in tags)
            if hits > 0 or imp <= -1000:
                # Immutable anchors always get high priority
                score = (hits * 3.0) + (100.0 if imp <= -1000 else math.log(max(1.0, imp)))
                # Domain priority: user > knowledge > environment > self
                if m.get("domain") == "user":
                    score += 2.0
                scored.append((score, m))

        scored.sort(key=lambda x: x[0], reverse=True)
        results: List[str] = []
        for _, m in scored[:limit]:
            # Format memory statement
            results.append(f"[{m.get('domain', '').upper()}] {m.get('content', '')}")

        return results


# Singleton instance
gatekeeper = Gatekeeper()
