# -*- coding: utf-8 -*-
"""
MemoryModule/decay_engine.py — Ebbinghaus Decay & Life-Cycle System for Project PAA

Implements:
  1. Ebbinghaus Forgetting Curve with adaptive retention parameter λ ∈ [0.0, 1.0]
     - λ = 0.0: Incognito / Private Mode (Immediate rapid forgetting)
     - 0.0 < λ < 1.0: Natural human forgetting (Normal Mode)
     - λ = 1.0: Sponge / Deep Study Mode (Zero decay, permanent retention)
  2. Immutable Anchor Protection: importance <= -1000 never decays
  3. Non-linear reinforcement upon recall / user mention
  4. 5-minute background sweep cycle (Garbage Collection & sync with Indexer)
"""

import logging
import os
import threading
import time
from typing import Callable, Dict, Optional

try:
    from tier2_domain_logic.memory.indexer import indexer
    from tier2_domain_logic.memory.storage import storage
except ImportError:
    from MemoryModule.indexer import indexer
    from MemoryModule.storage import storage

from tier3_libraries.math_utils import compute_exponential_decay

logger = logging.getLogger("decay_engine")


class DecayEngine:
    def __init__(
        self,
        base_decay: float = 0.05,
        retention_lambda: float = 0.5,
        sweep_interval: int = 300,  # 5 minutes in seconds
        on_cleanup_callback: Optional[Callable[[int], None]] = None,
    ):
        self.base_decay = float(base_decay)
        self.retention_lambda = max(0.0, min(1.0, float(retention_lambda)))
        self.sweep_interval = sweep_interval
        self.on_cleanup_callback = on_cleanup_callback

        self._running = False
        self._thread: Optional[threading.Thread] = None

    def set_lambda(self, new_lambda: float) -> float:
        """Cập nhật hệ số lưu giữ λ (0.0 đến 1.0)."""
        self.retention_lambda = max(0.0, min(1.0, float(new_lambda)))
        logger.info("Retention parameter lambda set to %.2f", self.retention_lambda)
        return self.retention_lambda

    def reinforce(self, node_id: str, boost_factor: float = 1.3) -> Optional[float]:
        """Tăng điểm phi tuyến tính khi ký ức được truy cập hoặc tái xác nhận."""
        node = storage.read_node(node_id)
        if not node:
            return None

        current_imp = node.get("importance", 10.0)
        if current_imp <= -1000:
            return current_imp  # Immutable anchor

        access_count = node.get("access_count", 1)
        momentum = 1.0 + (0.1 * min(access_count, 10))
        new_imp = round(current_imp * boost_factor * momentum, 2)

        node["importance"] = new_imp
        storage.update_node(node)
        return new_imp

    def sweep_once(self) -> Dict[str, int]:
        """
        Quét 1 vòng phân rã Ebbinghaus trên toàn bộ các node phẳng.
        Đồng bộ rút ID khỏi indexer khi file bị xóa.
        """
        effective_decay = self.base_decay * (1.0 - self.retention_lambda)
        if self.retention_lambda >= 1.0:
            return {"scanned": 0, "decayed": 0, "purged": 0}

        scanned = 0
        decayed = 0
        purged = 0

        all_nodes = storage.list_nodes()
        for node in all_nodes:
            nid = node.get("id")
            if not nid:
                continue

            scanned += 1
            imp = float(node.get("importance", 10.0))

            # Ký ức bất tử (-1000) không bao giờ bị phân rã
            if imp <= -1000:
                continue

            new_imp = compute_exponential_decay(imp, effective_decay, steps=1.0)
            decayed += 1

            if new_imp <= 0.05:
                # 1. Xóa node qua LinkingEngine để gọt sạch liên kết 2 chiều & tự động tái phân cụm,
                # đồng thời xóa file vật lý qua storage (kích hoạt on_delete_callback rút khỏi Inverted Index)
                deleted = False
                try:
                    try:
                        from tier2_domain_logic.linking.link_taker import linktaker
                    except ImportError:
                        from LinkingEngine.link_taker import linktaker
                    del_res = linktaker.delete(nid, auto_save=True)
                    deleted = del_res.get("status") == "success"
                except Exception:
                    deleted = False
                if not deleted:
                    deleted = storage.delete_node(nid)
                if deleted:
                    purged += 1
                    logger.info("Purged expired memory node [%s]", nid)
            else:
                node["importance"] = round(new_imp, 3)
                storage.update_node(node)

        if purged > 0 and self.on_cleanup_callback:
            try:
                self.on_cleanup_callback(purged)
            except Exception as e:
                logger.error("Callback on_cleanup error: %s", e)

        return {"scanned": scanned, "decayed": decayed, "purged": purged}

    def start_background(self) -> None:
        """Bật luồng chạy ngầm quét dọn mỗi 5 phút."""
        if self._running:
            return
        self._running = True

        def _worker():
            logger.info("DecayEngine background worker started (interval: %ds).", self.sweep_interval)
            while self._running:
                for _ in range(self.sweep_interval):
                    if not self._running:
                        break
                    time.sleep(1)
                if self._running:
                    self.sweep_once()

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def stop_background(self) -> None:
        """Dừng luồng background an toàn."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)


decay_engine = DecayEngine()
