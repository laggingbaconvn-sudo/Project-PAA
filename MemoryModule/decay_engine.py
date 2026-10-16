# -*- coding: utf-8 -*-
"""
MemoryModule/decay_engine.py — Ebbinghaus Decay & Life-Cycle System for Project PPA

Implements:
  1. Ebbinghaus Forgetting Curve with adaptive retention parameter λ ∈ [0.0, 1.0]
     - λ = 0.0: Incognito / Private Mode (Immediate rapid forgetting)
     - 0.0 < λ < 1.0: Natural human forgetting (Normal Mode)
     - λ = 1.0: Sponge / Deep Study Mode (Zero decay, permanent retention)
  2. Immutable Anchor Protection: importance <= -1000 never decays
  3. Non-linear reinforcement upon recall / user mention
  4. 5-minute background sweep cycle (Garbage Collection & trigger for Graph Optimizer)
"""

import json
import logging
import os
import threading
import time
from datetime import datetime
from typing import Callable, Dict, List, Optional

from MemoryModule.vault_manager import DOMAINS, vault

logger = logging.getLogger("decay_engine")


class DecayEngine:
    def __init__(
        self,
        base_decay: float = 0.05,
        retention_lambda: float = 0.5,
        sweep_interval: int = 300,  # 5 minutes in seconds
        on_cleanup_callback: Optional[Callable[[int], None]] = None,
    ):
        """
        :param base_decay: Base decay fraction per sweep (e.g. 5% reduction per 5 min)
        :param retention_lambda: λ ∈ [0.0, 1.0] controlled by user/persona
        :param sweep_interval: Seconds between decay sweeps (default 300s = 5m)
        :param on_cleanup_callback: Called when nodes are deleted, passes count of deleted nodes
        """
        self.base_decay = float(base_decay)
        self.retention_lambda = max(0.0, min(1.0, float(retention_lambda)))
        self.sweep_interval = sweep_interval
        self.on_cleanup_callback = on_cleanup_callback

        self._running = False
        self._thread: Optional[threading.Thread] = None

    def set_lambda(self, new_lambda: float) -> float:
        """Update the retention parameter λ (0.0 to 1.0)."""
        self.retention_lambda = max(0.0, min(1.0, float(new_lambda)))
        logger.info("Retention parameter lambda set to %.2f", self.retention_lambda)
        return self.retention_lambda

    def reinforce(self, mem_id: str, boost_factor: float = 1.3) -> Optional[float]:
        """
        Non-linearly boost memory importance when accessed or validated by user.
        Repeated hits gain accelerating momentum.
        """
        node = vault.get_memory(mem_id)
        if not node:
            return None

        current_imp = node.get("importance", 10.0)
        if current_imp <= -1000:
            return current_imp  # Immutable

        # Non-linear boost: access count accelerates importance growth
        access_count = node.get("access_count", 1)
        momentum = 1.0 + (0.1 * min(access_count, 10))
        new_imp = current_imp * boost_factor * momentum

        filepath = vault.find_file_by_id(mem_id)
        if filepath and os.path.isfile(filepath):
            node["importance"] = round(new_imp, 3)
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(node, f, ensure_ascii=False, indent=2)
            return node["importance"]
        return None

    def sweep_once(self) -> Dict[str, int]:
        """
        Perform a single decay pass over all memory vaults.
        Returns stats: {'scanned': int, 'decayed': int, 'purged': int}
        """
        # Effective decay rate: 0 when lambda=1.0, max when lambda=0.0
        effective_decay = self.base_decay * (1.0 - self.retention_lambda)
        if self.retention_lambda >= 1.0:
            return {"scanned": 0, "decayed": 0, "purged": 0}

        scanned = 0
        decayed = 0
        purged = 0

        for domain in DOMAINS:
            domain_path = os.path.join(vault.memory_dir, domain)
            for root, _, files in os.walk(domain_path):
                for file in files:
                    if not file.endswith(".json"):
                        continue
                    scanned += 1
                    filepath = os.path.join(root, file)
                    try:
                        with open(filepath, "r", encoding="utf-8") as f:
                            data = json.load(f)

                        imp = float(data.get("importance", 10.0))
                        # Anchor check: -1000 means immutable
                        if imp <= -1000:
                            continue

                        # Decay calculation
                        new_imp = imp - (imp * effective_decay)
                        decayed += 1

                        if new_imp <= 0.05:
                            # Purge expired memory node
                            os.remove(filepath)
                            purged += 1
                            logger.info(
                                "Purged expired memory node [%s] from %s",
                                data.get("id"),
                                domain,
                            )
                        else:
                            data["importance"] = round(new_imp, 3)
                            with open(filepath, "w", encoding="utf-8") as f:
                                json.dump(data, f, ensure_ascii=False, indent=2)
                    except Exception as e:
                        logger.error("Error processing %s during decay: %s", filepath, e)

        if purged > 0 and self.on_cleanup_callback:
            try:
                self.on_cleanup_callback(purged)
            except Exception as e:
                logger.error("Callback on_cleanup error: %s", e)

        return {"scanned": scanned, "decayed": decayed, "purged": purged}

    def start_background(self) -> None:
        """Start the 5-minute background decay worker thread."""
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
        """Gracefully stop the background worker."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)


# Singleton instance
decay_engine = DecayEngine()
