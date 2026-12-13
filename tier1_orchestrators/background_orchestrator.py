# -*- coding: utf-8 -*-
"""
tier1_orchestrators/background_orchestrator.py — Autonomous Background Loop & Cron Orchestrator (Tier 1)

Orchestrates background tasks without implementing domain business logic:
- Periodic Neuromorphic Memory Decay sweep (delegated to Tier 2 decay_engine).
- Periodic Graph Optimization and compaction (delegated to Tier 2 graph_optimizer).
- Periodic Clock synchronization (delegated to Tier 2 browser_channel TrustedClock).
- Conforms to Manifesto Điều 1 & Tier 1 Orchestrator specification.
"""

import logging
import threading
import time
from typing import Any, Dict, Optional

logger = logging.getLogger("background_orchestrator")


class BackgroundOrchestrator:
    """
    Tier 1 Orchestrator for scheduling and dispatching autonomous background cron tasks.
    Coordinates execution by delegating directly to Tier 2 domain logic engines.
    """

    def __init__(
        self,
        decay_interval: float = 300.0,  # 5 minutes
        optimizer_interval: float = 900.0,  # 15 minutes
        clock_sync_interval: float = 3600.0,  # 1 hour
    ):
        self.decay_interval = decay_interval
        self.optimizer_interval = optimizer_interval
        self.clock_sync_interval = clock_sync_interval

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._last_decay: float = 0.0
        self._last_optimizer: float = 0.0
        self._last_clock_sync: float = 0.0
        self._stats: Dict[str, Any] = {
            "decay_sweeps": 0,
            "purged_nodes": 0,
            "optimizer_runs": 0,
            "clock_syncs": 0,
            "last_error": None,
        }

    def start(self) -> None:
        """Start the autonomous background orchestration thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._orchestration_loop,
            name="PAA-BackgroundOrchestrator",
            daemon=True,
        )
        self._thread.start()
        logger.info("BackgroundOrchestrator started.")

    def stop(self) -> None:
        """Stop the background orchestration loop."""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        logger.info("BackgroundOrchestrator stopped.")

    def trigger_decay_sweep(self) -> Dict[str, Any]:
        """Manually trigger a memory decay cycle via Tier 2."""
        try:
            from tier2_domain_logic.memory.decay_engine import decay_engine
            res = decay_engine.sweep_once()
            self._stats["decay_sweeps"] += 1
            self._stats["purged_nodes"] += res.get("purged", 0)
            return res
        except Exception as e:
            self._stats["last_error"] = str(e)
            logger.error("Error triggering decay sweep: %s", e)
            return {"error": str(e)}
        finally:
            self._last_decay = time.time()

    def trigger_graph_optimization(self) -> Dict[str, Any]:
        """Manually trigger graph optimization via Tier 2."""
        try:
            from tier2_domain_logic.memory.graph_optimizer import graph_optimizer
            res = graph_optimizer.run_all_4_phases()
            self._stats["optimizer_runs"] += 1
            return res
        except Exception as e:
            self._stats["last_error"] = str(e)
            logger.error("Error triggering graph optimization: %s", e)
            return {"error": str(e)}
        finally:
            self._last_optimizer = time.time()

    def trigger_clock_sync(self) -> Dict[str, Any]:
        """Manually trigger clock synchronization via Tier 2."""
        try:
            from tier2_domain_logic.engines.browser_channel import TrustedClock
            clock = TrustedClock()
            res = clock.resync()
            self._stats["clock_syncs"] += 1
            return {"status": "success", "source": res}
        except Exception as e:
            self._stats["last_error"] = str(e)
            logger.error("Error triggering clock sync: %s", e)
            return {"error": str(e)}
        finally:
            self._last_clock_sync = time.time()

    def get_status(self) -> Dict[str, Any]:
        """Get status and metrics of background orchestrator."""
        return {
            "running": self._running,
            "intervals": {
                "decay_interval": self.decay_interval,
                "optimizer_interval": self.optimizer_interval,
                "clock_sync_interval": self.clock_sync_interval,
            },
            "last_runs": {
                "last_decay": self._last_decay,
                "last_optimizer": self._last_optimizer,
                "last_clock_sync": self._last_clock_sync,
            },
            "stats": dict(self._stats),
        }

    def _orchestration_loop(self) -> None:
        """Periodic coordination loop delegating tasks to Tier 2."""
        while self._running:
            now = time.time()

            # 1. Dispatch Decay Engine sweep
            if now - self._last_decay >= self.decay_interval:
                try:
                    self.trigger_decay_sweep()
                except Exception as e:
                    logger.warning("Decay dispatch failed: %s", e)

            # 2. Dispatch Graph Optimizer compaction
            if now - self._last_optimizer >= self.optimizer_interval:
                try:
                    self.trigger_graph_optimization()
                except Exception as e:
                    logger.warning("Optimizer dispatch failed: %s", e)

            # 3. Dispatch Clock synchronization
            if now - self._last_clock_sync >= self.clock_sync_interval:
                try:
                    self.trigger_clock_sync()
                except Exception as e:
                    logger.warning("Clock sync dispatch failed: %s", e)

            # Sleep in short increments to allow rapid shutdown response
            for _ in range(10):
                if not self._running:
                    break
                time.sleep(1.0)


# Global singleton instance
background_orchestrator = BackgroundOrchestrator()
