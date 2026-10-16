# -*- coding: utf-8 -*-
"""
MemoryModule — Autonomous Neuromorphic Memory Engine for Project PPA

Exports:
  - vault: VaultManager (4 vaults, deterministic addressing, dynamic paths, shortcuts)
  - decay_engine: DecayEngine (Ebbinghaus curve, lambda retention, 5m cleanup)
  - graph_optimizer: GraphOptimizer (CP Dijkstra shortest path, 4 sequential passes)
  - gatekeeper: Gatekeeper (Chronos sensor, Softmax (n+1) overfitting, dynamic routing)
"""

from MemoryModule.decay_engine import decay_engine
from MemoryModule.gatekeeper import gatekeeper
from MemoryModule.graph_optimizer import graph_optimizer
from MemoryModule.vault_manager import DOMAINS, vault

# Wire up: When decay cleans up dead nodes, trigger graph optimization
def _on_decay_cleanup(purged_count: int):
    if purged_count > 0:
        graph_optimizer.run_all_4_phases()

decay_engine.on_cleanup_callback = _on_decay_cleanup

__all__ = [
    "vault",
    "decay_engine",
    "graph_optimizer",
    "gatekeeper",
    "DOMAINS",
]
