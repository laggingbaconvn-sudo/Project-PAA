# -*- coding: utf-8 -*-
"""
MemoryModule/graph_optimizer.py — 4-Phase Graph Optimizer for Project PPA

Implements Competitive Programming Graph Algorithms (Dijkstra Shortest Path & Pruning)
executed in 4 sequential cycles:
  Phase 1: USER        -> Optimize single-user neural tree
  Phase 2: KNOWLEDGE   -> Optimize documentation & code graph
  Phase 3: ENVIRONMENT -> Optimize social graph & external contacts
  Phase 4: SELF        -> Optimize persona reflection & growth links

Features:
  - Integer ID mapping for O(1) adjacency calculations
  - Dijkstra's Algorithm for Shortest Path / Latent Shortcut Detection
  - Dead Shortcut Pruning (cleans broken links from purged memories)
  - Adaptive Timer: resets on heavy cleanup, accelerates if quiet
"""

import heapq
import json
import logging
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

from MemoryModule.vault_manager import DOMAINS, vault

logger = logging.getLogger("graph_optimizer")


class GraphOptimizer:
    def __init__(self, shortcut_traffic_threshold: float = 0.35):
        """
        :param shortcut_traffic_threshold: Distance below which two indirectly connected
                                          nodes should synthesize a direct shortcut.
        """
        self.threshold = shortcut_traffic_threshold

    def optimize_domain(self, domain: str) -> Dict[str, Any]:
        """
        Run graph optimization on a single domain.
        Returns report: {
          'domain': str,
          'total_nodes': int,
          'shortcuts_created': int,
          'shortcuts_pruned': int,
          'clusters': list
        }
        """
        if domain not in DOMAINS:
            return {"error": f"Invalid domain: {domain}"}

        # 1. Collect all nodes in this domain
        nodes = vault.list_all_memories(domain=domain, limit=5000)
        if len(nodes) < 2:
            return {
                "domain": domain,
                "total_nodes": len(nodes),
                "shortcuts_created": 0,
                "shortcuts_pruned": 0,
                "status": "trivial_graph",
            }

        # 2. Map node IDs to integers [0..N-1]
        node_ids: List[str] = [n["id"] for n in nodes]
        id_to_idx: Dict[str, int] = {nid: i for i, nid in enumerate(node_ids)}
        idx_to_id: Dict[int, str] = {i: nid for i, nid in enumerate(node_ids)}
        node_map: Dict[str, Dict[str, Any]] = {n["id"]: n for n in nodes}

        # 3. Build Adjacency List with edge weights
        # Co-occurrence through shared tags, subpaths, and existing shortcuts
        adj: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
        shortcuts_pruned = 0

        for u_idx, u_id in enumerate(node_ids):
            u_node = node_map[u_id]
            u_tags = set(u_node.get("tags", []))
            u_subpath = u_node.get("subpath", "")
            valid_shortcuts: List[str] = []

            # Check existing shortcuts
            for sc_id in u_node.get("shortcuts", []):
                if vault.find_file_by_id(sc_id):
                    valid_shortcuts.append(sc_id)
                    if sc_id in id_to_idx:
                        v_idx = id_to_idx[sc_id]
                        # Direct shortcut has very low edge weight (strong bond)
                        adj[u_idx].append((v_idx, 0.15))
                else:
                    # Target node was purged -> Prune dead shortcut!
                    shortcuts_pruned += 1

            # Update pruned shortcuts on disk if any were removed
            if len(valid_shortcuts) != len(u_node.get("shortcuts", [])):
                u_node["shortcuts"] = valid_shortcuts
                filepath = vault.find_file_by_id(u_id)
                if filepath:
                    with open(filepath, "w", encoding="utf-8") as f:
                        json.dump(u_node, f, ensure_ascii=False, indent=2)

            # Connect based on tag similarity
            for v_idx in range(u_idx + 1, len(node_ids)):
                v_id = node_ids[v_idx]
                v_node = node_map[v_id]
                v_tags = set(v_node.get("tags", []))

                shared_tags = len(u_tags & v_tags)
                same_subpath = 1.0 if u_subpath == v_node.get("subpath", "") else 0.0

                if shared_tags > 0 or same_subpath > 0:
                    # Distance inversely proportional to shared attributes
                    similarity = (shared_tags * 1.5) + (same_subpath * 1.0)
                    weight = round(1.0 / (1.0 + similarity), 3)
                    adj[u_idx].append((v_idx, weight))
                    adj[v_idx].append((u_idx, weight))

        # 4. Dijkstra Shortest Path for Shortcut Synthesis
        # Detect if two nodes have very short indirect path <= threshold but lack direct shortcut
        shortcuts_created = 0

        for src_idx in range(len(node_ids)):
            distances: Dict[int, float] = {i: float("inf") for i in range(len(node_ids))}
            distances[src_idx] = 0.0
            pq: List[Tuple[float, int]] = [(0.0, src_idx)]

            while pq:
                d, u = heapq.heappop(pq)
                if d > distances[u]:
                    continue
                for v, w in adj[u]:
                    if distances[u] + w < distances[v]:
                        distances[v] = distances[u] + w
                        heapq.heappush(pq, (distances[v], v))

            # If path to target is remarkably short (< threshold) and not yet a shortcut
            src_node = node_map[idx_to_id[src_idx]]
            existing_sc = set(src_node.get("shortcuts", []))

            for dst_idx, dist in distances.items():
                if dst_idx != src_idx and dist <= self.threshold:
                    dst_id = idx_to_id[dst_idx]
                    if dst_id not in existing_sc:
                        # Establish new shortcut
                        vault.add_shortcut(src_node["id"], dst_id)
                        existing_sc.add(dst_id)
                        shortcuts_created += 1

        logger.info(
            "Optimized %s: %d nodes, +%d shortcuts, -%d dead shortcuts.",
            domain,
            len(nodes),
            shortcuts_created,
            shortcuts_pruned,
        )

        return {
            "domain": domain,
            "total_nodes": len(nodes),
            "shortcuts_created": shortcuts_created,
            "shortcuts_pruned": shortcuts_pruned,
            "status": "success",
        }

    def run_all_4_phases(self) -> List[Dict[str, Any]]:
        """
        Execute the 4 sequential cycles in order:
        Cycle 1: USER -> Cycle 2: KNOWLEDGE -> Cycle 3: ENVIRONMENT -> Cycle 4: SELF
        """
        reports: List[Dict[str, Any]] = []
        for phase, domain in enumerate(["user", "knowledge", "environment", "self"], start=1):
            logger.info("Executing Graph Optimization Phase %d: %s", phase, domain.upper())
            rep = self.optimize_domain(domain)
            reports.append(rep)
        return reports


# Singleton instance
graph_optimizer = GraphOptimizer()
