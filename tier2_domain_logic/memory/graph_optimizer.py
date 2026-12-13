# -*- coding: utf-8 -*-
"""
MemoryModule/graph_optimizer.py — 4-Phase CP Graph Optimizer for Project PAA

Implements Competitive Programming Graph Algorithms (Dijkstra Shortest Path & Link Pruning)
executed in 4 sequential cycles:
  Phase 1: USER        -> Tối ưu liên kết nơ-ron của bro
  Phase 2: KNOWLEDGE   -> Tối ưu đồ thị tri thức code & tech
  Phase 3: ENVIRONMENT -> Tối ưu danh bạ quan hệ xã hội
  Phase 4: SELF        -> Tối ưu nhật ký tự sửa sai của bot
"""

import heapq
import logging
from collections import defaultdict
from typing import Any, Dict, List, Set, Tuple

try:
    from tier2_domain_logic.memory.storage import DOMAINS, storage
except ImportError:
    from MemoryModule.storage import DOMAINS, storage

logger = logging.getLogger("graph_optimizer")


class GraphOptimizer:
    def __init__(self, shortcut_threshold: float = 0.35):
        self.threshold = shortcut_threshold

    def optimize_domain(self, domain: str) -> Dict[str, Any]:
        """Tối ưu hóa đồ thị cho 1 domain riêng lẻ."""
        if domain not in DOMAINS:
            return {"error": f"Invalid domain: {domain}"}

        nodes = storage.list_nodes(domain=domain)
        if len(nodes) < 2:
            return {
                "domain": domain,
                "total_nodes": len(nodes),
                "shortcuts_created": 0,
                "shortcuts_pruned": 0,
                "status": "trivial_graph",
            }

        node_ids: List[str] = [n["id"] for n in nodes]
        id_to_idx: Dict[str, int] = {nid: i for i, nid in enumerate(node_ids)}
        idx_to_id: Dict[int, str] = {i: nid for i, nid in enumerate(node_ids)}
        node_map: Dict[str, Dict[str, Any]] = {n["id"]: n for n in nodes}

        adj: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
        shortcuts_pruned = 0

        # 1. Xây dựng đồ thị kề & cắt tỉa các link chết
        for u_idx, u_id in enumerate(node_ids):
            u_node = node_map[u_id]
            u_feats = set(u_node.get("feature_indices", []))
            valid_links: List[str] = []
            cl_modified = False

            for link_id in u_node.get("links", []):
                if storage.read_node(link_id):
                    valid_links.append(link_id)
                    if link_id in id_to_idx:
                        v_idx = id_to_idx[link_id]
                        adj[u_idx].append((v_idx, 0.15))  # Trọng số liên kết trực tiếp
                else:
                    shortcuts_pruned += 1  # Node đích đã bị phân rã/xóa

            # Đồng bộ cắt tỉa các link chết trong cluster_links (nếu có) để tránh LinkTaker phục hồi lại link chết
            cl = u_node.get("cluster_links")
            if isinstance(cl, dict):
                for foc_k, l_list in list(cl.items()):
                    if isinstance(l_list, list):
                        filtered_l = [
                            item for item in l_list
                            if storage.read_node(str(item.get("target_id") if isinstance(item, dict) else item))
                        ]
                        if len(filtered_l) != len(l_list):
                            cl[foc_k] = filtered_l
                            cl_modified = True

            if len(valid_links) != len(u_node.get("links", [])) or cl_modified:
                u_node["links"] = valid_links
                storage.update_node(u_node)

            # Tính trọng số cạnh theo giao tập hợp feature indices số nguyên
            for v_idx in range(u_idx + 1, len(node_ids)):
                v_id = node_ids[v_idx]
                v_node = node_map[v_id]
                v_feats = set(v_node.get("feature_indices", []))

                shared_count = len(u_feats & v_feats)
                if shared_count > 0:
                    weight = round(1.0 / (1.0 + (shared_count * 1.5)), 3)
                    adj[u_idx].append((v_idx, weight))
                    adj[v_idx].append((u_idx, weight))

        # 2. Thuật toán Dijkstra tìm đường đi ngắn nhất để cắm đường tắt (Direct Links)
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

            src_node = node_map[idx_to_id[src_idx]]
            existing_links = set(src_node.get("links", []))
            node_modified = False

            # Ràng buộc Kiến trúc: Node đã bị Block (is_block=True) hoặc đã đủ 10 link không tạo thêm link mới
            if not src_node.get("is_block", False) and len(existing_links) < 10:
                for dst_idx, dist in distances.items():
                    if dst_idx != src_idx and dist <= self.threshold:
                        dst_id = idx_to_id[dst_idx]
                        if dst_id not in existing_links:
                            existing_links.add(dst_id)
                            shortcuts_created += 1
                            node_modified = True
                            # Đồng bộ đường tắt Dijkstra vào cluster_links để tương thích với LinkTaker._sync_flat_links
                            cl = src_node.get("cluster_links")
                            if isinstance(cl, dict):
                                foc_key = str(src_node.get("cluster_id") or src_node["id"])
                                foc_list = cl.setdefault(foc_key, [])
                                if not any((x.get("target_id") if isinstance(x, dict) else str(x)) == dst_id for x in foc_list):
                                    foc_list.append({
                                        "target_id": dst_id,
                                        "weight": round(max(0.1, 1.0 - dist), 4),
                                        "rel": "shortcut",
                                        "direction": "outward",
                                    })
                            if len(existing_links) >= 10:
                                src_node["is_block"] = True
                                break

            if node_modified:
                src_node["links"] = sorted(list(existing_links))[:10]
                if len(src_node["links"]) >= 10:
                    src_node["is_block"] = True
                storage.update_node(src_node)

        logger.info(
            "Optimized %s: %d nodes, +%d links synthesized, -%d dead links pruned.",
            domain, len(nodes), shortcuts_created, shortcuts_pruned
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
        Chạy tuần tự 4 lượt độc lập:
        Cycle 1: USER -> Cycle 2: KNOWLEDGE -> Cycle 3: ENVIRONMENT -> Cycle 4: SELF
        """
        reports: List[Dict[str, Any]] = []
        for phase, domain in enumerate(["user", "knowledge", "environment", "self"], start=1):
            logger.info("Executing CP Graph Optimization Phase %d: %s", phase, domain.upper())
            rep = self.optimize_domain(domain)
            reports.append(rep)
        return reports


graph_optimizer = GraphOptimizer()
