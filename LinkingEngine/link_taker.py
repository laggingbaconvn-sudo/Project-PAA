# -*- coding: utf-8 -*-
"""
LinkingEngine / link_taker.py — System-Level Focused Node Selector & Linker

ĐẶC TẢ VÀ NGUYÊN TẮC:
1. "links" và "focused" không thuộc quyền của bất kỳ AI/LLM nào mà hoàn toàn
   thuộc quyền điều phối của System (Deterministic Rule-Based / System Engine).
2. Thư viện được tách riêng biệt để có thể import và tái sử dụng ở nhiều nơi
   (MemoryModule, Server, Background Jobs, Toolchains).
3. Giao diện chuẩn:
   - linktaker.take(): Tự động chọn 1 Focused node, né 20 Focused gần nhất.
   - linktaker.link(node_id, focused_id=None): Tự động tìm và ghép các cấp dưới phù hợp nhất.
   - linktaker.autolink(focused_id): Tự động quét lan truyền ghép toàn bộ mạng lưới cho Focused.
4. Điều kiện nghiệp vụ:
   - Ngưỡng nạp vào Focused: Overlap đặc trưng >= 25% (dưới 25% từ chối).
   - Cấp dưới phải có độ tương thích <= cấp trên (ngang hoặc thấp hơn).
   - Ưu tiên: Điểm tương đồng cao hơn -> Nội dung ngắn hơn ("ngắn mà đủ").
   - Chôm chỉa (Steal): Nếu node ở focused khác nhưng bên này vượt trội hơn (> steal_margin).
   - Shared Link: Nếu độ lệch giữa 2 focused nằm trong khoảng <= shared_margin (được cấp thêm 10 link riêng).
   - Node Block: Khi node đủ 10 link và không còn slot mở rộng ra ngoài.
"""

import json
import logging
import os
import random
import re
import threading
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

logger = logging.getLogger("LinkingEngine.LinkTaker")

# Đường dẫn mặc định lưu trữ vector 20 Focused gần nhất
DEFAULT_DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"
)
DEFAULT_HISTORY_FILE = os.path.join(DEFAULT_DATA_DIR, "recent_focused.json")
MAX_FOCUSED_HISTORY = 20
MAX_LINKS_PER_NODE = 10
MIN_OVERLAP_RATIO = 0.25
STEAL_MARGIN = 0.15
SHARED_MARGIN = 0.15


class LinkTaker:
    """
    Framework chọn Focused Node và ghép Link phân cấp cấp System.
    """

    def __init__(
        self,
        history_file: str = DEFAULT_HISTORY_FILE,
        max_history: int = MAX_FOCUSED_HISTORY,
    ):
        self.history_file = history_file
        self.max_history = max_history
        self._lock = threading.Lock()
        self.recent_focused: List[str] = []
        self._load_history()

    def _atomic_write_json(self, filepath: str, data: Any) -> None:
        """Ghi file an toàn qua file tạm thời."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        tmp_path = f"{filepath}.tmp.{os.getpid()}_{threading.get_ident()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, filepath)

    def _load_history(self) -> None:
        """Đọc vector lịch sử các node Focused gần nhất từ đĩa."""
        if os.path.isfile(self.history_file):
            try:
                with open(self.history_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        self.recent_focused = [str(x) for x in data][-self.max_history:]
                    else:
                        self.recent_focused = []
            except Exception as e:
                logger.warning("Không thể đọc file history %s: %s", self.history_file, e)
                self.recent_focused = []
        else:
            self.recent_focused = []

    def _save_history(self) -> None:
        """Lưu vector lịch sử ra đĩa."""
        try:
            self._atomic_write_json(self.history_file, self.recent_focused)
        except Exception as e:
            logger.warning("Không thể lưu file history %s: %s", self.history_file, e)

    def get_history(self) -> List[str]:
        """Trả về bản sao vector các node đã từng làm Focused gần nhất (tối đa 20)."""
        with self._lock:
            return list(self.recent_focused)

    def reset_history(self) -> None:
        """Xóa sạch lịch sử Focused (thường dùng trong unit test hoặc reset)."""
        with self._lock:
            self.recent_focused = []
            self._save_history()

    def record_focused(self, node_id: str) -> None:
        """
        Ghi nhận một node trở thành Focused (bằng cách chọn tự động hoặc đảo chính).
        Đẩy vào cuối vector và duy trì độ dài tối đa 20.
        """
        if not node_id:
            return
        node_id_str = str(node_id)
        with self._lock:
            if node_id_str in self.recent_focused:
                self.recent_focused.remove(node_id_str)
            self.recent_focused.append(node_id_str)
            if len(self.recent_focused) > self.max_history:
                self.recent_focused = self.recent_focused[-self.max_history:]
            self._save_history()

    # =========================================================================
    # 1. LINKTAKER.TAKE(): CHỌN FOCUSED VÀ NÉ 20 THẰNG GẦN NHẤT
    # =========================================================================
    def take(
        self,
        domain: Optional[str] = None,
        candidates: Optional[List[Union[str, Dict[str, Any]]]] = None,
        exclude_ids: Optional[Iterable[str]] = None,
        auto_record: bool = True,
        return_dict: bool = False,
    ) -> Optional[Union[str, Dict[str, Any]]]:
        """
        Tự động tìm và chọn ra một node làm Focused.

        Quy trình:
        1. Thu thập danh sách ứng viên (từ tham số `candidates` hoặc từ `storage.list_nodes(domain)`).
        2. Loại trừ các node nằm trong `exclude_ids` và các node trong vector lịch sử 20 Focused gần nhất.
        3. Chọn ngẫu nhiên 1 node trong các ứng viên hợp lệ còn lại.
        4. Nếu toàn bộ ứng viên đều đã nằm trong lịch sử 20 node gần nhất:
           -> Fallback chọn node xuất hiện sớm nhất trong lịch sử (Least Recently Used) để không bị nghẽn.
        5. Ghi nhận node được chọn vào vector lịch sử (nếu auto_record=True).
        """
        extra_excludes = set(str(x) for x in (exclude_ids or []))

        # 1. Lấy danh sách ứng viên
        node_dict_map: Dict[str, Dict[str, Any]] = {}
        candidate_ids: List[str] = []

        if candidates is not None:
            for item in candidates:
                if isinstance(item, dict):
                    nid = str(item.get("id", ""))
                    if nid:
                        candidate_ids.append(nid)
                        node_dict_map[nid] = item
                elif isinstance(item, str) and item:
                    candidate_ids.append(item)
        else:
            try:
                from MemoryModule.storage import storage
                raw_nodes = storage.list_nodes(domain=domain)
                for n in raw_nodes:
                    nid = str(n.get("id", ""))
                    if nid:
                        candidate_ids.append(nid)
                        node_dict_map[nid] = n
            except Exception as e:
                logger.error("LinkTaker không thể đọc danh sách node từ storage: %s", e)
                return None

        seen = set()
        unique_candidate_ids = []
        for cid in candidate_ids:
            if cid not in seen:
                seen.add(cid)
                unique_candidate_ids.append(cid)

        pool = [cid for cid in unique_candidate_ids if cid not in extra_excludes]
        if not pool:
            return None

        with self._lock:
            recent_set = set(self.recent_focused)
            eligible = [cid for cid in pool if cid not in recent_set]

            chosen_id: Optional[str] = None

            if eligible:
                chosen_id = random.choice(eligible)
            else:
                def get_history_index(cid: str) -> int:
                    try:
                        return self.recent_focused.index(cid)
                    except ValueError:
                        return -1

                pool_sorted_by_staleness = sorted(pool, key=get_history_index)
                chosen_id = pool_sorted_by_staleness[0]

            if not chosen_id:
                return None

            if auto_record:
                if chosen_id in self.recent_focused:
                    self.recent_focused.remove(chosen_id)
                self.recent_focused.append(chosen_id)
                if len(self.recent_focused) > self.max_history:
                    self.recent_focused = self.recent_focused[-self.max_history:]
                self._save_history()

        if return_dict:
            if chosen_id in node_dict_map:
                return node_dict_map[chosen_id]
            try:
                from MemoryModule.storage import storage
                node_data = storage.read_node(chosen_id)
                if node_data:
                    return node_data
            except Exception:
                pass
            return {"id": chosen_id}

        return chosen_id

    # =========================================================================
    # CÁC HÀM BỔ TRỢ TÍNH TOÁN ĐẶC TRƯNG & TƯƠNG ĐỒNG
    # =========================================================================
    @staticmethod
    def _extract_feature_set(node: Dict[str, Any]) -> Set[Any]:
        """Trích xuất tập đặc trưng từ node_data (indices, raw concepts, hoặc từ ngữ)."""
        feats = set(node.get("feature_indices", []))
        if feats:
            return feats
        raw = node.get("metadata", {}).get("features_raw", [])
        if raw:
            return set(str(r).lower() for r in raw)
        content = str(node.get("content", "")).lower()
        return set(re.findall(r"\w+", content))

    def _compute_overlap_ratio(
        self, candidate_node: Dict[str, Any], focused_node: Dict[str, Any]
    ) -> float:
        """
        Tính tỷ lệ bao phủ đặc trưng của candidate so với focused:
        Overlap = |Features(Cand) ∩ Features(Foc)| / |Features(Cand)|
        Nếu candidate dưới 25% (0.25) thì không đủ khả năng vào focused.
        """
        c_feats = self._extract_feature_set(candidate_node)
        f_feats = self._extract_feature_set(focused_node)
        if not c_feats or not f_feats:
            return 0.0
        return len(c_feats & f_feats) / len(c_feats)

    def _compute_affinity(
        self, node_a: Dict[str, Any], node_b: Dict[str, Any]
    ) -> float:
        """
        Tính độ tương đồng tổng hợp giữa 2 node trên thang [0.0, 1.0].
        Kết hợp Overlap ratio và Jaccard similarity.
        """
        a_feats = self._extract_feature_set(node_a)
        b_feats = self._extract_feature_set(node_b)
        if not a_feats or not b_feats:
            return 0.0
        intersection = len(a_feats & b_feats)
        if intersection == 0:
            return 0.0
        overlap = intersection / min(len(a_feats), len(b_feats))
        jaccard = intersection / len(a_feats | b_feats)
        return round((overlap * 0.6) + (jaccard * 0.4), 4)

    # =========================================================================
    # 2. LINKTAKER.LINK(): TỰ ĐỘNG TÌM VÀ GHÉP CẤP DƯỚI THÍCH HỢP NHẤT
    # =========================================================================
    def link(
        self,
        node_id: str,
        focused_id: Optional[str] = None,
        candidate_pool: Optional[List[Dict[str, Any]]] = None,
        domain: Optional[str] = None,
        max_links_per_node: int = MAX_LINKS_PER_NODE,
        steal_margin: float = STEAL_MARGIN,
        shared_margin: float = SHARED_MARGIN,
        min_overlap_ratio: float = MIN_OVERLAP_RATIO,
        auto_save: bool = True,
    ) -> List[str]:
        """
        Tự động tìm các 'cấp dưới' thích hợp nhất cho node_id:
        - Có độ tương thích đặc điểm thấp hơn hoặc ngang node_id.
        - Đạt ngưỡng tối thiểu >= 25% đặc trưng với Focused.
        - Chưa bị link trong mạng link hiện tại.
        - Nếu ở Focused khác:
            + 'Chôm chỉa' nếu bên mình phù hợp hơn (> steal_margin).
            + 'Shared link' nếu độ lệch nằm trong khoảng <= shared_margin (cấp thêm 10 slot riêng).
        - Ưu tiên: Tương đồng cao hơn -> Nội dung ngắn hơn.
        """
        node_id = str(node_id)
        node_map: Dict[str, Dict[str, Any]] = {}

        # 1. Thu thập ứng viên
        if candidate_pool is not None:
            for item in candidate_pool:
                if isinstance(item, dict) and item.get("id"):
                    node_map[str(item["id"])] = item
        else:
            try:
                from MemoryModule.storage import storage
                raw_nodes = storage.list_nodes(domain=domain)
                for n in raw_nodes:
                    if n.get("id"):
                        node_map[str(n["id"])] = n
            except Exception as e:
                logger.error("LinkTaker không thể đọc storage trong link(): %s", e)
                return []

        # 2. Xác định current_node
        current_node = node_map.get(node_id)
        if not current_node and candidate_pool is None:
            try:
                from MemoryModule.storage import storage
                current_node = storage.read_node(node_id)
                if current_node:
                    node_map[node_id] = current_node
            except Exception:
                pass

        if not current_node:
            logger.warning("Node %s không tồn tại để link.", node_id)
            return []

        # 3. Xác định focused_id và focused_node
        if not focused_id:
            focused_id = (
                current_node.get("cluster_id")
                or current_node.get("focused_id")
                or node_id
            )
        focused_id = str(focused_id)

        focused_node = node_map.get(focused_id)
        if not focused_node and candidate_pool is None:
            try:
                from MemoryModule.storage import storage
                focused_node = storage.read_node(focused_id)
                if focused_node:
                    node_map[focused_id] = focused_node
            except Exception:
                pass

        if not focused_node:
            focused_node = current_node
            focused_id = str(current_node["id"])

        if not focused_node.get("cluster_id"):
            focused_node["cluster_id"] = focused_id
        if not current_node.get("cluster_id"):
            current_node["cluster_id"] = focused_id

        # 4. Kiểm tra số slot link khả dụng của current_node trong cluster của focused_id
        cluster_links = current_node.setdefault("cluster_links", {})
        foc_links = cluster_links.setdefault(focused_id, [])

        available_slots = max_links_per_node - len(foc_links)
        if available_slots <= 0:
            current_node["is_block"] = True
            return []

        # 5. Tính độ tương thích của current_node với focused_node
        if current_node["id"] == focused_id:
            current_aff = 1.0
        else:
            current_aff = self._compute_affinity(current_node, focused_node)

        # 6. Các node đã link trực tiếp với current_node
        already_linked = set(
            l["target_id"] if isinstance(l, dict) else str(l) for l in foc_links
        )
        already_linked.add(node_id)

        # 7. Quét và lọc các ứng viên cấp dưới phù hợp
        scored_candidates: List[Dict[str, Any]] = []

        for c_id, cand in node_map.items():
            if c_id in already_linked:
                continue

            # Ràng buộc 1: Overlap tối thiểu >= 25% với focused
            overlap = self._compute_overlap_ratio(cand, focused_node)
            if overlap < min_overlap_ratio:
                continue

            # Ràng buộc 2: Cấp dưới phải có affinity <= current_node (ngang hoặc thấp hơn)
            cand_foc_aff = self._compute_affinity(cand, focused_node)
            if cand_foc_aff > current_aff + 0.0001:
                continue

            # Ràng buộc 3: Kiểm tra trạng thái Focused khác (Chôm chỉa vs Shared)
            other_foc = cand.get("cluster_id")
            action = "link"

            if other_foc and other_foc != focused_id:
                other_foc_node = node_map.get(other_foc)
                if not other_foc_node and candidate_pool is None:
                    try:
                        from MemoryModule.storage import storage
                        other_foc_node = storage.read_node(other_foc)
                    except Exception:
                        other_foc_node = None

                if other_foc_node:
                    aff_other = self._compute_affinity(cand, other_foc_node)
                    diff = cand_foc_aff - aff_other

                    if diff > steal_margin:
                        # Bên mình phù hợp hơn hẳn -> Chôm chỉa!
                        action = "steal"
                    elif (
                        abs(diff) <= shared_margin
                        and cand_foc_aff >= min_overlap_ratio
                        and aff_other >= min_overlap_ratio
                    ):
                        # Độ lệch nhỏ trong ngưỡng -> Shared Link!
                        action = "shared"
                    else:
                        # Thuộc về bên kia mạnh hơn, bỏ qua
                        continue

            # Ràng buộc 4: Điểm tương đồng và độ súc tích
            cand_curr_sim = self._compute_affinity(cand, current_node)
            ranking_score = round((cand_curr_sim * 0.6) + (cand_foc_aff * 0.4), 4)
            content_len = len(str(cand.get("content", "")).split())

            scored_candidates.append({
                "node": cand,
                "score": ranking_score,
                "word_count": content_len,
                "action": action,
                "id": c_id,
            })

        if not scored_candidates:
            return []

        # 8. Sắp xếp: Điểm cao nhất trước -> Bằng điểm: nội dung ngắn hơn ưu tiên trước
        scored_candidates.sort(key=lambda x: (x["score"], -x["word_count"]), reverse=True)
        chosen_candidates = scored_candidates[:available_slots]

        # 9. Thực thi ghép link 2 chiều
        linked_ids: List[str] = []

        for item in chosen_candidates:
            cand = item["node"]
            c_id = item["id"]
            action = item["action"]
            score = item["score"]

            if action == "steal":
                old_foc = cand.get("cluster_id")
                cand["cluster_id"] = focused_id
                cand["stolen_from"] = old_foc
                cand["is_shared"] = False
                cand["shared_clusters"] = [focused_id]
            elif action == "shared":
                cand["is_shared"] = True
                sc = cand.setdefault("shared_clusters", [])
                if cand.get("cluster_id") and cand["cluster_id"] not in sc:
                    sc.append(cand["cluster_id"])
                if focused_id not in sc:
                    sc.append(focused_id)
            else:
                if not cand.get("cluster_id"):
                    cand["cluster_id"] = focused_id
                    cand["shared_clusters"] = [focused_id]

            # Thêm link chiều xuôi (current_node -> child)
            foc_links.append({
                "target_id": c_id,
                "weight": score,
                "rel": "branch",
                "direction": "outward",
            })

            # Thêm link chiều ngược (child -> current_node)
            c_cluster_links = cand.setdefault("cluster_links", {})
            c_foc_links = c_cluster_links.setdefault(focused_id, [])
            c_foc_links.append({
                "target_id": node_id,
                "weight": score,
                "rel": "focused",
                "direction": "inward_to_focus",
            })

            # Cập nhật danh sách links phẳng tương thích ngược
            current_node["links"] = sorted(
                list(set(current_node.get("links", []) + [c_id]))
            )
            cand["links"] = sorted(list(set(cand.get("links", []) + [node_id])))

            if len(c_foc_links) >= max_links_per_node:
                cand["is_block"] = True

            linked_ids.append(c_id)

            if auto_save and candidate_pool is None:
                try:
                    from MemoryModule.storage import storage
                    storage.update_node(cand)
                except Exception as e:
                    logger.warning("Không thể lưu candidate %s: %s", c_id, e)

        if len(foc_links) >= max_links_per_node:
            current_node["is_block"] = True

        if auto_save and candidate_pool is None:
            try:
                from MemoryModule.storage import storage
                storage.update_node(current_node)
            except Exception as e:
                logger.warning("Không thể lưu current_node %s: %s", node_id, e)

        return linked_ids

    # =========================================================================
    # 3. LINKTAKER.AUTOLINK(): ĐỆ QUY TỰ ĐỘNG LINK TOÀN BỘ MẠNG LƯỚI CHO FOCUSED
    # =========================================================================
    def autolink(
        self,
        focused_id: str,
        candidate_pool: Optional[List[Dict[str, Any]]] = None,
        domain: Optional[str] = None,
        max_depth: int = 10,
        max_links_per_node: int = MAX_LINKS_PER_NODE,
        steal_margin: float = STEAL_MARGIN,
        shared_margin: float = SHARED_MARGIN,
        min_overlap_ratio: float = MIN_OVERLAP_RATIO,
        auto_save: bool = True,
    ) -> Dict[str, Any]:
        """
        Tự động link toàn bộ các node chưa được link cho một Focused cụ thể:
        - Quét lan truyền theo từng tầng đồng tâm (F0 -> F1 -> F2 -> ... -> Fn).
        - Duyệt sạch từng tầng cho đến khi mọi Fn đều là Block hoặc không còn node thỏa mãn.
        - Tự động xử lý Shared link và Chôm chỉa nếu có xung đột với Focused khác.
        """
        focused_id = str(focused_id)
        queue = [focused_id]
        visited = {focused_id}
        layers: Dict[int, List[str]] = {0: [focused_id]}
        depth = 0
        total_links_created = 0

        shared_nodes: Set[str] = set()
        stolen_nodes: Set[str] = set()
        blocked_nodes: Set[str] = set()

        node_map: Dict[str, Dict[str, Any]] = {}
        if candidate_pool is not None:
            for item in candidate_pool:
                if isinstance(item, dict) and item.get("id"):
                    node_map[str(item["id"])] = item

        while queue and depth < max_depth:
            next_queue: List[str] = []

            for curr_id in queue:
                newly_linked = self.link(
                    node_id=curr_id,
                    focused_id=focused_id,
                    candidate_pool=candidate_pool,
                    domain=domain,
                    max_links_per_node=max_links_per_node,
                    steal_margin=steal_margin,
                    shared_margin=shared_margin,
                    min_overlap_ratio=min_overlap_ratio,
                    auto_save=auto_save,
                )
                total_links_created += len(newly_linked)

                for child_id in newly_linked:
                    child_node = None
                    if candidate_pool:
                        child_node = node_map.get(child_id)
                    else:
                        try:
                            from MemoryModule.storage import storage
                            child_node = storage.read_node(child_id)
                        except Exception:
                            child_node = None

                    if child_node:
                        if child_node.get("is_shared"):
                            shared_nodes.add(child_id)
                        if child_node.get("stolen_from"):
                            stolen_nodes.add(child_id)
                        if child_node.get("is_block"):
                            blocked_nodes.add(child_id)

                    if child_id not in visited:
                        visited.add(child_id)
                        # Nếu node chưa bị Block thì mới tiếp tục mở rộng ở tầng sau
                        if not (child_node and child_node.get("is_block")):
                            next_queue.append(child_id)

            depth += 1
            if next_queue:
                layers[depth] = next_queue
            queue = next_queue

        return {
            "focused_id": focused_id,
            "total_nodes_in_cluster": len(visited),
            "total_links_created": total_links_created,
            "depth_reached": len(layers) - 1,
            "layers": layers,
            "shared_nodes": sorted(list(shared_nodes)),
            "stolen_nodes": sorted(list(stolen_nodes)),
            "blocked_nodes": sorted(list(blocked_nodes)),
            "status": "completed",
        }


# Khởi tạo singleton mặc định để import và gọi trực tiếp: linktaker.take(), linktaker.link(), linktaker.autolink()
linktaker = LinkTaker()
