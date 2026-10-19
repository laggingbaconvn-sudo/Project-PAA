# -*- coding: utf-8 -*-
"""
LinkingEngine / link_taker.py — System-Level Focused Node Selector & Linker

ĐẶC TẢ VÀ NGUYÊN TẮC:
1. "links" và "focused" không thuộc quyền của bất kỳ AI/LLM nào mà hoàn toàn
   thuộc quyền điều phối của System (Deterministic Rule-Based / System Engine).
2. Thống nhất thuật ngữ:
   - "Focused Node" = Node trung tâm.
   - "Focused Link" = Link xung quanh node trung tâm (trỏ về hoặc gắn trực tiếp với Node trung tâm).
   - "Branch Node" = Node vệ tinh/nhánh.
3. Giao diện chuẩn của framework:
   - linktaker.take(): Tự động chọn 1 Node trung tâm (Focused), né 20 Focused gần nhất.
   - linktaker.link(node_id, focused_id=None): Tự động tìm và ghép các cấp dưới phù hợp nhất.
   - linktaker.autolink(focused_id): Tự động reset và quét lan truyền theo tầng đồng tâm cho Focused.
     BẮT BUỘC chạy trên một Node trung tâm (Focused Node). Nếu chạy trên Branch node thuộc Focused khác
     sẽ báo lỗi: LinkingError("Linking Error: Required Focused Node").
   - linktaker.findlink(node_id): Tìm Node trung tâm phù hợp nhất cho node mới; nếu Focused đầy slot
     thì link vào Branch phù hợp và biến nó thành Shared; nếu không có Focused nào thì tự trở thành Focused.
   - linktaker.delete(node_id): Xóa sạch node khỏi mọi Focused nó tham gia; nếu Focused bị sụt dưới 25 nodes,
     tự động kích hoạt autolink() lại từ đầu cho Focused đó.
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
RECLUSTER_THRESHOLD = 25  # Ngưỡng 25 node để kích hoạt autolink lại khi bị sụt giảm


class LinkingError(Exception):
    """Lỗi nghiệp vụ phát sinh từ LinkingEngine."""
    pass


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
        Ghi nhận một node trở thành Node trung tâm (Focused).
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

    def is_focused_node(self, node: Optional[Dict[str, Any]]) -> bool:
        """Kiểm tra xem một node có phải là Node trung tâm (Focused Node) hay không."""
        if not node or not isinstance(node, dict):
            return False
        nid = str(node.get("id", ""))
        role = str(node.get("role", "")).lower()
        cluster_id = str(node.get("cluster_id", ""))

        if role == "focused" or (cluster_id and cluster_id == nid):
            return True

        if nid in self.recent_focused and (not cluster_id or cluster_id == nid):
            return True

        return False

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
        Tự động tìm và chọn ra một Node trung tâm (Focused).
        """
        extra_excludes = set(str(x) for x in (exclude_ids or []))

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
        - Ưu tiên: Tương đồng cao hơn -> Nội dung ngắn hơn ("ngắn mà đủ").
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

        # 3. Xác định focused_id và focused_node (Node trung tâm)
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
                        action = "steal"
                    elif (
                        abs(diff) <= shared_margin
                        and cand_foc_aff >= min_overlap_ratio
                        and aff_other >= min_overlap_ratio
                    ):
                        action = "shared"
                    else:
                        continue

            # Ràng buộc 4: Điểm tương đồng và độ súc tích (ngắn hơn ưu tiên trước khi bằng điểm)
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
        Tự động link toàn bộ các node chưa được link cho một Node trung tâm (Focused Node):
        - BẮT BUỘC tham số đầu vào phải là một Focused Node. Nếu là node thường/branch thuộc
          Focused khác, báo lỗi: LinkingError("Linking Error: Required Focused Node").
        - Nếu Focused Node đã có link, tự động reset/xóa sạch toàn bộ link cũ trong cluster
          (đối với Shared link thì chỉ xóa khoang link của Focused này, giữ nguyên các Focused khác).
        - Quét lan truyền theo từng tầng đồng tâm (F0 -> F1 -> F2 -> ... -> Fn).
        """
        focused_id = str(focused_id)
        node_map: Dict[str, Dict[str, Any]] = {}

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
                logger.error("LinkTaker không thể đọc storage trong autolink: %s", e)
                raise LinkingError(f"Storage read error: {e}")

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
            raise LinkingError("Linking Error: Required Focused Node")

        # RÀNG BUỘC: Buộc phải là một Focused Node (Node trung tâm)
        if not self.is_focused_node(focused_node):
            raise LinkingError("Linking Error: Required Focused Node")

        # Đảm bảo vai trò Focused
        focused_node["role"] = "focused"
        focused_node["cluster_id"] = focused_id
        if "shared_clusters" not in focused_node:
            focused_node["shared_clusters"] = [focused_id]

        # ---------------------------------------------------------------------
        # RESET TOÀN BỘ LINK CŨ TRONG CLUSTER NÀY NẾU FOCUSED NODE ĐÃ TỪNG LINK
        # ---------------------------------------------------------------------
        foc_cl = focused_node.get("cluster_links", {})
        if focused_id in foc_cl and foc_cl[focused_id]:
            # Quét dọn các node từng dính líu đến focused_id
            for nid, n in list(node_map.items()):
                if nid == focused_id:
                    continue
                cl = n.get("cluster_links", {})
                if focused_id in cl:
                    # Rút các target liên quan đến focused_id khỏi flattened links
                    targets_to_purge = set(
                        l["target_id"] if isinstance(l, dict) else str(l)
                        for l in cl[focused_id]
                    )
                    targets_to_purge.add(focused_id)
                    del cl[focused_id]

                    curr_links = set(n.get("links", []))
                    n["links"] = sorted(list(curr_links - targets_to_purge))

                    sc = n.get("shared_clusters", [])
                    if focused_id in sc:
                        sc.remove(focused_id)

                    if len(sc) <= 1:
                        n["is_shared"] = False
                        n["cluster_id"] = sc[0] if sc else None
                    else:
                        n["is_shared"] = True

                    n["role"] = "branch"
                    n["is_block"] = False

                    if auto_save and candidate_pool is None:
                        try:
                            from MemoryModule.storage import storage
                            storage.update_node(n)
                        except Exception:
                            pass

            # Xóa khoang link của focused_node
            focused_node["cluster_links"][focused_id] = []
            focused_node["links"] = []
            focused_node["is_block"] = False

            if auto_save and candidate_pool is None:
                try:
                    from MemoryModule.storage import storage
                    storage.update_node(focused_node)
                except Exception:
                    pass

        # ---------------------------------------------------------------------
        # BẮT ĐẦU QUÉT LAN TRUYỀN ĐỒNG TÂM (CONCENTRIC BFS EXPANSION)
        # ---------------------------------------------------------------------
        queue = [focused_id]
        visited = {focused_id}
        layers: Dict[int, List[str]] = {0: [focused_id]}
        depth = 0
        total_links_created = 0

        shared_nodes: Set[str] = set()
        stolen_nodes: Set[str] = set()
        blocked_nodes: Set[str] = set()

        while queue and depth < max_depth:
            next_queue: List[str] = []

            for curr_id in queue:
                newly_linked = self.link(
                    node_id=curr_id,
                    focused_id=focused_id,
                    candidate_pool=candidate_pool or list(node_map.values()),
                    domain=domain,
                    max_links_per_node=max_links_per_node,
                    steal_margin=steal_margin,
                    shared_margin=shared_margin,
                    min_overlap_ratio=min_overlap_ratio,
                    auto_save=auto_save,
                )
                total_links_created += len(newly_linked)

                for child_id in newly_linked:
                    child_node = node_map.get(child_id)
                    if not child_node and candidate_pool is None:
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

    # =========================================================================
    # 4. LINKTAKER.FINDLINK(): TÌM FOCUSED PHÙ HỢP NHẤT CHO NODE MỚI
    # =========================================================================
    def findlink(
        self,
        node_id: str,
        candidate_pool: Optional[List[Dict[str, Any]]] = None,
        domain: Optional[str] = None,
        min_overlap_ratio: float = MIN_OVERLAP_RATIO,
        max_links_per_node: int = MAX_LINKS_PER_NODE,
        auto_save: bool = True,
    ) -> Dict[str, Any]:
        """
        Khi có một node mới, findlink() tìm Focused phù hợp nhất lúc đó để link vào:
        - Nếu có Focused phù hợp và còn slot: link trực tiếp vào Focused.
        - Nếu có Focused phù hợp nhưng Focused đã hết chỗ: tự động link vào một trong
          các Branch phù hợp và biến node đó thành Shared (ngoại trừ Focused).
        - Nếu thật sự không có Focused nào phù hợp (overlap < 25% hoặc chưa có Focused nào):
          bản thân nó tự trở thành Focused mới (Node trung tâm).
        """
        node_id = str(node_id)
        node_map: Dict[str, Dict[str, Any]] = {}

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
                logger.error("LinkTaker không thể đọc storage trong findlink: %s", e)
                return {"status": "error", "message": str(e)}

        node_data = node_map.get(node_id)
        if not node_data and candidate_pool is None:
            try:
                from MemoryModule.storage import storage
                node_data = storage.read_node(node_id)
                if node_data:
                    node_map[node_id] = node_data
            except Exception:
                pass

        if not node_data:
            return {"status": "error", "message": f"Node {node_id} không tồn tại"}

        # 1. Tìm các Node trung tâm (Focused Nodes) hiện có trong hệ thống
        existing_focused = [
            n for n in node_map.values()
            if n["id"] != node_id and self.is_focused_node(n)
        ]

        # 2. Nếu chưa có bất kỳ Focused Node nào trong hệ thống -> Tự làm Focused!
        if not existing_focused:
            node_data["role"] = "focused"
            node_data["cluster_id"] = node_id
            node_data["shared_clusters"] = [node_id]
            self.record_focused(node_id)
            if auto_save and candidate_pool is None:
                try:
                    from MemoryModule.storage import storage
                    storage.update_node(node_data)
                except Exception:
                    pass
            return {
                "action": "became_focused",
                "node_id": node_id,
                "focused_id": node_id,
                "reason": "no_existing_focused",
            }

        # 3. Chấm điểm tương thích của node mới với các Focused hiện có
        eligible_focused: List[Tuple[float, float, Dict[str, Any]]] = []
        for fn in existing_focused:
            overlap = self._compute_overlap_ratio(node_data, fn)
            if overlap >= min_overlap_ratio:
                aff = self._compute_affinity(node_data, fn)
                eligible_focused.append((aff, overlap, fn))

        # 4. Nếu không có Focused nào đạt >= 25% overlap -> Tự trở thành Focused!
        if not eligible_focused:
            node_data["role"] = "focused"
            node_data["cluster_id"] = node_id
            node_data["shared_clusters"] = [node_id]
            self.record_focused(node_id)
            if auto_save and candidate_pool is None:
                try:
                    from MemoryModule.storage import storage
                    storage.update_node(node_data)
                except Exception:
                    pass
            return {
                "action": "became_focused",
                "node_id": node_id,
                "focused_id": node_id,
                "reason": "no_matching_focused_above_threshold",
            }

        # 5. Có Focused phù hợp: Chọn Focused có affinity cao nhất
        eligible_focused.sort(key=lambda x: (x[0], x[1]), reverse=True)
        best_aff, best_overlap, best_fn = eligible_focused[0]
        best_foc_id = str(best_fn["id"])

        foc_cl = best_fn.setdefault("cluster_links", {})
        foc_links = foc_cl.setdefault(best_foc_id, [])

        # Trường hợp A: Focused còn slot trống (< 10) -> Link thẳng vào Focused!
        if len(foc_links) < max_links_per_node:
            foc_links.append({
                "target_id": node_id,
                "weight": best_aff,
                "rel": "branch",
                "direction": "outward",
            })
            node_cl = node_data.setdefault("cluster_links", {})
            node_cl[best_foc_id] = [{
                "target_id": best_foc_id,
                "weight": best_aff,
                "rel": "focused",
                "direction": "inward_to_focus",
            }]
            node_data["role"] = "branch"
            node_data["cluster_id"] = best_foc_id
            node_data["shared_clusters"] = [best_foc_id]

            best_fn["links"] = sorted(list(set(best_fn.get("links", []) + [node_id])))
            node_data["links"] = sorted(list(set(node_data.get("links", []) + [best_foc_id])))

            if len(foc_links) >= max_links_per_node:
                best_fn["is_block"] = True

            if auto_save and candidate_pool is None:
                try:
                    from MemoryModule.storage import storage
                    storage.update_node(best_fn)
                    storage.update_node(node_data)
                except Exception:
                    pass

            return {
                "action": "linked_to_focused",
                "node_id": node_id,
                "focused_id": best_foc_id,
                "target_id": best_foc_id,
                "affinity": best_aff,
            }

        # Trường hợp B: Focused đã hết chỗ (>= 10) -> Link vào một Branch phù hợp và biến nó thành Shared!
        cluster_branches = [
            n for n in node_map.values()
            if n["id"] != best_foc_id
            and n["id"] != node_id
            and (n.get("cluster_id") == best_foc_id or best_foc_id in n.get("shared_clusters", []))
        ]

        scored_branches = []
        for br in cluster_branches:
            br_cl = br.setdefault("cluster_links", {})
            br_links = br_cl.setdefault(best_foc_id, [])
            if len(br_links) < max_links_per_node:
                aff = self._compute_affinity(node_data, br)
                scored_branches.append((aff, len(str(br.get("content", "")).split()), br))

        if scored_branches:
            # Chọn Branch tương đồng cao nhất, nội dung ngắn hơn ưu tiên trước
            scored_branches.sort(key=lambda x: (x[0], -x[1]), reverse=True)
            target_br = scored_branches[0][2]
            target_aff = scored_branches[0][0]
            target_id = str(target_br["id"])

            target_br["cluster_links"][best_foc_id].append({
                "target_id": node_id,
                "weight": target_aff,
                "rel": "branch",
                "direction": "outward",
            })
            node_data.setdefault("cluster_links", {})[best_foc_id] = [{
                "target_id": target_id,
                "weight": target_aff,
                "rel": "branch",
                "direction": "inward_to_focus",
            }]
            node_data["role"] = "branch"
            node_data["cluster_id"] = best_foc_id
            node_data["shared_clusters"] = [best_foc_id]

            # Biến target_br thành Shared Link (do phải gánh thêm liên kết cưỡng bức)
            target_br["is_shared"] = True
            sc = target_br.setdefault("shared_clusters", [])
            if best_foc_id not in sc:
                sc.append(best_foc_id)

            target_br["links"] = sorted(list(set(target_br.get("links", []) + [node_id])))
            node_data["links"] = sorted(list(set(node_data.get("links", []) + [target_id])))

            if auto_save and candidate_pool is None:
                try:
                    from MemoryModule.storage import storage
                    storage.update_node(target_br)
                    storage.update_node(node_data)
                except Exception:
                    pass

            return {
                "action": "linked_to_branch_as_shared",
                "node_id": node_id,
                "focused_id": best_foc_id,
                "target_id": target_id,
                "affinity": target_aff,
            }

        # Nếu cả Branch cũng không còn slot nào -> Buộc phải tự trở thành Focused mới
        node_data["role"] = "focused"
        node_data["cluster_id"] = node_id
        node_data["shared_clusters"] = [node_id]
        self.record_focused(node_id)
        if auto_save and candidate_pool is None:
            try:
                from MemoryModule.storage import storage
                storage.update_node(node_data)
            except Exception:
                pass

        return {
            "action": "became_focused",
            "node_id": node_id,
            "focused_id": node_id,
            "reason": "cluster_full_became_new_focused",
        }

    # =========================================================================
    # 5. LINKTAKER.DELETE(): XÓA NODE & AUTO-RECLUSTER KHI FOCUSED < 25
    # =========================================================================
    def delete(
        self,
        node_id: str,
        candidate_pool: Optional[List[Dict[str, Any]]] = None,
        domain: Optional[str] = None,
        auto_save: bool = True,
    ) -> Dict[str, Any]:
        """
        Khi có node cần xóa:
        - Xóa node khỏi mọi Focused nó đang ở trong (gọt sạch link 2 chiều).
        - Nếu node là Focused Node, hủy đăng ký trong recent_focused.
        - Đếm số node còn lại trong các Focused bị ảnh hưởng. Nếu Focused nào bị
          sụt dưới 25 nodes, tự động chạy lại lệnh autolink() từ đầu cho Focused đó.
        """
        node_id = str(node_id)
        node_map: Dict[str, Dict[str, Any]] = {}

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
                logger.error("LinkTaker không thể đọc storage trong delete: %s", e)
                return {"status": "error", "message": str(e)}

        target_node = node_map.get(node_id)
        if not target_node and candidate_pool is None:
            try:
                from MemoryModule.storage import storage
                target_node = storage.read_node(node_id)
            except Exception:
                pass

        if not target_node:
            return {"status": "not_found", "node_id": node_id, "deleted": False}

        # 1. Thu thập các Focused bị ảnh hưởng
        clusters_affected: Set[str] = set(target_node.get("shared_clusters", []))
        if target_node.get("cluster_id"):
            clusters_affected.add(str(target_node["cluster_id"]))

        was_focused = self.is_focused_node(target_node)
        if was_focused:
            with self._lock:
                if node_id in self.recent_focused:
                    self.recent_focused.remove(node_id)
                    self._save_history()

        # 2. Gọt sạch mọi link 2 chiều trỏ về node_id ở tất cả các node khác
        for nid, n in list(node_map.items()):
            if nid == node_id:
                continue

            modified = False
            cl = n.get("cluster_links", {})
            for foc_key, links_list in list(cl.items()):
                new_links = [
                    l for l in links_list
                    if (l["target_id"] if isinstance(l, dict) else str(l)) != node_id
                ]
                if len(new_links) != len(links_list):
                    cl[foc_key] = new_links
                    modified = True

            curr_links = n.get("links", [])
            if node_id in curr_links:
                n["links"] = [l for l in curr_links if l != node_id]
                modified = True

            if was_focused and n.get("cluster_id") == node_id:
                n["cluster_id"] = None
                n["is_block"] = False
                modified = True

            if modified and auto_save and candidate_pool is None:
                try:
                    from MemoryModule.storage import storage
                    storage.update_node(n)
                except Exception:
                    pass

        # 3. Xóa node vật lý
        if candidate_pool is not None:
            if target_node in candidate_pool:
                candidate_pool.remove(target_node)
            if node_id in node_map:
                del node_map[node_id]
        else:
            try:
                from MemoryModule.storage import storage
                storage.delete_node(node_id)
                if node_id in node_map:
                    del node_map[node_id]
            except Exception as e:
                logger.warning("Không thể xóa file storage của %s: %s", node_id, e)

        # 4. Kiểm tra ngưỡng 25 nodes cho các Focused bị ảnh hưởng:
        # Nếu số lượng node trong cụm sụt dưới 25 -> Autolink lại từ đầu!
        relinked_clusters: List[Dict[str, Any]] = []

        for foc_id in list(clusters_affected):
            if foc_id == node_id:
                continue  # Node Focused này đã bị xóa, không autolink nó

            remaining_nodes = [
                n for n in node_map.values()
                if n.get("cluster_id") == foc_id or foc_id in n.get("shared_clusters", [])
            ]
            remaining_count = len(remaining_nodes)

            if remaining_count < RECLUSTER_THRESHOLD:
                logger.info(
                    "Focused %s có số lượng node (%d) < 25 sau khi xóa %s -> Kích hoạt autolink lại!",
                    foc_id, remaining_count, node_id
                )
                try:
                    report = self.autolink(
                        focused_id=foc_id,
                        candidate_pool=candidate_pool or list(node_map.values()),
                        domain=domain,
                        auto_save=auto_save,
                    )
                    relinked_clusters.append({
                        "focused_id": foc_id,
                        "remaining_count": remaining_count,
                        "autolink_report": report,
                    })
                except LinkingError as e:
                    logger.debug("Không thể autolink %s: %s", foc_id, e)

        return {
            "status": "success",
            "deleted_node_id": node_id,
            "was_focused": was_focused,
            "clusters_affected": sorted(list(clusters_affected)),
            "relinked_clusters": relinked_clusters,
        }


# Khởi tạo singleton mặc định để import và gọi trực tiếp:
# linktaker.take(), linktaker.link(), linktaker.autolink(), linktaker.findlink(), linktaker.delete()
linktaker = LinkTaker()
