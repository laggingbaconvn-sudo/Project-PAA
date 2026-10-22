# -*- coding: utf-8 -*-
"""
LinkingEngine / link_taker.py — System-Level Focused Node Selector & Linker

ĐẶC TẢ VÀ NGUYÊN TẮC KIẾN TRÚC TOÀN DIỆN:
1. "links" và "focused" không thuộc quyền của bất kỳ AI/LLM nào mà hoàn toàn
   thuộc quyền điều phối của System (Deterministic Rule-Based / System Engine).
2. Thống nhất thuật ngữ:
   - "Focused Node" = Node trung tâm: Giữ mỏ neo trọng trường của cụm, bất tử khi làm Focused.
   - "Focused Link" = Link xung quanh node trung tâm (kết nối trực tiếp hoặc xoay quanh).
   - "Branch Node" = Node vệ tinh/nhánh.
   - "Shared Node" = Một node được share với nhiều Focused Link / nhiều Focused khác nhau.
   - "Block Node" = Một node vì bị link với tất cả các node cấp cao ở trên mà không thể tạo ra nhánh nữa.
3. Phân tầng Domain:
   - "Focused Domain": Domain làm tâm điểm của truy vấn (cung cấp nội dung chính).
   - "Branch Domain": Các domain còn lại (chỉ làm nền/ngữ cảnh phụ trợ kèm theo).
   - "Chủ quyền Châu lục": Mỗi Domain có ít nhất 1 Focused Node riêng. Đảo chính CHỈ diễn ra nội bộ,
     nghiêm cấm Branch khác Domain đảo chính lật đổ Focused Node của Domain khác.
   - "Mặc định Shared Node khi khác Domain": Khi một Focused Node mượn node của Domain khác,
     node đó KHÔNG bị cắt link cũ bên Domain mẹ mà MẶC ĐỊNH trở thành Shared Node (nhận thêm khoang 10 link riêng).
4. Giao diện chuẩn của framework:
   - linktaker.take(): Chọn ngẫu nhiên 1 Node trung tâm, né 20 Focused gần nhất (fallback LRU).
   - linktaker.link(): Tìm cấp dưới phù hợp, chôm chỉa nội domain, shared link đa domain/nội domain, cờ is_block.
   - linktaker.autolink(): Quét lan truyền theo tầng đồng tâm (F0 -> F1 -> F2 -> ...). Bắt buộc là Focused Node
     (nếu không ném LinkingError: Required Focused Node). Reset link cũ trước khi quét lại.
   - linktaker.findlink(): Tìm Focused phù hợp nhất cho node mới; nếu Focused đầy thì link vào Branch và biến nó thành Shared;
     nếu không có ai phù hợp thì tự làm Focused mới.
   - linktaker.delete(): Xóa sạch node khỏi mọi Focused; nếu cụm nào sụt dưới 25 nodes, tự động autolink() lại từ đầu.
   - linktaker.usurp(): Đảo chính thăng cấp Branch lên làm Focused mới, kế thừa toàn bộ di sản (nghiêm cấm xuyên domain).
   - linktaker.ensure_domain_focused(): Bảo đảm mỗi Domain luôn có ít nhất 1 Focused Node.
   - linktaker.retrieve_with_escalation(): Truy hồi 4 cấp độ (Best Match -> Intra-cluster -> Cross-cluster -> Chained Bridges -> Active Clarification).
"""

import json
import logging
import os
import random
import re
import threading
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

from .exceptions import (
    LinkingError,
    RequiredFocusedNodeError,
    CrossDomainUsurpationError,
    NodeNotFoundError,
    StorageLinkingError,
)

logger = logging.getLogger("LinkingEngine.LinkTaker")

# Cấu hình hằng số mặc định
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


class LinkTaker:
    """
    Framework quản lý Node trung tâm và đồ thị liên kết phân cấp cấp System.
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
        """Ghi file an toàn qua file tạm thời để tránh race condition."""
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
        union_size = len(a_feats) + len(b_feats) - intersection
        jaccard = intersection / union_size if union_size > 0 else 0.0
        return round((overlap * 0.6) + (jaccard * 0.4), 4)

    @staticmethod
    def _compute_cluster_depth(
        node_id: str,
        focused_id: str,
        node_map: Dict[str, Dict[str, Any]],
    ) -> float:
        """
        Tính khoảng cách ngắn nhất (depth/layer) từ node_id đến focused_id trong mạng cluster_links[focused_id].
        - focused_id: depth = 0.0
        - F1 (nối trực tiếp với focused_id): depth = 1.0
        - F2: depth = 2.0
        - Node chưa thuộc cụm (hoặc chưa có đường nối tới focused_id): depth = float('inf')
        """
        if node_id == focused_id:
            return 0.0

        node = node_map.get(node_id)
        if not node:
            return float("inf")

        cl = node.get("cluster_links", {}).get(focused_id, [])
        if not cl:
            return float("inf")

        visited = {node_id}
        queue: List[Tuple[str, int]] = [(node_id, 0)]

        while queue:
            curr_id, dist = queue.pop(0)
            curr_node = node_map.get(curr_id)
            if not curr_node:
                continue

            links = curr_node.get("cluster_links", {}).get(focused_id, [])
            for l in links:
                target_id = l["target_id"] if isinstance(l, dict) else str(l)
                if target_id == focused_id:
                    return float(dist + 1)
                if target_id not in visited:
                    visited.add(target_id)
                    queue.append((target_id, dist + 1))

        return float("inf")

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
        - XUYÊN DOMAIN: Nếu node thuộc Domain khác, KHÔNG cắt link Domain mẹ mà MẶC ĐỊNH
          trở thành Shared Node (được cấp thêm 10 slot link riêng).
        - NỘI DOMAIN: Nếu ở Focused khác cùng domain:
            + 'Chôm chỉa' nếu bên mình phù hợp hơn (> steal_margin).
            + 'Shared link' nếu độ lệch nằm trong khoảng <= shared_margin.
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

        # 5. Tính độ tương thích của current_node với focused_node và xác định depth tầng
        if current_node["id"] == focused_id:
            current_aff = 1.0
        else:
            current_aff = self._compute_affinity(current_node, focused_node)

        depth_cache: Dict[str, float] = {}

        def get_node_depth(nid: str) -> float:
            if nid not in depth_cache:
                depth_cache[nid] = self._compute_cluster_depth(nid, focused_id, node_map)
            return depth_cache[nid]

        current_depth = get_node_depth(node_id)

        # 6. Các node đã link trực tiếp với current_node
        already_linked = set(
            l["target_id"] if isinstance(l, dict) else str(l) for l in foc_links
        )
        already_linked.add(node_id)

        # 7. Quét và lọc các ứng viên cấp dưới phù hợp
        scored_candidates: List[Dict[str, Any]] = []

        foc_domain = focused_node.get("domain")

        for c_id, cand in node_map.items():
            if c_id in already_linked:
                continue

            # Ràng buộc 0: Kiểm tra slot khả dụng của ứng viên
            c_foc_links = cand.get("cluster_links", {}).get(focused_id, [])
            if len(c_foc_links) >= max_links_per_node or cand.get("is_block"):
                continue

            # RÀNG BUỘC CHỐNG CLIQUE/ANH EM CÙNG TẦNG TỰ LINK NHAU:
            # Cấp dưới bắt buộc phải ở tầng sâu hơn (depth > current_depth)
            # hoặc là node tự do chưa vào cụm (depth = inf). Tuyệt đối cấm link với anh em cùng tầng hoặc cấp trên.
            cand_depth = get_node_depth(c_id)
            if cand_depth <= current_depth:
                continue

            # Ràng buộc 1: Overlap tối thiểu >= 25% với focused
            overlap = self._compute_overlap_ratio(cand, focused_node)
            if overlap < min_overlap_ratio:
                continue

            # Ràng buộc 2: Cấp dưới phải có affinity <= current_node (ngang hoặc thấp hơn)
            cand_foc_aff = self._compute_affinity(cand, focused_node)
            if cand_foc_aff > current_aff + 0.0001:
                continue

            # Ràng buộc 3: Kiểm tra trạng thái Domain & Cluster
            cand_domain = cand.get("domain")
            action = "link"

            # ĐỊNH LUẬT BẮT BUỘC: Khác Domain MẶC ĐỊNH thành Shared Node (Tuyệt đối không chôm chỉa xuyên Domain)
            if cand_domain and foc_domain and cand_domain != foc_domain:
                action = "shared"
            else:
                # Cùng domain: Kiểm tra trạng thái Focused khác (Chôm chỉa vs Shared nội Domain)
                other_foc = cand.get("cluster_id")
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
        auto: bool = False,
    ) -> Dict[str, Any]:
        """
        Tự động link toàn bộ các node chưa được link cho một Node trung tâm (Focused Node):
        - BẮT BUỘC tham số đầu vào phải là một Focused Node. Nếu là node thường/branch thuộc
          Focused khác và auto=False (mặc định), chặn đứng và báo lỗi:
          RequiredFocusedNodeError("Linking Error: Required Focused Node") để tránh bug.
        - Nếu auto=True: đi thẳng vào Hướng A (Auto-Promotion), tự động thăng cấp node này
          thành Focused Node chính thống với đầy đủ thẩm quyền mỏ neo, sau đó bung toàn bộ
          sức mạnh tạo nên một Focused Link hoàn chỉnh mạnh mẽ.
        - Nếu Focused Node đã có link, tự động reset/xóa sạch toàn bộ link cũ trong cluster
          (đối với Shared link thì chỉ xóa khoang link của Focused này, giữ nguyên các Focused khác).
        - Quét lan truyền theo từng tầng đồng tâm (F0 -> F1 -> F2 -> ... -> Fn).
        """
        focused_id = str(focused_id)
        node_map: Dict[str, Dict[str, Any]] = {}
        was_promoted = False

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
                raise StorageLinkingError(f"Storage read error: {e}")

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
            raise RequiredFocusedNodeError("Linking Error: Required Focused Node")

        # RÀNG BUỘC: Buộc phải là một Focused Node (Node trung tâm)
        if not self.is_focused_node(focused_node):
            if not auto:
                raise RequiredFocusedNodeError("Linking Error: Required Focused Node")

            # HƯỚNG A: TỰ ĐỘNG THĂNG CẤP THÀNH FOCUSED CHÍNH THỐNG (auto=True)
            was_promoted = True
            logger.info("Auto-Promoting non-focused node [%s] to Focused Node (auto=True)", focused_id)
            old_cluster_id = focused_node.get("cluster_id")
            if old_cluster_id and old_cluster_id != focused_id:
                old_foc = node_map.get(old_cluster_id)
                if old_foc:
                    old_links = old_foc.get("links", [])
                    if focused_id in old_links:
                        old_foc["links"] = [l for l in old_links if l != focused_id]
                    old_cl = old_foc.get("cluster_links", {}).get(old_cluster_id, [])
                    old_foc.setdefault("cluster_links", {})[old_cluster_id] = [
                        l for l in old_cl if (l.get("target_id") if isinstance(l, dict) else str(l)) != focused_id
                    ]

            focused_node["role"] = "focused"
            focused_node["cluster_id"] = focused_id
            focused_node["is_shared"] = False
            focused_node["shared_clusters"] = [focused_id]
            self.record_focused(focused_id)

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
            for nid, n in list(node_map.items()):
                if nid == focused_id:
                    continue
                cl = n.get("cluster_links", {})
                if focused_id in cl:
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
            "promoted": was_promoted,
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
            node_data["attention_frozen"] = True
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
            node_data["attention_frozen"] = True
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

        is_cross_domain = (
            node_data.get("domain") and best_fn.get("domain") and node_data.get("domain") != best_fn.get("domain")
        )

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

            if is_cross_domain:
                node_data["is_shared"] = True
                sc = node_data.setdefault("shared_clusters", [])
                if best_foc_id not in sc:
                    sc.append(best_foc_id)
            else:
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
                "is_shared": is_cross_domain,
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

            if is_cross_domain:
                node_data["is_shared"] = True
                sc = node_data.setdefault("shared_clusters", [])
                if best_foc_id not in sc:
                    sc.append(best_foc_id)
            else:
                node_data["cluster_id"] = best_foc_id
                node_data["shared_clusters"] = [best_foc_id]

            # Biến target_br thành Shared Link (do gánh thêm liên kết cưỡng bức)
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

        # Nếu cả Branch cũng không còn slot -> Buộc phải tự làm Focused mới
        node_data["role"] = "focused"
        node_data["cluster_id"] = node_id
        node_data["shared_clusters"] = [node_id]
        node_data["attention_frozen"] = True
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

        # 4. Kiểm tra ngưỡng 25 nodes cho các Focused bị ảnh hưởng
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

    # =========================================================================
    # 6. LINKTAKER.USURP(): ĐẢO CHÍNH THĂNG CẤP BRANCH LÊN LÀM FOCUSED
    # =========================================================================
    def usurp(
        self,
        focused_id: str,
        branch_id: str,
        candidate_pool: Optional[List[Dict[str, Any]]] = None,
        domain: Optional[str] = None,
        auto_save: bool = True,
    ) -> Dict[str, Any]:
        """
        Cơ chế Đảo chính (Branch Usurpation):
        - Khi một Branch giải cứu thành công, nó được thăng cấp lên làm Focused mới.
        - Focused cũ bị giáng cấp xuống làm Branch (attention decay bình thường trở lại).
        - Focused mới kế thừa và liên kết toàn bộ thần dân/link của Focused cũ về mình.
        - RÀNG BUỘC CHỦ QUYỀN CHÂU LỤC: Đảo chính CHỈ diễn ra nội bộ trong cùng 1 Domain!
          Nghiêm cấm Branch khác Domain đảo chính lật đổ Focused Node của Domain khác.
        """
        focused_id = str(focused_id)
        branch_id = str(branch_id)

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
                raise StorageLinkingError(f"Storage error in usurp: {e}")

        old_foc = node_map.get(focused_id)
        if not old_foc and candidate_pool is None:
            try:
                from MemoryModule.storage import storage
                old_foc = storage.read_node(focused_id)
                if old_foc:
                    node_map[focused_id] = old_foc
            except Exception:
                pass

        branch_node = node_map.get(branch_id)
        if not branch_node and candidate_pool is None:
            try:
                from MemoryModule.storage import storage
                branch_node = storage.read_node(branch_id)
                if branch_node:
                    node_map[branch_id] = branch_node
            except Exception:
                pass

        if not old_foc or not branch_node:
            raise NodeNotFoundError(f"Node không tồn tại để đảo chính: {focused_id} hoặc {branch_id}")

        # 1. KIỂM TRA CHỦ QUYỀN CHÂU LỤC (CẤM ĐẢO CHÍNH XUYÊN DOMAIN)
        old_dom = old_foc.get("domain")
        br_dom = branch_node.get("domain")
        if old_dom and br_dom and old_dom != br_dom:
            raise CrossDomainUsurpationError("Cross-Domain Usurpation Prohibited: Branch from different domain cannot overthrow Focused Node")

        # 2. GIÁNG CẤP FOCUSED CŨ
        old_foc["role"] = "branch"
        old_foc["cluster_id"] = branch_id
        old_foc["attention_frozen"] = False

        # 3. THĂNG CẤP BRANCH LÊN LÀM FOCUSED MỚI
        branch_node["role"] = "focused"
        branch_node["cluster_id"] = branch_id
        branch_node["attention_frozen"] = True
        self.record_focused(branch_id)

        # 4. KẾ THỪA TOÀN BỘ DI SẢN / CHUYỂN TOÀN BỘ LINK VỀ FOCUSED MỚI
        old_cluster_links = old_foc.setdefault("cluster_links", {}).get(focused_id, [])
        new_foc_links = branch_node.setdefault("cluster_links", {}).setdefault(branch_id, [])

        new_foc_links.append({
            "target_id": focused_id,
            "weight": 0.95,
            "rel": "branch",
            "direction": "outward"
        })
        old_foc.setdefault("cluster_links", {})[branch_id] = [{
            "target_id": branch_id,
            "weight": 0.95,
            "rel": "focused",
            "direction": "inward_to_focus"
        }]
        del old_foc["cluster_links"][focused_id]

        migrated_count = 0
        for l in old_cluster_links:
            target_id = l["target_id"] if isinstance(l, dict) else str(l)
            if target_id == branch_id or target_id == focused_id:
                continue
            child_node = node_map.get(target_id)
            if not child_node and candidate_pool is None:
                try:
                    from MemoryModule.storage import storage
                    child_node = storage.read_node(target_id)
                except Exception:
                    child_node = None
            if child_node:
                c_links = child_node.setdefault("cluster_links", {})
                if focused_id in c_links:
                    c_links[branch_id] = [
                        {"target_id": branch_id, "weight": 0.85, "rel": "focused", "direction": "inward_to_focus"}
                    ]
                    del c_links[focused_id]
                if child_node.get("cluster_id") == focused_id:
                    child_node["cluster_id"] = branch_id
                if "shared_clusters" in child_node:
                    if focused_id in child_node["shared_clusters"]:
                        child_node["shared_clusters"].remove(focused_id)
                    if branch_id not in child_node["shared_clusters"]:
                        child_node["shared_clusters"].append(branch_id)

                if len(new_foc_links) < MAX_LINKS_PER_NODE:
                    new_foc_links.append({
                        "target_id": target_id,
                        "weight": 0.85,
                        "rel": "branch",
                        "direction": "outward"
                    })
                migrated_count += 1
                if auto_save and candidate_pool is None:
                    try:
                        from MemoryModule.storage import storage
                        storage.update_node(child_node)
                    except Exception:
                        pass

        branch_node["links"] = sorted(list(set([l["target_id"] for l in new_foc_links])))
        old_foc["links"] = [branch_id]

        if auto_save and candidate_pool is None:
            try:
                from MemoryModule.storage import storage
                storage.update_node(old_foc)
                storage.update_node(branch_node)
            except Exception as e:
                logger.warning("Không thể lưu sau đảo chính: %s", e)

        return {
            "status": "usurpation_successful",
            "old_focused_id": focused_id,
            "new_focused_id": branch_id,
            "domain": br_dom,
            "migrated_nodes": migrated_count,
        }

    # =========================================================================
    # 7. ĐẢM BẢO MỖI DOMAIN LUÔN CÓ ÍT NHẤT 1 FOCUSED NODE
    # =========================================================================
    def ensure_domain_focused(
        self,
        domain: str = "user",
        candidate_pool: Optional[List[Dict[str, Any]]] = None,
        auto_save: bool = True,
    ) -> Optional[str]:
        """
        Đảm bảo mỗi Domain luôn có ít nhất 1 Node trung tâm (Focused Node).
        Nếu chưa có, tự động chọn 1 node làm Focused Node của Domain đó.
        """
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
            except Exception:
                return None

        # Kiểm tra xem đã có node nào làm focused trong domain này chưa
        for n in node_map.values():
            if n.get("domain") == domain and self.is_focused_node(n):
                return str(n["id"])

        pool_domain = [n for n in node_map.values() if n.get("domain") == domain]
        if not pool_domain:
            return None

        chosen_id = self.take(candidates=pool_domain, auto_record=True)
        if chosen_id and chosen_id in node_map:
            chosen_node = node_map[chosen_id]
            chosen_node["role"] = "focused"
            chosen_node["cluster_id"] = chosen_id
            chosen_node["attention_frozen"] = True
            if auto_save and candidate_pool is None:
                try:
                    from MemoryModule.storage import storage
                    storage.update_node(chosen_node)
                except Exception:
                    pass
            return chosen_id
        return chosen_id

    # =========================================================================
    # 8. LINKTAKER.AUTOFORM(): TỰ ĐỘNG TẠO LINK CHO TOÀN BỘ DỮ LIỆU & ĐIỀU CHỈNH
    # =========================================================================
    def autoform(
        self,
        candidate_pool: Optional[List[Dict[str, Any]]] = None,
        domains: Optional[List[str]] = None,
        min_overlap_ratio: float = MIN_OVERLAP_RATIO,
        max_links_per_node: int = MAX_LINKS_PER_NODE,
        steal_margin: float = STEAL_MARGIN,
        shared_margin: float = SHARED_MARGIN,
        max_depth: int = 10,
        auto_save: bool = True,
    ) -> Dict[str, Any]:
        """
        Chế độ AUTOFORM: Tự động tạo link cho toàn bộ dữ liệu, tự thêm focused, tự điều chỉnh cho đúng yêu cầu:
        1. Thu thập toàn bộ nodes từ candidate_pool hoặc physical storage across domains.
        2. Bảo đảm mỗi Domain luôn có ít nhất 1 Focused Node mỏ neo ban đầu.
        3. Chạy autolink quét đồng tâm cho các Focused Node.
        4. Tự động phát hiện các Orphan Nodes (node chưa có link hoặc chưa thuộc cụm nào):
           - findlink để ghép vào cụm phù hợp.
           - Nếu không có cụm nào đạt >= 25% overlap -> tự động THĂNG CẤP thành Focused Node mới.
           - Khi có Focused mới, kích hoạt autolink tiếp để hút các orphan còn lại.
        5. Tự điều chỉnh toàn cục theo đúng định luật kiến trúc:
           - Ràng buộc Cross-Domain: Mọi node xuyên domain bắt buộc chuyển thành is_shared = True.
           - Giới hạn 10 links/node: Đạt 10 links tự động kích hoạt is_block = True.
           - Bảo toàn mỏ neo Focused: role = 'focused', cluster_id = node_id, is_shared = False.
        6. Đồng bộ lưu storage nếu auto_save=True.
        """
        target_domains = domains or ["user", "knowledge", "environment", "self"]
        node_map: Dict[str, Dict[str, Any]] = {}

        if candidate_pool is not None:
            for item in candidate_pool:
                if isinstance(item, dict) and item.get("id"):
                    node_map[str(item["id"])] = item
        else:
            try:
                from MemoryModule.storage import storage
                for d in target_domains:
                    raw_nodes = storage.list_nodes(domain=d)
                    for n in raw_nodes:
                        if n.get("id"):
                            node_map[str(n["id"])] = n
            except Exception as e:
                logger.error("autoform: Không thể đọc storage: %s", e)
                raise StorageLinkingError(f"Storage read error in autoform: {e}")

        if not node_map:
            return {
                "status": "empty",
                "total_nodes": 0,
                "total_clusters": 0,
                "focused_nodes": [],
                "shared_nodes": [],
                "blocked_nodes": [],
                "clusters_detail": {},
            }

        # GIAI ĐOẠN 1: BẢO ĐẢM MỖI DOMAIN CÓ ÍT NHẤT 1 FOCUSED NODE
        domain_groups: Dict[str, List[Dict[str, Any]]] = {}
        for n in node_map.values():
            d = str(n.get("domain", "user"))
            domain_groups.setdefault(d, []).append(n)

        for d, d_nodes in domain_groups.items():
            has_focused = any(self.is_focused_node(n) for n in d_nodes)
            if not has_focused and d_nodes:
                # Chọn node có importance hoặc feature count cao nhất làm Focused mỏ neo ban đầu
                best_node = max(
                    d_nodes,
                    key=lambda x: (
                        float(x.get("importance", 10.0)),
                        len(self._extract_feature_set(x))
                    )
                )
                best_id = str(best_node["id"])
                best_node["role"] = "focused"
                best_node["cluster_id"] = best_id
                best_node["is_shared"] = False
                best_node["shared_clusters"] = [best_id]
                self.record_focused(best_id)
                logger.info("autoform: Khởi tạo mỏ neo Focused [%s] cho domain '%s'", best_id, d)

        # GIAI ĐOẠN 2: CHẠY AUTOLINK CHO TẤT CẢ FOCUSED NODES HIỆN TẠI
        pool_list = list(node_map.values())
        initial_focused = [n["id"] for n in pool_list if self.is_focused_node(n)]
        clusters_detail: Dict[str, Any] = {}

        for fid in initial_focused:
            report = self.autolink(
                focused_id=fid,
                candidate_pool=pool_list,
                min_overlap_ratio=min_overlap_ratio,
                max_links_per_node=max_links_per_node,
                steal_margin=steal_margin,
                shared_margin=shared_margin,
                max_depth=max_depth,
                auto_save=False,
                auto=True,
            )
            clusters_detail[fid] = report

        # GIAI ĐOẠN 3: TỰ ĐỘNG PHÁT HIỆN ORPHANS VÀ TỰ THÊM FOCUSED MỚI
        for _ in range(5):
            orphans = []
            for n in pool_list:
                nid = str(n["id"])
                if self.is_focused_node(n):
                    continue
                n_links = n.get("links", [])
                n_cid = n.get("cluster_id")
                if not n_links or not n_cid or n_cid not in node_map:
                    orphans.append(n)

            if not orphans:
                break

            orphans.sort(
                key=lambda x: (
                    float(x.get("importance", 10.0)),
                    len(self._extract_feature_set(x))
                ),
                reverse=True
            )

            new_focused_added = False
            for orphan in orphans:
                oid = str(orphan["id"])
                if not orphan.get("links") or not orphan.get("cluster_id"):
                    find_res = self.findlink(
                        node_id=oid,
                        candidate_pool=pool_list,
                        min_overlap_ratio=min_overlap_ratio,
                        max_links_per_node=max_links_per_node,
                        auto_save=False,
                    )
                    if find_res.get("action") == "became_focused":
                        new_foc_id = find_res.get("focused_id", oid)
                        self.record_focused(new_foc_id)
                        rep = self.autolink(
                            focused_id=new_foc_id,
                            candidate_pool=pool_list,
                            min_overlap_ratio=min_overlap_ratio,
                            max_links_per_node=max_links_per_node,
                            steal_margin=steal_margin,
                            shared_margin=shared_margin,
                            max_depth=max_depth,
                            auto_save=False,
                            auto=True,
                        )
                        clusters_detail[new_foc_id] = rep
                        new_focused_added = True

            if not new_focused_added:
                break

        # GIAI ĐOẠN 4: TỰ ĐIỀU CHỈNH TOÀN CỤC CHO ĐÚNG RÀNG BUỘC KIẾN TRÚC
        shared_nodes_set: Set[str] = set()
        blocked_nodes_set: Set[str] = set()
        final_focused_set: Set[str] = set()

        for n in pool_list:
            nid = str(n["id"])
            n_domain = str(n.get("domain", "user"))
            n_links = list(dict.fromkeys(n.get("links", [])))
            n["links"] = n_links

            # 1. Ràng buộc Focused Node
            if self.is_focused_node(n):
                n["role"] = "focused"
                n["cluster_id"] = nid
                n["is_shared"] = False
                final_focused_set.add(nid)
                self.record_focused(nid)

            # 2. Ràng buộc Giới hạn 10 slots & is_block
            if len(n_links) >= max_links_per_node:
                n["is_block"] = True
                n["links"] = n_links[:max_links_per_node]
                blocked_nodes_set.add(nid)
            else:
                n["is_block"] = False

            # 3. Ràng buộc Chủ quyền Châu lục & Xuyên Domain
            is_cross_domain = False
            for target_id in n.get("links", []):
                target_node = node_map.get(target_id)
                if target_node:
                    t_domain = str(target_node.get("domain", "user"))
                    if t_domain != n_domain:
                        is_cross_domain = True
                        break

            sc = n.get("shared_clusters", [])
            if len(sc) > 1 or is_cross_domain:
                if not self.is_focused_node(n):
                    n["is_shared"] = True
                    shared_nodes_set.add(nid)

            if n.get("is_shared"):
                shared_nodes_set.add(nid)

        # GIAI ĐOẠN 5: AUTO-SAVE NẾU YÊU CẦU
        if auto_save and candidate_pool is None:
            try:
                from MemoryModule.storage import storage
                for n in pool_list:
                    storage.update_node(n)
                logger.info("autoform: Đã lưu thành công %d nodes vào Physical Storage", len(pool_list))
            except Exception as e:
                logger.error("autoform: Lỗi lưu storage: %s", e)

        return {
            "status": "completed",
            "total_nodes": len(pool_list),
            "total_clusters": len(final_focused_set),
            "focused_nodes": sorted(list(final_focused_set)),
            "shared_nodes": sorted(list(shared_nodes_set)),
            "blocked_nodes": sorted(list(blocked_nodes_set)),
            "clusters_detail": clusters_detail,
        }

    # =========================================================================
    # 9. TRUY HỒI LEO THANG 4 CẤP ĐỘ & ACTIVE CLARIFICATION
    # =========================================================================
    def retrieve_with_escalation(
        self,
        query_text: str,
        extracted_concepts: Optional[List[str]] = None,
        focused_domain: str = "user",
        escalation_level: int = 1,
        candidate_pool: Optional[List[Dict[str, Any]]] = None,
        limit: int = 3,
    ) -> Dict[str, Any]:
        """
        Giao thức truy hồi leo thang 4 cấp độ (Escalation Retrieval Protocol):
        - Cấp độ 1 (Best Match): Tìm 1 node phù hợp nhất trong Focused Domain, TUYỆT ĐỐI KHÔNG MỞ LINK.
        - Cấp độ 2 (Intra-Cluster Rescue): Báo sai -> Mở link nội cụm của Focused hiện tại để giải cứu.
        - Cấp độ 3 (Cross-Cluster Jump): Tiếp tục sai -> Lần theo Shared Nodes (xếp theo Affinity giảm dần)
          để nhảy sang cụm khác (các node từ branch domain được gắn cờ supporting context).
        - Cấp độ 4 (Chained Bridges): Tiếp tục sai -> Duyệt sâu qua các trạm trung chuyển tiếp theo.
        - Cạn kiệt: Kích hoạt cờ Active Clarification ("needs_clarification = True") để bot hỏi lại user.
        """
        if candidate_pool is not None:
            all_nodes = candidate_pool
        else:
            try:
                from MemoryModule.storage import storage
                all_nodes = storage.list_nodes()
            except Exception:
                all_nodes = []

        q_clean = set(re.findall(r"\w+", query_text.lower()))
        c_set = set(str(c).lower() for c in (extracted_concepts or []))

        def score_node(n: Dict[str, Any]) -> float:
            n_feats = set(str(f).lower() for f in n.get("feature_indices", []))
            n_raw = set(str(f).lower() for f in n.get("metadata", {}).get("features_raw", []))
            all_feats = n_feats | n_raw
            n_words = set(re.findall(r"\w+", (str(n.get("content", "")) + " " + str(n.get("metadata", {}))).lower()))

            f_score = len(all_feats & c_set) * 3.0
            t_score = len(n_words & q_clean) * 1.5
            return f_score + t_score

        # ---------------------------------------------------------------------
        # CẤP ĐỘ 1: BEST MATCH ĐƠN ĐIỂM (TUYỆT ĐỐI KHÔNG MỞ LINK)
        # ---------------------------------------------------------------------
        if escalation_level == 1:
            focus_cands = [n for n in all_nodes if n.get("domain", "user") == focused_domain]
            if focus_cands:
                scored = sorted([(score_node(n), n) for n in focus_cands], key=lambda x: x[0], reverse=True)
                if scored and scored[0][0] > 0:
                    return {
                        "level": 1,
                        "primary_nodes": [scored[0][1]],
                        "supporting_nodes": [],
                        "needs_clarification": False,
                        "message": "Level 1: Best match retrieved without opening links.",
                    }

            return {
                "level": 1,
                "primary_nodes": [],
                "supporting_nodes": [],
                "needs_clarification": True,
                "message": "Level 1: No matching memory found in focused domain.",
            }

        # ---------------------------------------------------------------------
        # CẤP ĐỘ 2: INTRA-CLUSTER LINK RESCUE (LAN TRUYỀN NỘI CỤM)
        # ---------------------------------------------------------------------
        if escalation_level == 2:
            focus_cands = [n for n in all_nodes if n.get("domain", "user") == focused_domain]
            scored = sorted([(score_node(n), n) for n in focus_cands], key=lambda x: x[0], reverse=True)
            root_node = scored[0][1] if scored else None

            if not root_node:
                return {
                    "level": 2,
                    "primary_nodes": [],
                    "supporting_nodes": [],
                    "needs_clarification": True,
                    "message": "Level 2: No anchor node found to start cluster rescue.",
                }

            foc_id = root_node.get("cluster_id") or root_node["id"]
            cluster_members = [
                n for n in all_nodes
                if n["id"] != root_node["id"] and (n.get("cluster_id") == foc_id or foc_id in n.get("cluster_links", {}))
            ]
            scored_cluster = sorted([(score_node(n), n) for n in cluster_members], key=lambda x: x[0], reverse=True)
            rescue_nodes = [item[1] for item in scored_cluster if item[0] > 0][:limit]

            return {
                "level": 2,
                "primary_nodes": [root_node] + rescue_nodes,
                "supporting_nodes": [],
                "needs_clarification": len(rescue_nodes) == 0 and score_node(root_node) == 0,
                "message": "Level 2: Intra-cluster link rescue completed.",
            }

        # ---------------------------------------------------------------------
        # CẤP ĐỘ 3: CROSS-CLUSTER JUMP VIA SHARED NODES (NHẢY QUA SHARED LINK)
        # ---------------------------------------------------------------------
        if escalation_level == 3:
            shared_nodes = [
                n for n in all_nodes
                if n.get("is_shared") or len(n.get("shared_clusters", [])) > 1
            ]
            primary_nodes = []
            supporting_nodes = []
            visited_clusters: Set[str] = set()

            for sn in shared_nodes:
                for sc_id in sn.get("shared_clusters", []):
                    if sc_id not in visited_clusters:
                        visited_clusters.add(sc_id)
                        c_nodes = [n for n in all_nodes if n.get("cluster_id") == sc_id]
                        for cn in c_nodes:
                            if score_node(cn) > 0:
                                if cn.get("domain", "user") == focused_domain:
                                    primary_nodes.append(cn)
                                else:
                                    supporting_nodes.append(cn)

            primary_nodes.sort(key=score_node, reverse=True)
            supporting_nodes.sort(key=score_node, reverse=True)

            has_hits = bool(primary_nodes or supporting_nodes)
            return {
                "level": 3,
                "primary_nodes": primary_nodes[:limit],
                "supporting_nodes": supporting_nodes[:limit],
                "needs_clarification": not has_hits,
                "message": "Level 3: Cross-cluster jump via Shared Links completed.",
            }

        # ---------------------------------------------------------------------
        # CẤP ĐỘ 4 & FALLBACK: CHAINED BRIDGES TRAVERSAL & ACTIVE CLARIFICATION
        # ---------------------------------------------------------------------
        primary_hits = [n for n in all_nodes if n.get("domain", "user") == focused_domain and score_node(n) > 0]
        supp_hits = [n for n in all_nodes if n.get("domain", "user") != focused_domain and score_node(n) > 0]

        primary_hits.sort(key=score_node, reverse=True)
        supp_hits.sort(key=score_node, reverse=True)

        needs_clarification = not (primary_hits or supp_hits)
        return {
            "level": 4,
            "primary_nodes": primary_hits[:limit],
            "supporting_nodes": supp_hits[:limit],
            "needs_clarification": needs_clarification,
            "message": "Level 4: Exhaustive search completed.",
        }

    @staticmethod
    def format_prompt_block(
        primary_nodes: List[Dict[str, Any]],
        supporting_nodes: Optional[List[Dict[str, Any]]] = None,
        needs_clarification: bool = False,
    ) -> List[str]:
        """
        Định dạng context chuẩn cho Prompt của LLM:
        - Phân định rõ [PRIMARY MEMORY - <DOMAIN>] và [SUPPORTING CONTEXT - <DOMAIN>].
        - Nếu needs_clarification=True: nhét thêm chỉ dẫn Active Clarification để LLM
          chủ động hỏi lại người dùng thay vì đoán mò.
        """
        lines = []
        if needs_clarification and not primary_nodes and not supporting_nodes:
            lines.append(
                "[MEMORY STATUS] No matching memory found in storage. "
                "Politely inform the user that you don't recall this yet, and ask them for details to remember."
            )
            return lines

        for n in (primary_nodes or []):
            dom = n.get("domain", "user").upper()
            content = " ".join(str(n.get("content", "")).split())
            if content:
                lines.append(f"[PRIMARY MEMORY - {dom}] {content}")

        for n in (supporting_nodes or []):
            dom = n.get("domain", "env").upper()
            content = " ".join(str(n.get("content", "")).split())
            if content:
                lines.append(f"[SUPPORTING CONTEXT - {dom}] {content}")

        return lines


# Khởi tạo singleton mặc định để import và gọi trực tiếp
linktaker = LinkTaker()
