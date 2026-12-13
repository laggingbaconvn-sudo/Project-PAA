# -*- coding: utf-8 -*-
"""
LinkingEngine / link_taker.py — System-Level Focused Node Selector & Linker

ĐẶC TẢ VÀ NGUYÊN TẮC KIẾN TRÚC TOÀN DIỆN:
1. "links" và "focused" không thuộc quyền của bất kỳ AI/LLM nào mà hoàn toàn
   thuộc quyền điều phối của System (Deterministic Rule-Based / System Engine).
2. Thống nhất thuật ngữ:
   - "Focused Node" = Node trung tâm: Giữ mỏ neo trọng trường của cụm, bất tử khi làm Focused.
   - "Locked Node" = Focused Node khóa định dạng (đặc biệt ở Knowledge): Không bao giờ bị đảo chính,
     không bị reset link khi chạy autolink, cố định theo chủ đề.
   - "Focused Link" = Link xung quanh node trung tâm (kết nối trực tiếp hoặc xoay quanh).
   - "Branch Node" = Node vệ tinh/nhánh.
   - "Shared Node" = Một node được share với nhiều Focused Link / nhiều Focused khác nhau.
   - "Block Node" = Một node vì bị link với tất cả các node cấp cao ở trên mà không thể tạo ra nhánh nữa.
3. Phân tầng Domain & Tách biệt Knowledge:
   - "Focused Domain": Domain làm tâm điểm của truy vấn (cung cấp nội dung chính).
   - "Branch Domain": Các domain còn lại (chỉ làm nền/ngữ cảnh phụ trợ kèm theo).
   - "Chủ quyền Châu lục": Mỗi Domain có ít nhất 1 Focused Node riêng. Đảo chính CHỈ diễn ra nội bộ,
     nghiêm cấm Branch khác Domain đảo chính lật đổ Focused Node của Domain khác.
   - "Độc lập & Khóa Knowledge": Riêng Knowledge chạy Link trước, nội bộ khép kín (không lan ra ngoài),
     Focused Node ở Knowledge là Locked Node (không reset link, không đảo chính, chỉ thêm mới).
     Các domain động (user, environment, self) chạy sau và mượn thông tin từ Knowledge dưới dạng Shared Node.
4. Động lực học Sinh học (Attention, Mitosis):
   - Attention Decay: Trừ phi là Focused/Locked Node, điểm Attention luôn bị trừ theo thời gian,
     càng thấp càng bị trừ mạnh tay; khi Attention <= 0, Node tự biến mất.
   - Cluster Mitosis (Phân bào cụm): Chỉ áp dụng cho Domain động (không áp dụng cho Knowledge).
     Khi cụm vượt ngưỡng (MITOSIS_THRESHOLD = 30), Branch mạnh nhất tự tách ra làm Focused mới.
"""

import json
import logging
import math
import os
import random
import re
import threading
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from .exceptions import (
    LinkingError,
    RequiredFocusedNodeError,
    CrossDomainUsurpationError,
    LockedNodeError,
    LockedNodeUsurpationError,
    NodeNotFoundError,
    StorageLinkingError,
)

from tier3_libraries.io_utils import atomic_write_json, safe_read_json, ensure_dir
from tier3_libraries.math_utils import compute_affinity, compute_overlap_ratio, compute_jaccard_overlap

logger = logging.getLogger("LinkingEngine.LinkTaker")

# Cấu hình hằng số mặc định — Root is 3 levels up from tier2_domain_logic/linking
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DATA_DIR = (
    os.path.join(ROOT_DIR, "tier4_storage", "data")
    if os.path.exists(os.path.join(ROOT_DIR, "tier4_storage", "data"))
    else os.path.join(ROOT_DIR, "data")
)
DEFAULT_HISTORY_FILE = os.path.join(DEFAULT_DATA_DIR, "recent_focused.json")
MAX_FOCUSED_HISTORY = 20
MAX_LINKS_PER_NODE = 10
MIN_OVERLAP_RATIO = 0.25
STEAL_MARGIN = 0.15
SHARED_MARGIN = 0.15
RECLUSTER_THRESHOLD = 25   # Ngưỡng 25 node để kích hoạt autolink lại khi bị sụt giảm
MITOSIS_THRESHOLD = 30     # Ngưỡng 30 node để kích hoạt phân bào cụm (Cluster Mitosis) cho domain động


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
        """Ghi file an toàn qua Tier 3 io_utils atomic_write_json."""
        atomic_write_json(filepath, data, indent=2, ensure_ascii=False)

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

    @staticmethod
    def _resolve_domain(
        node: Optional[Dict[str, Any]] = None,
        node_id: Optional[str] = None,
        default: Optional[str] = None,
    ) -> Optional[str]:
        """
        Xác định domain chuẩn của một node:
        1. Lấy trực tiếp từ trường `node["domain"]` nếu có.
        2. Suy luận từ tiền tố ID chuẩn của Storage (`usr_`, `env_`, `knw_`, `slf_`, `kn_`).
        3. Trả về `default` nếu không xác định được.
        """
        if isinstance(node, dict):
            dom = node.get("domain")
            if isinstance(dom, str) and dom.strip():
                return dom.strip().lower()
            if not node_id:
                node_id = str(node.get("id", ""))

        nid = str(node_id or "").strip().lower()
        if nid.startswith("usr_") or nid.startswith("user_"):
            return "user"
        if nid.startswith("env_") or nid.startswith("environment_"):
            return "environment"
        if nid.startswith("knw_") or nid.startswith("kn_") or nid.startswith("knowledge_"):
            return "knowledge"
        if nid.startswith("slf_") or nid.startswith("self_"):
            return "self"
        return default

    @staticmethod
    def _sync_flat_links(node: Dict[str, Any]) -> List[str]:
        """
        Đồng bộ hóa danh sách `node["links"]` phẳng từ toàn bộ các khoang `cluster_links`
        (giữ lại các link hợp lệ và loại bỏ tự liên kết / trùng lặp).
        """
        if not isinstance(node, dict):
            return []
        nid = str(node.get("id", ""))
        cl = node.get("cluster_links", {})
        targets: Set[str] = set()
        if isinstance(cl, dict):
            for links_list in cl.values():
                if isinstance(links_list, list):
                    for l in links_list:
                        tid = str(l.get("target_id") if isinstance(l, dict) else l)
                        if tid and tid != nid:
                            targets.add(tid)
        synced = sorted(targets)
        node["links"] = synced
        return synced

    def is_focused_node(self, node: Optional[Dict[str, Any]]) -> bool:
        """Kiểm tra xem một node có phải là Node trung tâm (Focused Node) hay không."""
        if not node or not isinstance(node, dict):
            return False
        nid = str(node.get("id", ""))
        role = str(node.get("role", "")).lower()
        cluster_id = str(node.get("cluster_id") or "")

        if role in ("focused", "locked") or (cluster_id and cluster_id == nid):
            return True

        # Nếu node đã được gắn rõ ràng là branch thuộc về một cluster khác thì không phải Focused Node
        if role == "branch" and cluster_id and cluster_id != nid:
            return False

        if node.get("is_locked") is True and role != "branch":
            return True

        if nid in self.recent_focused and (not cluster_id or cluster_id == nid) and role != "branch":
            return True

        return False

    def is_locked_node(self, node: Optional[Dict[str, Any]]) -> bool:
        """
        Kiểm tra xem một node có ở tình trạng Locked Node (Khóa định dạng) hay không.
        - Mọi Focused Node trong domain 'knowledge' mặc định là Locked Node.
        - Hoặc bất kỳ node nào được đánh dấu is_locked = True / role = 'locked'.
        """
        if not node or not isinstance(node, dict):
            return False
        if node.get("is_locked") is True or str(node.get("role", "")).lower() == "locked":
            return True
        if self._resolve_domain(node) == "knowledge" and self.is_focused_node(node):
            return True
        return False

    def lock_node(
        self,
        node_id: str,
        candidate_pool: Optional[List[Dict[str, Any]]] = None,
        auto_save: bool = True,
    ) -> Dict[str, Any]:
        """
        Chủ động khóa định dạng một Node thành Locked Focused Node (đặc biệt cho chủ đề chính của Knowledge):
        - Không bao giờ bị đảo chính (usurp).
        - Không bị reset link khi chạy autolink.
        - Đóng băng suy giảm Attention (attention_frozen = True).
        """
        node_id = str(node_id)
        node_map: Dict[str, Dict[str, Any]] = {}
        if candidate_pool is not None:
            for item in candidate_pool:
                if isinstance(item, dict) and item.get("id"):
                    node_map[str(item["id"])] = item

        target = node_map.get(node_id)
        if not target and candidate_pool is None:
            try:
                from MemoryModule.storage import storage
                target = storage.read_node(node_id)
            except Exception:
                target = None

        if not target:
            raise NodeNotFoundError(f"Node {node_id} không tồn tại để lock_node.")

        target["role"] = "focused"
        target["is_locked"] = True
        target["cluster_id"] = node_id
        target["attention_frozen"] = True
        if "shared_clusters" not in target or not target["shared_clusters"]:
            target["shared_clusters"] = [node_id]
        elif node_id not in target["shared_clusters"]:
            target["shared_clusters"].insert(0, node_id)

        self.record_focused(node_id)

        if auto_save and candidate_pool is None:
            try:
                from MemoryModule.storage import storage
                storage.update_node(target)
            except Exception as e:
                logger.warning("Không thể lưu locked node %s: %s", node_id, e)

        return target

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
        # RÀNG BUỘC DOMAIN ISOLATION (R3):
        # Khi chọn Focused Node cho domain ngoài, tuyệt đối cấm chọn node 'self'.
        # Khi chọn Focused Node cho domain 'self', ưu tiên/chỉ chọn node 'self'.
        if domain and str(domain).strip().lower() != "self":
            pool = [
                cid for cid in pool
                if self._resolve_domain(node_dict_map.get(cid), cid) != "self"
            ]
        elif domain and str(domain).strip().lower() == "self":
            self_cands = [
                cid for cid in pool
                if self._resolve_domain(node_dict_map.get(cid), cid) == "self"
            ]
            if self_cands:
                pool = self_cands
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
    # CÁC HÀM BỔ TRỢ TÍNH TOÁN ĐẶC TRƯNG, CẢM XÚC & TƯƠNG ĐỒNG
    # =========================================================================
    @classmethod
    def _is_self_feature(
        cls, feat: Any, node: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Kiểm tra xem một feature (int index hoặc string concept) có phải là đặc trưng 'self.' hay không.
        Đặc trưng 'self.' luôn bắt đầu bằng đúng 5 ký tự 'self.' (hoặc mapping tương ứng sang concept 'self.*').
        """
        if isinstance(feat, str):
            return feat.strip().lower().startswith("self.")

        if isinstance(feat, int):
            if isinstance(node, dict):
                # 1. Kiểm tra feature_vector: {"indices": [...], "concepts": [...]}
                fv = node.get("feature_vector")
                if isinstance(fv, dict):
                    indices = fv.get("indices")
                    concepts = fv.get("concepts")
                    if isinstance(indices, list) and isinstance(concepts, list):
                        try:
                            if feat in indices:
                                pos = indices.index(feat)
                                if pos < len(concepts) and str(concepts[pos]).strip().lower().startswith("self."):
                                    return True
                        except Exception:
                            pass

                # 2. Kiểm tra self_feature_indices được gán trực tiếp (nếu có)
                self_indices = node.get("self_feature_indices")
                if isinstance(self_indices, (list, set, tuple)) and feat in self_indices:
                    return True

                # 3. Kiểm tra metadata.features_raw nếu trùng độ dài
                raw_feats = node.get("metadata", {}).get("features_raw")
                f_indices = node.get("feature_indices")
                if (
                    isinstance(raw_feats, list)
                    and isinstance(f_indices, list)
                    and len(raw_feats) == len(f_indices)
                ):
                    try:
                        if feat in f_indices:
                            pos = f_indices.index(feat)
                            if pos < len(raw_feats) and str(raw_feats[pos]).strip().lower().startswith("self."):
                                return True
                    except Exception:
                        pass

            # 4. Tra cứu từ điển qua FeatureIndexRegistry
            try:
                from MemoryModule.indexer import get_indexer, external_indexer, self_indexer
                for reg in (get_indexer("self"), get_indexer("user"), external_indexer, self_indexer):
                    if reg and hasattr(reg, "get_concept_name"):
                        c_name = reg.get_concept_name(feat)
                        if c_name and str(c_name).strip().lower().startswith("self."):
                            return True
            except Exception:
                pass

        return False

    @classmethod
    def _extract_feature_set(
        cls, node: Dict[str, Any], mask_self_features: bool = False
    ) -> Set[Any]:
        """
        Trích xuất tập đặc trưng từ node_data (indices, raw concepts, hoặc từ ngữ).
        ĐẶC TẢ DUAL-SPACE (R2):
        Nếu mask_self_features=True:
        Tự động lọc bỏ toàn bộ đặc trưng có tiền tố 'self.' (hoặc index tương ứng với concept 'self.*').
        """
        if not isinstance(node, dict):
            return set()

        raw_indices = node.get("feature_indices")
        if raw_indices is not None and isinstance(raw_indices, (list, set, tuple)):
            feats = set(raw_indices)
            if feats:
                if mask_self_features:
                    return {f for f in feats if not cls._is_self_feature(f, node=node)}
                return feats

        raw = node.get("metadata", {}).get("features_raw")
        if raw is not None and isinstance(raw, (list, set, tuple)):
            raw_set = set(str(r).lower() for r in raw)
            if raw_set:
                if mask_self_features:
                    return {r for r in raw_set if not r.startswith("self.")}
                return raw_set

        content = str(node.get("content", "")).lower()
        words = set(re.findall(r"\w+", content))
        if mask_self_features:
            return {w for w in words if not w.startswith("self_") and w != "self"}
        return words

    def _compute_overlap_ratio(
        self, candidate_node: Dict[str, Any], focused_node: Dict[str, Any]
    ) -> float:
        """
        Tính tỷ lệ bao phủ đặc trưng của candidate so với focused:
        Overlap = |Features(Cand) ∩ Features(Foc)| / |Features(Cand)|
        Nếu candidate dưới 25% (0.25) thì không đủ khả năng vào focused.

        ĐẶC TẢ DUAL-SPACE (R2):
        - Nội bộ self (cả candidate và focused đều thuộc 'self'):
          Sử dụng toàn bộ feature của node self (cả self.* và feature bên ngoài).
        - Cross-Domain liên quan tới self:
          + Nếu candidate thuộc 'self' và focused thuộc domain ngoài:
            mask out toàn bộ feature 'self.*' trên candidate_node!
          + Nếu candidate thuộc domain ngoài và focused thuộc 'self':
            mask out toàn bộ feature 'self.*' trên focused_node!
          + Nếu một node self chỉ có đặc trưng 'self.*', tập feature đối ngoại rỗng -> overlap = 0.0.
        """
        c_dom = self._resolve_domain(candidate_node)
        f_dom = self._resolve_domain(focused_node)

        mask_c = (c_dom == "self" and f_dom != "self")
        mask_f = (f_dom == "self" and c_dom != "self")

        c_feats = self._extract_feature_set(candidate_node, mask_self_features=mask_c)
        f_feats = self._extract_feature_set(focused_node, mask_self_features=mask_f)
        if not c_feats or not f_feats:
            return 0.0
        return len(c_feats & f_feats) / len(c_feats)

    def _compute_affinity(
        self, node_a: Dict[str, Any], node_b: Dict[str, Any]
    ) -> float:
        """
        Tính độ tương đồng tổng hợp giữa 2 node trên thang [0.0, 1.0].
        Kết hợp Overlap ratio (60%) và Jaccard similarity (40%).

        ĐẶC TẢ DUAL-SPACE (R2):
        - Nếu cả 2 đều là 'self': sử dụng toàn bộ feature.
        - Nếu 1 node là 'self' và 1 node là domain ngoài:
          Mask out toàn bộ feature 'self.*' trên node 'self'!
          Nếu node 'self' chỉ có đặc trưng 'self.*', affinity = 0.0.
        """
        dom_a = self._resolve_domain(node_a)
        dom_b = self._resolve_domain(node_b)

        mask_a = (dom_a == "self" and dom_b != "self")
        mask_b = (dom_b == "self" and dom_a != "self")

        a_feats = self._extract_feature_set(node_a, mask_self_features=mask_a)
        b_feats = self._extract_feature_set(node_b, mask_self_features=mask_b)
        if not a_feats or not b_feats:
            base_aff = 0.0
        else:
            base_aff = compute_affinity(a_feats, b_feats, overlap_weight=0.6, jaccard_weight=0.4)

        return round(base_aff, 4)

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
        - ĐẶC TẢ KNOWLEDGE: Nếu Focused thuộc domain 'knowledge', chỉ liên kết nội bộ 'knowledge'
          (TUYỆT ĐỐI không lan ra ngoài sang user/environment/self) và không chôm chỉa của Locked Node khác.
        - XUYÊN DOMAIN: Khi các domain ngoài (user, environment, self) lấy node từ domain khác
          (bao gồm mượn từ Knowledge), KHÔNG cắt link Domain mẹ mà MẶC ĐỊNH trở thành Shared Node.
        - NỘI DOMAIN: Nếu ở Focused khác cùng domain:
            + 'Chôm chỉa' nếu bên mình phù hợp hơn (> steal_margin) và Focused kia không bị khóa (is_locked).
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

        # Nếu Focused thuộc domain 'knowledge', tự động đảm bảo trạng thái Locked Node
        foc_domain = self._resolve_domain(focused_node, focused_id)
        if foc_domain and not focused_node.get("domain"):
            focused_node["domain"] = foc_domain
        if foc_domain == "knowledge" and self.is_focused_node(focused_node):
            focused_node["is_locked"] = True
            focused_node["attention_frozen"] = True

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

        for c_id, cand in node_map.items():
            if c_id in already_linked:
                continue

            cand_domain = self._resolve_domain(cand, c_id)
            if cand_domain and not cand.get("domain"):
                cand["domain"] = cand_domain

            # ĐẶC TẢ KNOWLEDGE & SELF (R3): Knowledge & Self chạy Link nội bộ khép kín, KHÔNG ĐƯỢC LAN RA NGOÀI
            if foc_domain == "knowledge" and cand_domain and cand_domain != "knowledge":
                continue
            if foc_domain == "self" and cand_domain and cand_domain != "self":
                continue

            # Không biến một Focused Node khác cùng domain thành cấp dưới trực tiếp
            if cand_domain == foc_domain and self.is_focused_node(cand) and c_id != focused_id:
                continue

            # Ràng buộc 0: Kiểm tra slot khả dụng của ứng viên trong khoang focused_id
            c_foc_links = cand.get("cluster_links", {}).get(focused_id, [])
            if len(c_foc_links) >= max_links_per_node:
                continue
            is_other_cluster_or_shared = bool(
                cand.get("is_shared")
                or (cand_domain and foc_domain and cand_domain != foc_domain)
                or (cand.get("cluster_id") and cand.get("cluster_id") != focused_id)
            )
            if cand.get("is_block") and not is_other_cluster_or_shared:
                continue

            # RÀNG BUỘC CHỐNG CLIQUE/ANH EM CÙNG TẦNG TỰ LINK NHAU:
            cand_depth = get_node_depth(c_id)
            if cand_depth <= current_depth:
                continue

            # Ràng buộc 1: Overlap tối thiểu >= 25% với focused (siết dần theo độ sâu để chống loãng cụm)
            eff_min_overlap = min_overlap_ratio
            if current_depth < float("inf") and current_depth >= 2.0:
                eff_min_overlap = min(0.85, min_overlap_ratio + (current_depth - 1.0) * 0.05)

            overlap = self._compute_overlap_ratio(cand, focused_node)
            if overlap < eff_min_overlap:
                continue

            # Chống loãng nhánh: Nếu current_node là một Branch (tầng >= 1), ứng viên cũng phải khớp với chính Branch đó
            if node_id != focused_id:
                curr_overlap = self._compute_overlap_ratio(cand, current_node)
                if curr_overlap < min_overlap_ratio:
                    continue

            # Ràng buộc 2: Cấp dưới phải có affinity <= current_node (ngang hoặc thấp hơn)
            cand_foc_aff = self._compute_affinity(cand, focused_node)
            if cand_foc_aff > current_aff + 0.0001:
                continue

            # Ràng buộc 3: Kiểm tra trạng thái Domain & Cluster
            action = "link"

            # ĐỊNH LUẬT BẮT BUỘC (R3): Khác Domain (bao gồm mượn từ Knowledge và Self) MẶC ĐỊNH thành Shared Node
            # Tuyệt đối cấm steal đối với node thuộc domain 'self'!
            if (cand_domain and foc_domain and cand_domain != foc_domain) or (cand_domain == "self" and foc_domain != "self"):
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
                        # Nếu cand đang là Shared Node ở nhiều cụm cùng domain, lấy độ gắn kết mạnh nhất trong các cụm cũ
                        for sc_id in cand.get("shared_clusters", []):
                            if sc_id and sc_id != focused_id and sc_id != other_foc:
                                sc_node = node_map.get(sc_id)
                                if sc_node and self._resolve_domain(sc_node, sc_id) == foc_domain:
                                    aff_other = max(aff_other, self._compute_affinity(cand, sc_node))

                        diff = cand_foc_aff - aff_other
                        other_is_locked = self.is_locked_node(other_foc_node) or foc_domain == "knowledge"

                        # Trong Knowledge (Locked Nodes), không chôm chỉa làm mất link gốc mà chia sẻ dạng Shared
                        if diff > steal_margin and not other_is_locked:
                            action = "steal"
                        elif (
                            (abs(diff) <= shared_margin or (diff > steal_margin and other_is_locked))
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
        dirty_other_nodes: Dict[str, Dict[str, Any]] = {}

        for item in chosen_candidates:
            cand = item["node"]
            c_id = item["id"]
            action = item["action"]
            score = item["score"]

            if action == "steal" and self._resolve_domain(cand, c_id) == "self" and foc_domain != "self":
                action = "shared"

            if action == "steal":
                old_foc = cand.get("cluster_id")
                cand_cl_dict = cand.setdefault("cluster_links", {})
                all_old_clusters = list(
                    dict.fromkeys(
                        ([old_foc] if old_foc else [])
                        + list(cand.get("shared_clusters", []))
                        + list(cand_cl_dict.keys())
                    )
                )
                preserved_cross_clusters: List[str] = []

                for oc_id in all_old_clusters:
                    if not oc_id or oc_id == focused_id:
                        continue
                    oc_node = node_map.get(oc_id)
                    oc_dom = self._resolve_domain(oc_node, oc_id)
                    # Bảo toàn liên kết Shared xuyên Domain, chỉ cắt bỏ các cụm cùng Domain bị chôm
                    if oc_dom and foc_domain and oc_dom != foc_domain:
                        if oc_id not in preserved_cross_clusters:
                            preserved_cross_clusters.append(oc_id)
                        continue

                    old_links_list = cand_cl_dict.pop(oc_id, [])
                    old_targets = {
                        l["target_id"] if isinstance(l, dict) else str(l)
                        for l in old_links_list
                    }
                    old_targets.add(oc_id)
                    for ot_id in old_targets:
                        ot_node = node_map.get(ot_id)
                        if ot_node:
                            ot_cl = ot_node.get("cluster_links", {})
                            if oc_id in ot_cl:
                                ot_cl[oc_id] = [
                                    l for l in ot_cl[oc_id]
                                    if (l["target_id"] if isinstance(l, dict) else str(l)) != c_id
                                ]
                                if len(ot_cl[oc_id]) < max_links_per_node and not ot_node.get("is_shared"):
                                    ot_node["is_block"] = False
                            self._sync_flat_links(ot_node)
                            dirty_other_nodes[ot_id] = ot_node

                cand["cluster_id"] = focused_id
                cand["stolen_from"] = old_foc
                cand["shared_clusters"] = [focused_id] + preserved_cross_clusters
                cand["is_shared"] = len(cand["shared_clusters"]) > 1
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
                elif focused_id not in cand.setdefault("shared_clusters", []):
                    cand["shared_clusters"].append(focused_id)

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
            if not any((l.get("target_id") if isinstance(l, dict) else str(l)) == node_id for l in c_foc_links):
                c_foc_links.append({
                    "target_id": node_id,
                    "weight": score,
                    "rel": "focused",
                    "direction": "inward_to_focus",
                })

            # Đồng bộ danh sách links phẳng từ cluster_links
            self._sync_flat_links(current_node)
            self._sync_flat_links(cand)

            if not cand.get("is_shared"):
                cand["is_block"] = len(c_foc_links) >= max_links_per_node
            else:
                cand["is_block"] = all(
                    len(v) >= max_links_per_node for v in c_cluster_links.values()
                ) if c_cluster_links else False

            linked_ids.append(c_id)
            dirty_other_nodes[c_id] = cand

        if not current_node.get("is_shared"):
            current_node["is_block"] = len(foc_links) >= max_links_per_node
        else:
            current_node["is_block"] = all(
                len(v) >= max_links_per_node for v in cluster_links.values()
            ) if cluster_links else False

        if auto_save and candidate_pool is None:
            try:
                from MemoryModule.storage import storage
                for d_node in dirty_other_nodes.values():
                    storage.update_node(d_node)
                storage.update_node(current_node)
            except Exception as e:
                logger.warning("Không thể lưu nodes trong link(%s): %s", node_id, e)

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
        force_reset: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Tự động link toàn bộ các node chưa được link cho một Node trung tâm (Focused Node):
        - BẮT BUỘC tham số đầu vào phải là một Focused Node. Nếu là node thường/branch thuộc
          Focused khác và auto=False (mặc định), chặn đứng và báo lỗi:
          RequiredFocusedNodeError("Linking Error: Required Focused Node") để tránh bug.
        - Nếu auto=True: đi thẳng vào Hướng A (Auto-Promotion), tự động thăng cấp node này
          thành Focused Node chính thống với đầy đủ thẩm quyền mỏ neo.
        - ĐẶC TẢ LOCKED NODE / KNOWLEDGE:
          + Nếu Focused Node là Locked Node (is_locked=True hoặc thuộc domain 'knowledge') và
            force_reset không bị ép True: KHÔNG RESET các link cũ đã định hình, chỉ quét mở rộng
            thêm các node mới vào mạng lưới.
          + Nếu là Focused Node ở các domain động (user, environment, self): Reset link cũ trong
            cluster trước khi quét lại từ đầu.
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
                old_foc_node = node_map.get(str(old_cluster_id))
                if old_foc_node and not self.is_locked_node(old_foc_node):
                    old_foc_node["role"] = "branch"
                    old_foc_node["cluster_id"] = None
                    old_foc_node["attention_frozen"] = False
                for other_n in node_map.values():
                    if other_n["id"] == focused_id:
                        continue
                    other_cl = other_n.get("cluster_links", {}).get(old_cluster_id, [])
                    if other_cl:
                        other_n["cluster_links"][old_cluster_id] = [
                            l for l in other_cl
                            if (l.get("target_id") if isinstance(l, dict) else str(l)) != focused_id
                        ]
                    if focused_id in other_n.get("links", []):
                        other_n["links"] = [l for l in other_n["links"] if l != focused_id]
                focused_node.get("cluster_links", {}).pop(old_cluster_id, None)
                focused_node["links"] = []

            focused_node["role"] = "focused"
            focused_node["cluster_id"] = focused_id
            focused_node["is_shared"] = False
            focused_node["shared_clusters"] = [focused_id]
            focused_node["attention_frozen"] = True
            self.record_focused(focused_id)

        # Đảm bảo vai trò Focused & trạng thái Locked cho Knowledge
        foc_domain = self._resolve_domain(focused_node, focused_id)
        if foc_domain and not focused_node.get("domain"):
            focused_node["domain"] = foc_domain
        focused_node["role"] = "focused"
        focused_node["cluster_id"] = focused_id
        focused_node["attention_frozen"] = True
        if foc_domain == "knowledge":
            focused_node["is_locked"] = True
        if "shared_clusters" not in focused_node or not focused_node["shared_clusters"]:
            focused_node["shared_clusters"] = [focused_id]
        elif focused_id not in focused_node["shared_clusters"]:
            focused_node["shared_clusters"].insert(0, focused_id)

        is_locked = bool(focused_node.get("is_locked"))
        should_reset = force_reset if force_reset is not None else (not is_locked)
        dirty_nodes: Dict[str, Dict[str, Any]] = {focused_id: focused_node}

        # ---------------------------------------------------------------------
        # RESET TOÀN BỘ LINK CŨ TRONG CLUSTER NÀY (TRỪ KHI LÀ LOCKED NODE)
        # ---------------------------------------------------------------------
        foc_cl = focused_node.get("cluster_links", {})
        if should_reset and focused_id in foc_cl and foc_cl[focused_id]:
            for nid, n in list(node_map.items()):
                if nid == focused_id:
                    continue
                cl = n.get("cluster_links", {})
                if focused_id in cl:
                    del cl[focused_id]
                    self._sync_flat_links(n)

                    sc = n.get("shared_clusters", [])
                    if focused_id in sc:
                        sc.remove(focused_id)

                    if n.get("cluster_id") == focused_id:
                        n["cluster_id"] = sc[0] if sc else None
                    elif n.get("cluster_id") and n["cluster_id"] not in sc:
                        sc.insert(0, str(n["cluster_id"]))

                    n["is_shared"] = len(sc) > 1

                    if not self.is_focused_node(n):
                        n["role"] = "branch"
                    if not n.get("is_shared"):
                        n["is_block"] = False
                    else:
                        n["is_block"] = all(
                            len(v) >= max_links_per_node for v in cl.values()
                        ) if cl else False

                    dirty_nodes[nid] = n

            focused_node["cluster_links"][focused_id] = []
            self._sync_flat_links(focused_node)
            focused_node["is_block"] = False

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
        pool_ref = candidate_pool if candidate_pool is not None else list(node_map.values())

        while queue and depth < max_depth:
            next_queue: List[str] = []

            for curr_id in queue:
                # Nếu là Locked Node giữ lại các nhánh con đã có sẵn để tiếp tục mở rộng xuống tầng sâu hơn
                curr_node = node_map.get(curr_id)
                existing_children: List[str] = []
                if not should_reset and curr_node:
                    for l in curr_node.get("cluster_links", {}).get(focused_id, []):
                        if isinstance(l, dict) and l.get("direction") == "outward":
                            existing_children.append(str(l["target_id"]))

                newly_linked = self.link(
                    node_id=curr_id,
                    focused_id=focused_id,
                    candidate_pool=pool_ref,
                    domain=domain,
                    max_links_per_node=max_links_per_node,
                    steal_margin=steal_margin,
                    shared_margin=shared_margin,
                    min_overlap_ratio=min_overlap_ratio,
                    auto_save=False,
                )
                total_links_created += len(newly_linked)
                if curr_node:
                    dirty_nodes[curr_id] = curr_node

                for child_id in existing_children + newly_linked:
                    child_node = node_map.get(child_id)
                    if not child_node and candidate_pool is None:
                        try:
                            from MemoryModule.storage import storage
                            child_node = storage.read_node(child_id)
                        except Exception:
                            child_node = None

                    if child_node:
                        dirty_nodes[child_id] = child_node
                        if child_node.get("is_shared"):
                            shared_nodes.add(child_id)
                        if child_node.get("stolen_from"):
                            stolen_nodes.add(child_id)
                        if child_node.get("is_block"):
                            blocked_nodes.add(child_id)

                    if child_id not in visited:
                        visited.add(child_id)
                        child_foc_links = (
                            child_node.get("cluster_links", {}).get(focused_id, [])
                            if child_node else []
                        )
                        child_blocked_in_foc = (
                            len(child_foc_links) >= max_links_per_node
                            or (bool(child_node and child_node.get("is_block")) and not bool(child_node and child_node.get("is_shared")))
                        )
                        if not child_blocked_in_foc:
                            next_queue.append(child_id)

            depth += 1
            if next_queue:
                layers[depth] = next_queue
            queue = next_queue

        if auto_save and candidate_pool is None:
            try:
                from MemoryModule.storage import storage
                for d_node in dirty_nodes.values():
                    storage.update_node(d_node)
            except Exception as e:
                logger.warning("Không thể lưu batch nodes sau autolink(%s): %s", focused_id, e)

        return {
            "focused_id": focused_id,
            "is_locked": is_locked,
            "reset_performed": should_reset,
            "was_reset": should_reset,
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
        - Nếu node thuộc 'knowledge': chỉ tìm trong các Locked Focused Node của 'knowledge';
          nếu chưa có chủ đề phù hợp (< 25%), tự trở thành Locked Node mới!
        - Nếu có Focused phù hợp và còn slot: link trực tiếp vào Focused.
        - Nếu có Focused phù hợp nhưng Focused đã hết chỗ: tự động link vào một trong
          các Branch phù hợp và biến node đó thành Shared (ngoại trừ Focused).
        - Nếu thật sự không có Focused nào phù hợp: bản thân nó tự trở thành Focused mới.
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

        node_domain = self._resolve_domain(node_data, node_id, default=domain)
        if node_domain and not node_data.get("domain"):
            node_data["domain"] = node_domain

        # 1. Tìm các Node trung tâm (Focused Nodes) hiện có trong hệ thống
        # ĐẶC TẢ ISOLATION (R3):
        # - Node thuộc 'self' chỉ tìm Focused Node thuộc 'self' (đồ thị Self độc lập).
        # - Node thuộc 'knowledge' chỉ tìm Focused Node thuộc 'knowledge' (đồ thị Knowledge độc lập).
        # - Node thuộc domain ngoài (user, environment) TUYỆT ĐỐI không bao giờ nhận node 'self' làm Focused Node!
        if node_domain == "self":
            existing_focused = [
                n for n in node_map.values()
                if n["id"] != node_id
                and self.is_focused_node(n)
                and self._resolve_domain(n) == "self"
            ]
        elif node_domain == "knowledge":
            existing_focused = [
                n for n in node_map.values()
                if n["id"] != node_id
                and self.is_focused_node(n)
                and self._resolve_domain(n) == "knowledge"
            ]
        else:
            existing_focused = [
                n for n in node_map.values()
                if n["id"] != node_id
                and self.is_focused_node(n)
                and self._resolve_domain(n) != "self"
            ]

        def _promote_self_to_focused(reason: str) -> Dict[str, Any]:
            node_data["role"] = "focused"
            node_data["cluster_id"] = node_id
            node_data["shared_clusters"] = [node_id]
            node_data["attention_frozen"] = True
            if node_domain == "knowledge":
                node_data["is_locked"] = True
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
                "is_locked": bool(node_data.get("is_locked")),
                "reason": reason,
            }

        # 2. Nếu chưa có bất kỳ Focused Node nào -> Tự làm Focused (hoặc Locked Node nếu ở Knowledge)!
        if not existing_focused:
            return _promote_self_to_focused("no_existing_focused")

        # 3. Chấm điểm tương thích của node mới với các Focused hiện có
        eligible_focused: List[Tuple[int, float, float, Dict[str, Any]]] = []
        for fn in existing_focused:
            fn_dom = self._resolve_domain(fn)
            overlap = self._compute_overlap_ratio(node_data, fn)
            if overlap >= min_overlap_ratio:
                aff = self._compute_affinity(node_data, fn)
                same_dom = 1 if (node_domain and fn_dom == node_domain) else 0
                eligible_focused.append((same_dom, aff, overlap, fn))

        # 4. Nếu không có Focused nào đạt >= 25% overlap -> Tự trở thành Focused!
        if not eligible_focused:
            return _promote_self_to_focused("no_matching_focused_above_threshold")

        # 5. Có Focused phù hợp: Ưu tiên cùng domain trước, sau đó chọn affinity cao nhất
        eligible_focused.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        _, best_aff, best_overlap, best_fn = eligible_focused[0]
        best_foc_id = str(best_fn["id"])
        best_fn_dom = self._resolve_domain(best_fn, best_foc_id)

        foc_cl = best_fn.setdefault("cluster_links", {})
        foc_links = foc_cl.setdefault(best_foc_id, [])

        is_cross_domain = bool(
            node_domain and best_fn_dom and node_domain != best_fn_dom
        )

        # Trường hợp A: Focused còn slot trống (< 10) -> Link thẳng vào Focused!
        if len(foc_links) < max_links_per_node:
            if not any((l.get("target_id") if isinstance(l, dict) else str(l)) == node_id for l in foc_links):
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
                if node_data.get("cluster_id") and node_data["cluster_id"] not in sc:
                    sc.append(node_data["cluster_id"])
                if best_foc_id not in sc:
                    sc.append(best_foc_id)
            else:
                node_data["cluster_id"] = best_foc_id
                node_data["shared_clusters"] = [best_foc_id]

            self._sync_flat_links(best_fn)
            self._sync_flat_links(node_data)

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
            and (node_domain == "self" or self._resolve_domain(n) != "self")
        ]

        scored_branches = []
        for br in cluster_branches:
            br_cl = br.setdefault("cluster_links", {})
            br_links = br_cl.setdefault(best_foc_id, [])
            if len(br_links) < max_links_per_node:
                br_overlap = self._compute_overlap_ratio(node_data, br)
                if br_overlap >= min_overlap_ratio:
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
                if node_data.get("cluster_id") and node_data["cluster_id"] not in sc:
                    sc.append(node_data["cluster_id"])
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

            self._sync_flat_links(target_br)
            self._sync_flat_links(node_data)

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

        # Nếu cả Branch cũng không còn slot hoặc không đủ overlap -> Buộc phải tự làm Focused mới
        return _promote_self_to_focused("cluster_full_became_new_focused")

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
        - Nếu node là Focused Node, hủy đăng ký trong recent_focused, dọn sạch khoang cluster_links[node_id]
          và shared_clusters chứa node_id ở toàn bộ các node liên quan, đồng thời chuyển giao cluster_id hợp lệ.
        - Đếm số node còn lại trong các Focused bị ảnh hưởng. Nếu Focused nào bị
          sụt dưới 25 nodes, tự động chạy lại lệnh autolink() cho Focused đó.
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
            clusters_affected.add(node_id)
            with self._lock:
                if node_id in self.recent_focused:
                    self.recent_focused.remove(node_id)
                    self._save_history()

        # 2. Gọt sạch mọi link 2 chiều trỏ về node_id ở tất cả các node khác
        dirty_nodes: List[Dict[str, Any]] = []

        for nid, n in list(node_map.items()):
            if nid == node_id:
                continue

            modified = False
            n_dom = self._resolve_domain(n, nid)
            cl = n.get("cluster_links", {})

            # Nếu node bị xóa là một Focused Node -> Xóa hẳn khoang cluster_links[node_id]
            if was_focused and isinstance(cl, dict) and node_id in cl:
                cl.pop(node_id, None)
                modified = True

            if isinstance(cl, dict):
                for foc_key, links_list in list(cl.items()):
                    new_links = [
                        l for l in links_list
                        if (l["target_id"] if isinstance(l, dict) else str(l)) != node_id
                    ]
                    if len(new_links) != len(links_list):
                        if new_links or foc_key == nid:
                            cl[foc_key] = new_links
                        else:
                            # Khoang liên kết vào cụm foc_key đã rỗng hoàn toàn
                            cl.pop(foc_key, None)
                            if n.get("cluster_id") != foc_key and "shared_clusters" in n and foc_key in n["shared_clusters"]:
                                n["shared_clusters"] = [c for c in n["shared_clusters"] if c != foc_key]
                        modified = True

            curr_links = n.get("links", [])
            if node_id in curr_links or modified:
                if isinstance(cl, dict) and cl:
                    self._sync_flat_links(n)
                else:
                    n["links"] = [l for l in curr_links if l != node_id]
                modified = True

            sc = n.get("shared_clusters", [])
            if node_id in sc:
                sc = [c for c in sc if c != node_id]
                n["shared_clusters"] = sc
                modified = True

            if was_focused and n.get("cluster_id") == node_id:
                # Chuyển giao cluster_id về cụm còn lại trong shared_clusters (ưu tiên cùng domain)
                # ĐẶC TẢ ISOLATION (R3): Node ngoài (n_dom != "self") TUYỆT ĐỐI không bao giờ nhận cluster_id là "self"!
                eligible_sc = [
                    c for c in sc
                    if c != node_id and (n_dom == "self" or self._resolve_domain(node_map.get(c), c) != "self")
                ]
                same_dom_clusters = [
                    c for c in eligible_sc
                    if self._resolve_domain(node_map.get(c), c) == n_dom
                ]
                if same_dom_clusters:
                    n["cluster_id"] = same_dom_clusters[0]
                elif eligible_sc:
                    n["cluster_id"] = eligible_sc[0]
                else:
                    n["cluster_id"] = None
                modified = True

            if modified:
                sc_now = n.get("shared_clusters", [])
                has_cross_domain_link = False
                for tid in n.get("links", []):
                    t_node = node_map.get(tid)
                    t_dom = self._resolve_domain(t_node, tid)
                    if t_dom and n_dom and t_dom != n_dom:
                        has_cross_domain_link = True
                        break

                if len(sc_now) > 1 or has_cross_domain_link:
                    if not self.is_focused_node(n) or (n_dom == "knowledge" and has_cross_domain_link):
                        n["is_shared"] = True
                else:
                    n["is_shared"] = False

                if not n.get("is_shared"):
                    foc_c = n.get("cluster_id") or nid
                    c_links = cl.get(foc_c, []) if isinstance(cl, dict) else n.get("links", [])
                    n["is_block"] = len(c_links) >= MAX_LINKS_PER_NODE
                else:
                    n["is_block"] = all(
                        len(v) >= MAX_LINKS_PER_NODE for v in cl.values()
                    ) if isinstance(cl, dict) and cl else False

                dirty_nodes.append(n)

        if auto_save and candidate_pool is None and dirty_nodes:
            try:
                from MemoryModule.storage import storage
                for d_node in dirty_nodes:
                    storage.update_node(d_node)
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
            if foc_id == node_id or foc_id not in node_map:
                continue  # Node Focused này đã bị xóa hoặc không tồn tại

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
                        candidate_pool=candidate_pool if candidate_pool is not None else list(node_map.values()),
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
        - RÀNG BUỘC LOCKED NODE & KNOWLEDGE: Tuyệt đối cấm đảo chính ở domain 'knowledge'
          hoặc trên bất kỳ Locked Node nào (ném LockedNodeUsurpationError).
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

        # 1. KIỂM TRA CHỦ QUYỀN CHÂU LỤC (CẤM ĐẢO CHÍNH XUYÊN DOMAIN, KỂ CẢ KHI THIẾU TRƯỜNG DOMAIN)
        old_dom = self._resolve_domain(old_foc, focused_id)
        br_dom = self._resolve_domain(branch_node, branch_id)
        if old_dom and not old_foc.get("domain"):
            old_foc["domain"] = old_dom
        if br_dom and not branch_node.get("domain"):
            branch_node["domain"] = br_dom

        # RÀNG BUỘC CHỦ QUYỀN CHÂU LỤC & ISOLATION (R3):
        # Nghiêm cấm tuyệt đối đảo chính giữa Self và Domain ngoài
        if old_dom == "self" or br_dom == "self":
            if old_dom != br_dom:
                raise CrossDomainUsurpationError(
                    f"Cross-Domain Usurpation Prohibited: Branch '{branch_id}' (domain='{br_dom}') cannot overthrow Focused Node '{focused_id}' (domain='{old_dom}')"
                )

        if (old_dom and br_dom and old_dom != br_dom) or (old_dom != br_dom and (old_dom is not None or br_dom is not None)):
            raise CrossDomainUsurpationError(
                f"Cross-Domain Usurpation Prohibited: Branch '{branch_id}' (domain='{br_dom}') cannot overthrow Focused Node '{focused_id}' (domain='{old_dom}')"
            )

        # 1B. KIỂM TRA LOCKED NODE & KNOWLEDGE (NGHIÊM CẤM ĐẢO CHÍNH TRONG KNOWLEDGE)
        if self.is_locked_node(old_foc) or old_dom == "knowledge" or br_dom == "knowledge":
            raise LockedNodeUsurpationError(
                f"Locked Node Usurpation Prohibited: Node '{focused_id}' is a Locked Node in domain '{old_dom}' and cannot be overthrown."
            )

        # 2. GIÁNG CẤP FOCUSED CŨ
        old_foc["role"] = "branch"
        old_foc["cluster_id"] = branch_id
        old_foc["attention_frozen"] = False
        old_foc["is_locked"] = False
        old_sc = [branch_id if c == focused_id else c for c in old_foc.get("shared_clusters", [])]
        if branch_id not in old_sc:
            old_sc.insert(0, branch_id)
        old_foc["shared_clusters"] = list(dict.fromkeys(old_sc))
        old_foc["is_shared"] = len(old_foc["shared_clusters"]) > 1

        # 3. THĂNG CẤP BRANCH LÊN LÀM FOCUSED MỚI
        branch_node["role"] = "focused"
        branch_node["cluster_id"] = branch_id
        branch_node["attention_frozen"] = True
        br_sc = [branch_id if c == focused_id else c for c in branch_node.get("shared_clusters", [])]
        if branch_id not in br_sc:
            br_sc.insert(0, branch_id)
        branch_node["shared_clusters"] = list(dict.fromkeys(br_sc))
        branch_node["is_shared"] = len(branch_node["shared_clusters"]) > 1
        self.record_focused(branch_id)

        # 4. KẾ THỪA TOÀN BỘ DI SẢN / CHUYỂN TOÀN BỘ LINK VỀ FOCUSED MỚI
        old_cluster_links = list(old_foc.setdefault("cluster_links", {}).get(focused_id, []))
        branch_node.setdefault("cluster_links", {}).pop(focused_id, None)
        new_foc_links = branch_node["cluster_links"].setdefault(branch_id, [])

        new_foc_links.append({
            "target_id": focused_id,
            "weight": 0.95,
            "rel": "branch",
            "direction": "outward",
        })
        old_foc["cluster_links"][branch_id] = [{
            "target_id": branch_id,
            "weight": 0.95,
            "rel": "focused",
            "direction": "inward_to_focus",
        }]
        old_foc["cluster_links"].pop(focused_id, None)

        direct_child_ids = {
            (l["target_id"] if isinstance(l, dict) else str(l))
            for l in old_cluster_links
        } - {branch_id, focused_id}

        # Bao gồm cả các node tầng sâu hơn (layer 2+) thuộc cụm focused_id trong node_map
        all_member_ids = set(direct_child_ids)
        for nid, n in node_map.items():
            if nid in (focused_id, branch_id):
                continue
            if (
                n.get("cluster_id") == focused_id
                or focused_id in n.get("cluster_links", {})
                or focused_id in n.get("shared_clusters", [])
            ):
                all_member_ids.add(nid)

        migrated_count = 0
        dirty_children: List[Dict[str, Any]] = []

        for target_id in sorted(all_member_ids):
            child_node = node_map.get(target_id)
            if not child_node and candidate_pool is None:
                try:
                    from MemoryModule.storage import storage
                    child_node = storage.read_node(target_id)
                except Exception:
                    child_node = None
            if not child_node:
                continue

            child_dom = self._resolve_domain(child_node, target_id)
            is_same_domain = (child_dom == br_dom) or (child_dom is None and br_dom is None)

            c_links = child_node.setdefault("cluster_links", {})
            if focused_id in c_links:
                old_c_entries = c_links.pop(focused_id, [])
                if target_id in direct_child_ids:
                    c_links[branch_id] = [
                        {"target_id": branch_id, "weight": 0.85, "rel": "focused", "direction": "inward_to_focus"}
                    ]
                else:
                    # Node tầng sâu: thay thế các mắt xích trỏ về focused_id thành branch_id
                    updated_entries = []
                    for entry in old_c_entries:
                        if isinstance(entry, dict):
                            new_e = dict(entry)
                            if new_e.get("target_id") == focused_id:
                                new_e["target_id"] = branch_id
                            updated_entries.append(new_e)
                        else:
                            updated_entries.append(branch_id if str(entry) == focused_id else entry)
                    c_links[branch_id] = updated_entries

            # Chỉ đổi cluster_id chính nếu child_node cùng domain và không phải Locked Node của cụm khác
            if child_node.get("cluster_id") == focused_id and is_same_domain and not self.is_locked_node(child_node):
                child_node["cluster_id"] = branch_id

            if "shared_clusters" in child_node:
                new_sc = [branch_id if c == focused_id else c for c in child_node["shared_clusters"]]
                if branch_id not in new_sc:
                    new_sc.append(branch_id)
                child_node["shared_clusters"] = list(dict.fromkeys(new_sc))
                if not is_same_domain or len(child_node["shared_clusters"]) > 1:
                    child_node["is_shared"] = True

            if target_id in direct_child_ids and len(new_foc_links) < MAX_LINKS_PER_NODE:
                if not any((l.get("target_id") if isinstance(l, dict) else str(l)) == target_id for l in new_foc_links):
                    new_foc_links.append({
                        "target_id": target_id,
                        "weight": 0.85,
                        "rel": "branch",
                        "direction": "outward",
                    })

            self._sync_flat_links(child_node)
            migrated_count += 1
            dirty_children.append(child_node)

        self._sync_flat_links(branch_node)
        self._sync_flat_links(old_foc)

        if auto_save and candidate_pool is None:
            try:
                from MemoryModule.storage import storage
                for child_node in dirty_children:
                    storage.update_node(child_node)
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
        Nếu chưa có, tự động chọn 1 node làm Focused Node của Domain đó
        (riêng domain 'knowledge' sẽ được đánh dấu is_locked = True).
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
                if domain == "knowledge":
                    n["is_locked"] = True
                    n["attention_frozen"] = True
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
            if domain == "knowledge":
                chosen_node["is_locked"] = True
            if auto_save and candidate_pool is None:
                try:
                    from MemoryModule.storage import storage
                    storage.update_node(chosen_node)
                except Exception:
                    pass
            return chosen_id
        return chosen_id

    # =========================================================================
    # 8. ĐỘNG LỰC HỌC ATTENTION (DECAY MẠNH TAY KHI THẤP & TỰ XÓA KHI <= 0)
    # =========================================================================
    def tick_attention(
        self,
        candidate_pool: Optional[List[Dict[str, Any]]] = None,
        domain: Optional[str] = None,
        base_drop: float = 1.0,
        accel_scale: float = 5.0,
        auto_save: bool = True,
    ) -> Dict[str, Any]:
        """
        Chu kỳ suy giảm điểm Attention (Attention Decay):
        - Trừ phi là Focused Node (hoặc Locked Node / attention_frozen=True / anchor <= -1000),
          mọi Node nhánh đều bị trừ điểm Attention sau mỗi chu kỳ.
        - Càng thấp càng bị trừ mạnh tay (Accelerated Decay):
            delta = base_drop * (1.0 + accel_scale / max(attention, 0.5))
        - Khi Attention <= 0: Node tự động biến mất hoàn toàn (gọi delete() dọn sạch link).
        """
        node_map: Dict[str, Dict[str, Any]] = {}
        if candidate_pool is not None:
            for item in candidate_pool:
                if isinstance(item, dict) and item.get("id"):
                    node_map[str(item["id"])] = item
        else:
            try:
                from MemoryModule.storage import storage
                for n in storage.list_nodes(domain=domain):
                    if n.get("id"):
                        node_map[str(n["id"])] = n
            except Exception as e:
                raise StorageLinkingError(f"Storage error in tick_attention: {e}")

        frozen_ids: List[str] = []
        decayed_ids: List[str] = []
        vanished_ids: List[str] = []
        to_delete: List[str] = []

        for nid, n in list(node_map.items()):
            imp = float(n.get("importance", 10.0))
            if (
                self.is_focused_node(n)
                or self.is_locked_node(n)
                or n.get("attention_frozen") is True
                or imp <= -1000
            ):
                n["attention_frozen"] = True
                if "attention" not in n:
                    n["attention"] = max(imp, 10.0)
                frozen_ids.append(nid)
                continue

            att = float(n.get("attention", imp))
            delta = float(base_drop) * (1.0 + float(accel_scale) / max(att, 0.5))
            new_att = round(att - delta, 4)
            n["attention"] = new_att

            if new_att <= 0.0:
                to_delete.append(nid)
            else:
                decayed_ids.append(nid)
                if auto_save and candidate_pool is None:
                    try:
                        from MemoryModule.storage import storage
                        storage.update_node(n)
                    except Exception:
                        pass

        for dead_id in to_delete:
            self.delete(
                node_id=dead_id,
                candidate_pool=candidate_pool,
                domain=domain,
                auto_save=auto_save,
            )
            vanished_ids.append(dead_id)

        return {
            "status": "completed",
            "scanned": len(node_map),
            "frozen_count": len(frozen_ids),
            "decayed_count": len(decayed_ids),
            "vanished_count": len(vanished_ids),
            "vanished_ids": vanished_ids,
            "protected_nodes": frozen_ids,
            "decayed_nodes": decayed_ids,
            "deleted_nodes": vanished_ids,
        }

    def boost_attention(
        self,
        node_id: str,
        amount: float = 5.0,
        boost_amount: Optional[float] = None,
        candidate_pool: Optional[List[Dict[str, Any]]] = None,
        auto_save: bool = True,
    ) -> Dict[str, Any]:
        """Hồi phục / cộng thêm điểm Attention khi một Node được nhắc tới hoặc kích hoạt."""
        node_id = str(node_id)
        actual_boost = float(boost_amount if boost_amount is not None else amount)
        target = None
        if candidate_pool is not None:
            for item in candidate_pool:
                if isinstance(item, dict) and str(item.get("id")) == node_id:
                    target = item
                    break
        else:
            try:
                from MemoryModule.storage import storage
                target = storage.read_node(node_id)
            except Exception:
                target = None

        if not target:
            raise NodeNotFoundError(f"Node {node_id} không tồn tại trong boost_attention.")

        curr_att = float(target.get("attention", target.get("importance", 10.0)))
        new_att = round(curr_att + actual_boost, 4)
        target["attention"] = new_att

        if auto_save and candidate_pool is None:
            try:
                from MemoryModule.storage import storage
                storage.update_node(target)
            except Exception:
                pass
        return {
            "node_id": node_id,
            "old_attention": curr_att,
            "new_attention": new_att,
            "boost_amount": actual_boost,
        }

    # =========================================================================
    # 9. CLUSTER MITOSIS: TỰ PHÂN ĐÀN KHI CỤM QUÁ TẢI (KHÔNG ÁP DỤNG CHO KNOWLEDGE)
    # =========================================================================
    def mitosis(
        self,
        focused_id: Optional[str] = None,
        candidate_pool: Optional[List[Dict[str, Any]]] = None,
        threshold: int = MITOSIS_THRESHOLD,
        mitosis_threshold: Optional[int] = None,
        max_links_per_node: int = MAX_LINKS_PER_NODE,
        auto_save: bool = True,
    ) -> Dict[str, Any]:
        """
        Tự phân bào cụm (Cluster Mitosis) khi một Focused Node bị quá tải (> threshold nodes):
        - ĐẶC TẢ BẮT BUỘC: KHÔNG áp dụng cho domain 'knowledge' hoặc Locked Nodes!
        - Chỉ áp dụng cho các domain động ('user', 'environment', 'self').
        - Chọn Branch mạnh nhất nội domain (nhiều nhánh con nhất, điểm Attention/Importance cao nhất)
          để tách ra làm một Focused Node mới độc lập.
        - Phân chia các nhánh con có độ tương thích gần với Focused mới sang cụm mới,
          đồng thời giữ cầu nối Shared Node giữa 2 cụm.
        - Nếu `focused_id=None`: tự động rà soát toàn bộ các Focused Node hiện có trong pool/storage.
        """
        eff_threshold = int(mitosis_threshold if mitosis_threshold is not None else threshold)
        node_map: Dict[str, Dict[str, Any]] = {}

        if candidate_pool is not None:
            for item in candidate_pool:
                if isinstance(item, dict) and item.get("id"):
                    node_map[str(item["id"])] = item
        else:
            try:
                from MemoryModule.storage import storage
                for n in storage.list_nodes():
                    if n.get("id"):
                        node_map[str(n["id"])] = n
            except Exception as e:
                raise StorageLinkingError(f"Storage error in mitosis: {e}")

        # Chế độ quét toàn cục nếu không truyền focused_id cụ thể
        if focused_id is None:
            pool_list = candidate_pool if candidate_pool is not None else list(node_map.values())
            all_focused_ids = [
                str(n["id"]) for n in pool_list
                if isinstance(n, dict) and n.get("id") and self.is_focused_node(n)
            ]
            split_clusters: List[Dict[str, Any]] = []
            skipped_clusters: List[str] = []
            for fid in all_focused_ids:
                single_res = self.mitosis(
                    focused_id=fid,
                    candidate_pool=pool_list,
                    threshold=eff_threshold,
                    max_links_per_node=max_links_per_node,
                    auto_save=auto_save,
                )
                if single_res.get("status") == "mitosis_completed":
                    split_clusters.append(single_res)
                else:
                    skipped_clusters.append(fid)
            return {
                "status": "completed",
                "total_splits": len(split_clusters),
                "split_clusters": split_clusters,
                "skipped_clusters": skipped_clusters,
            }

        focused_id = str(focused_id)
        focused_node = node_map.get(focused_id)
        if not focused_node:
            raise NodeNotFoundError(f"Focused node {focused_id} không tồn tại để mitosis.")

        foc_domain = self._resolve_domain(focused_node, focused_id, default="user")
        if foc_domain == "knowledge" or self.is_locked_node(focused_node):
            return {
                "status": "skipped_locked_or_knowledge",
                "focused_id": focused_id,
                "domain": foc_domain,
                "reason": "Mitosis does not apply to Knowledge or Locked Nodes.",
            }

        cluster_members = [
            n for n in node_map.values()
            if n.get("cluster_id") == focused_id or focused_id in n.get("cluster_links", {})
        ]
        cluster_size = len(cluster_members)

        if cluster_size <= eff_threshold:
            return {
                "status": "below_threshold",
                "focused_id": focused_id,
                "cluster_size": cluster_size,
                "threshold": eff_threshold,
            }

        # Tìm ứng viên Branch nội domain mạnh nhất để tách đàn
        same_domain_branches = [
            n for n in cluster_members
            if str(n["id"]) != focused_id
            and self._resolve_domain(n, default="user") == foc_domain
            and not self.is_focused_node(n)
        ]

        if not same_domain_branches:
            return {
                "status": "no_eligible_branch",
                "focused_id": focused_id,
                "cluster_size": cluster_size,
            }

        def _branch_strength(br: Dict[str, Any]) -> Tuple[int, float, int]:
            deg = len(br.get("cluster_links", {}).get(focused_id, []))
            att = float(br.get("attention", br.get("importance", 10.0)))
            feat_cnt = len(self._extract_feature_set(br))
            return (deg, att, feat_cnt)

        same_domain_branches.sort(key=_branch_strength, reverse=True)
        new_foc_node = same_domain_branches[0]
        new_foc_id = str(new_foc_node["id"])

        # Thăng cấp new_foc_node thành Focused Node độc lập & gỡ khỏi cụm cũ
        new_foc_node.get("cluster_links", {}).pop(focused_id, None)
        self._sync_flat_links(new_foc_node)
        new_foc_node["role"] = "focused"
        new_foc_node["cluster_id"] = new_foc_id
        new_foc_node["is_shared"] = False
        new_foc_node["shared_clusters"] = [new_foc_id]
        new_foc_node["attention_frozen"] = True
        new_foc_node["is_block"] = False
        self.record_focused(new_foc_id)

        # Phân bổ ~50% các branch phù hợp sang cụm mới
        other_branches = [
            n for n in same_domain_branches[1:]
            if str(n["id"]) not in (focused_id, new_foc_id)
        ]
        other_branches.sort(
            key=lambda n: (
                self._compute_affinity(n, new_foc_node) - self._compute_affinity(n, focused_node)
            ),
            reverse=True,
        )

        target_split_count = max(1, len(other_branches) // 2)
        migrating_branches = other_branches[:target_split_count]
        migrated_ids: List[str] = []

        for mb in migrating_branches:
            mb_id = str(mb["id"])
            # Gỡ khỏi cụm cũ
            mb.get("cluster_links", {}).pop(focused_id, None)
            self._sync_flat_links(mb)
            mb["cluster_id"] = new_foc_id
            mb["shared_clusters"] = [new_foc_id]
            mb["is_shared"] = False
            mb["is_block"] = False
            migrated_ids.append(mb_id)

        migrated_set = set(migrated_ids) | {new_foc_id}
        parent_pool = [n for n in node_map.values() if str(n.get("id")) not in migrated_set]
        child_pool = [new_foc_node] + migrating_branches

        # Dựng lại liên kết độc lập cho cụm mẹ và cụm con mới tách (tránh cụm mẹ chôm ngược lại ngay lập tức)
        self.autolink(
            focused_id=focused_id,
            candidate_pool=parent_pool,
            max_links_per_node=max_links_per_node,
            auto_save=False,
            force_reset=True,
        )
        self.autolink(
            focused_id=new_foc_id,
            candidate_pool=child_pool,
            max_links_per_node=max_links_per_node,
            auto_save=False,
            force_reset=True,
        )

        # Thiết lập 1 Shared Node làm cầu nối giữa 2 cụm vừa phân tách
        bridge_id = None
        if migrating_branches:
            bridge_node = migrating_branches[0]
            bridge_id = str(bridge_node["id"])
            bridge_node["is_shared"] = True
            sc = bridge_node.setdefault("shared_clusters", [])
            for cid in (new_foc_id, focused_id):
                if cid not in sc:
                    sc.append(cid)
            # Nối cầu shared về focused_node nếu còn chỗ
            foc_cl = focused_node.setdefault("cluster_links", {}).setdefault(focused_id, [])
            if len(foc_cl) < max_links_per_node:
                aff_bridge = self._compute_affinity(bridge_node, focused_node)
                foc_cl.append({
                    "target_id": bridge_id,
                    "weight": aff_bridge,
                    "rel": "branch",
                    "direction": "outward",
                })
                bridge_node.setdefault("cluster_links", {}).setdefault(focused_id, []).append({
                    "target_id": focused_id,
                    "weight": aff_bridge,
                    "rel": "focused",
                    "direction": "inward_to_focus",
                })
                self._sync_flat_links(focused_node)
                self._sync_flat_links(bridge_node)

        pool_list = list(node_map.values())
        if auto_save and candidate_pool is None:
            try:
                from MemoryModule.storage import storage
                for n in pool_list:
                    storage.update_node(n)
            except Exception as e:
                logger.warning("Không thể lưu sau mitosis: %s", e)

        return {
            "status": "mitosis_completed",
            "parent_focused_id": focused_id,
            "new_focused_id": new_foc_id,
            "domain": foc_domain,
            "original_size": cluster_size,
            "migrated_count": len(migrated_ids),
            "migrated_ids": migrated_ids,
            "bridge_shared_id": bridge_id,
        }

    # =========================================================================
    # 10. LINKTAKER.AUTOFORM(): TỰ ĐỘNG TẠO LINK TOÀN CỤC (KNOWLEDGE TRƯỚC -> ĐỘNG SAU)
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
        mitosis_threshold: int = MITOSIS_THRESHOLD,
        auto_save: bool = True,
    ) -> Dict[str, Any]:
        """
        Chế độ AUTOFORM hai giai đoạn chuẩn kiến trúc mới:
        - PHẦN A (KNOWLEDGE CHẠY TRƯỚC & KHÓA ĐỊNH DẠNG LOCKED NODE):
          1. Tách riêng toàn bộ nodes thuộc domain 'knowledge'.
          2. Các Focused Node của 'knowledge' được khóa thành Locked Node (is_locked=True),
             không reset liên kết cũ, không đảo chính, chỉ thêm Locked Node mới khi có chủ đề mới
             và liên kết khép kín nội bộ trong 'knowledge'.
        - PHẦN B (CÁC DOMAIN ĐỘNG CHẠY SAU & MƯỢN KNOWLEDGE DẠNG SHARED):
          3. Thực thi gom cụm, autolink, findlink trên 'user', 'environment', 'self'.
          4. Các domain động được phép mượn thông tin từ 'knowledge' dưới dạng Shared Node
             mà không làm biến dạng cấu trúc Locked của Knowledge.
          5. Nếu bất kỳ cụm động nào vượt ngưỡng mitosis_threshold (30 nodes), tự động phân bào (mitosis).
          6. Thiết lập các cầu nối cảm xúc (emotion_link) cho các node có dấu ấn cảm xúc 8-trục.
        """
        target_domains = domains or ["knowledge", "user", "environment", "self"]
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
                "locked_nodes": [],
                "shared_nodes": [],
                "blocked_nodes": [],
                "mitosis_events": [],
                "clusters_detail": {},
            }

        pool_list = list(node_map.values())
        clusters_detail: Dict[str, Any] = {}

        for n in pool_list:
            resolved_d = self._resolve_domain(n, default="user")
            if resolved_d and not n.get("domain"):
                n["domain"] = resolved_d

        # Phân tách Knowledge và Dynamic Domains
        knw_nodes = [n for n in pool_list if self._resolve_domain(n, default="user") == "knowledge"]
        dyn_nodes = [n for n in pool_list if self._resolve_domain(n, default="user") != "knowledge"]

        # =====================================================================
        # GIAI ĐOẠN A: XỬ LÝ RIÊNG KNOWLEDGE TRƯỚC (LOCKED NODES, KHÔNG LAN RA NGOÀI)
        # =====================================================================
        if knw_nodes:
            has_knw_focused = any(self.is_focused_node(n) for n in knw_nodes)
            if not has_knw_focused:
                best_knw = max(
                    knw_nodes,
                    key=lambda x: (
                        float(x.get("importance", 10.0)),
                        len(self._extract_feature_set(x)),
                    ),
                )
                self.lock_node(str(best_knw["id"]), candidate_pool=knw_nodes, auto_save=False)

            for n in knw_nodes:
                if self.is_focused_node(n):
                    self.lock_node(str(n["id"]), candidate_pool=knw_nodes, auto_save=False)

            knw_focused_ids = [str(n["id"]) for n in knw_nodes if self.is_focused_node(n)]
            for kfid in knw_focused_ids:
                rep = self.autolink(
                    focused_id=kfid,
                    candidate_pool=knw_nodes,  # Khép kín chỉ trong Knowledge!
                    min_overlap_ratio=min_overlap_ratio,
                    max_links_per_node=max_links_per_node,
                    steal_margin=steal_margin,
                    shared_margin=shared_margin,
                    max_depth=max_depth,
                    auto_save=False,
                    auto=True,
                    force_reset=False,  # Không reset Locked Node!
                )
                clusters_detail[kfid] = rep

            # Xử lý các node Knowledge chưa vào chủ đề nào -> Ghép vào Locked Node hoặc tạo Locked Node mới
            for _ in range(5):
                knw_orphans = [
                    n for n in knw_nodes
                    if not self.is_focused_node(n)
                    and (not n.get("links") or not n.get("cluster_id") or n.get("cluster_id") not in node_map)
                ]
                if not knw_orphans:
                    break
                knw_orphans.sort(
                    key=lambda x: (float(x.get("importance", 10.0)), len(self._extract_feature_set(x))),
                    reverse=True,
                )
                added_locked = False
                for korp in knw_orphans:
                    koid = str(korp["id"])
                    if not korp.get("links") or not korp.get("cluster_id"):
                        f_res = self.findlink(
                            node_id=koid,
                            candidate_pool=knw_nodes,
                            min_overlap_ratio=min_overlap_ratio,
                            max_links_per_node=max_links_per_node,
                            auto_save=False,
                        )
                        if f_res.get("action") == "became_focused":
                            new_lock_id = f_res.get("focused_id", koid)
                            self.lock_node(new_lock_id, candidate_pool=knw_nodes, auto_save=False)
                            rep = self.autolink(
                                focused_id=new_lock_id,
                                candidate_pool=knw_nodes,
                                min_overlap_ratio=min_overlap_ratio,
                                max_links_per_node=max_links_per_node,
                                steal_margin=steal_margin,
                                shared_margin=shared_margin,
                                max_depth=max_depth,
                                auto_save=False,
                                auto=True,
                                force_reset=False,
                            )
                            clusters_detail[new_lock_id] = rep
                            added_locked = True
                if not added_locked:
                    break

        # =====================================================================
        # GIAI ĐOẠN B: XỬ LÝ RIÊNG BIỆT SELF DOMAIN (ĐỒ THỊ ĐỘC LẬP & TỰ THÂN)
        # =====================================================================
        self_nodes = [n for n in pool_list if self._resolve_domain(n, default="user") == "self"]
        if self_nodes:
            has_self_focused = any(self.is_focused_node(n) for n in self_nodes)
            if not has_self_focused:
                best_self = max(
                    self_nodes,
                    key=lambda x: (
                        float(x.get("importance", 10.0)),
                        len(self._extract_feature_set(x, mask_self_features=False)),
                    ),
                )
                best_id = str(best_self["id"])
                best_self["role"] = "focused"
                best_self["cluster_id"] = best_id
                best_self["is_shared"] = False
                best_self["shared_clusters"] = [best_id]
                best_self["attention_frozen"] = True
                self.record_focused(best_id)

            self_focused_ids = [str(n["id"]) for n in self_nodes if self.is_focused_node(n)]
            for sfid in self_focused_ids:
                rep = self.autolink(
                    focused_id=sfid,
                    candidate_pool=self_nodes,  # Khép kín hoàn toàn chỉ trong Self!
                    min_overlap_ratio=min_overlap_ratio,
                    max_links_per_node=max_links_per_node,
                    steal_margin=steal_margin,
                    shared_margin=shared_margin,
                    max_depth=max_depth,
                    auto_save=False,
                    auto=True,
                )
                clusters_detail[sfid] = rep

            for _ in range(5):
                self_orphans = [
                    n for n in self_nodes
                    if not self.is_focused_node(n)
                    and (not n.get("links") or not n.get("cluster_id") or n.get("cluster_id") not in node_map)
                ]
                if not self_orphans:
                    break
                self_orphans.sort(
                    key=lambda x: (
                        float(x.get("importance", 10.0)),
                        len(self._extract_feature_set(x, mask_self_features=False)),
                    ),
                    reverse=True,
                )
                added_self_foc = False
                for sorp in self_orphans:
                    soid = str(sorp["id"])
                    if not sorp.get("links") or not sorp.get("cluster_id"):
                        f_res = self.findlink(
                            node_id=soid,
                            candidate_pool=self_nodes,
                            min_overlap_ratio=min_overlap_ratio,
                            max_links_per_node=max_links_per_node,
                            auto_save=False,
                        )
                        if f_res.get("action") == "became_focused":
                            new_sfid = f_res.get("focused_id", soid)
                            self.record_focused(new_sfid)
                            rep = self.autolink(
                                focused_id=new_sfid,
                                candidate_pool=self_nodes,
                                min_overlap_ratio=min_overlap_ratio,
                                max_links_per_node=max_links_per_node,
                                steal_margin=steal_margin,
                                shared_margin=shared_margin,
                                max_depth=max_depth,
                                auto_save=False,
                                auto=True,
                            )
                            clusters_detail[new_sfid] = rep
                            added_self_foc = True
                if not added_self_foc:
                    break

        # =====================================================================
        # GIAI ĐOẠN C: CÁC DOMAIN ĐỘNG NGOÀI (USER & ENV) MƯỢN KNOWLEDGE & SELF
        # =====================================================================
        ext_nodes = [
            n for n in pool_list
            if self._resolve_domain(n, default="user") not in ("knowledge", "self")
        ]
        ext_groups: Dict[str, List[Dict[str, Any]]] = {}
        for n in ext_nodes:
            d = self._resolve_domain(n, default="user") or "user"
            ext_groups.setdefault(d, []).append(n)

        for d, d_nodes in ext_groups.items():
            has_focused = any(self.is_focused_node(n) for n in d_nodes)
            if not has_focused and d_nodes:
                best_node = max(
                    d_nodes,
                    key=lambda x: (
                        float(x.get("importance", 10.0)),
                        len(self._extract_feature_set(x)),
                    ),
                )
                best_id = str(best_node["id"])
                best_node["role"] = "focused"
                best_node["cluster_id"] = best_id
                best_node["is_shared"] = False
                best_node["shared_clusters"] = [best_id]
                best_node["attention_frozen"] = True
                self.record_focused(best_id)

        ext_focused_ids = [str(n["id"]) for n in ext_nodes if self.is_focused_node(n)]
        for efid in ext_focused_ids:
            # Truyền pool_list để domain động có thể mượn node từ Knowledge & Self dưới dạng Shared Node!
            rep = self.autolink(
                focused_id=efid,
                candidate_pool=pool_list,
                min_overlap_ratio=min_overlap_ratio,
                max_links_per_node=max_links_per_node,
                steal_margin=steal_margin,
                shared_margin=shared_margin,
                max_depth=max_depth,
                auto_save=False,
                auto=True,
            )
            clusters_detail[efid] = rep

        # Phát hiện Orphans ở các domain động ngoài và tự thêm Focused mới
        for _ in range(5):
            orphans = [
                n for n in ext_nodes
                if not self.is_focused_node(n)
                and (not n.get("links") or not n.get("cluster_id") or n.get("cluster_id") not in node_map)
            ]
            if not orphans:
                break

            orphans.sort(
                key=lambda x: (
                    float(x.get("importance", 10.0)),
                    len(self._extract_feature_set(x)),
                ),
                reverse=True,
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

        # =====================================================================
        # GIAI ĐOẠN C: PHÂN BÀO CỤM (MITOSIS) CHO DOMAIN ĐỘNG QUÁ TẢI
        # =====================================================================
        mitosis_events: List[Dict[str, Any]] = []
        current_dyn_focused = [str(n["id"]) for n in dyn_nodes if self.is_focused_node(n)]
        for dfid in current_dyn_focused:
            m_res = self.mitosis(
                focused_id=dfid,
                candidate_pool=pool_list,
                threshold=mitosis_threshold,
                max_links_per_node=max_links_per_node,
                auto_save=False,
            )
            if m_res.get("status") == "mitosis_completed":
                mitosis_events.append(m_res)

        # =====================================================================
        # GIAI ĐOẠN D: TỰ ĐIỀU CHỈNH TOÀN CỤC CHO ĐÚNG RÀNG BUỘC KIẾN TRÚC
        # =====================================================================
        shared_nodes_set: Set[str] = set()
        blocked_nodes_set: Set[str] = set()
        final_focused_set: Set[str] = set()
        locked_nodes_set: Set[str] = set()

        for n in pool_list:
            nid = str(n["id"])
            n_domain = self._resolve_domain(n, nid, default="user") or "user"
            cl_dict = n.get("cluster_links", {})
            if isinstance(cl_dict, dict) and cl_dict:
                n_links = self._sync_flat_links(n)
            else:
                n_links = list(dict.fromkeys(n.get("links", [])))
                n["links"] = n_links

            # 1. Ràng buộc Focused Node & Locked Node
            if self.is_focused_node(n):
                n["role"] = "focused"
                n["cluster_id"] = nid
                n["attention_frozen"] = True
                if n_domain == "knowledge" or n.get("is_locked"):
                    n["is_locked"] = True
                    locked_nodes_set.add(nid)
                if len(n.get("shared_clusters", [])) <= 1:
                    n["is_shared"] = False
                final_focused_set.add(nid)
                self.record_focused(nid)

            # 2. Ràng buộc Chủ quyền Châu lục & Xuyên Domain (Shared Node)
            is_cross_domain = False
            for target_id in n.get("links", []):
                target_node = node_map.get(target_id)
                if target_node:
                    t_domain = self._resolve_domain(target_node, target_id, default="user")
                    if t_domain != n_domain:
                        is_cross_domain = True
                        break

            sc = n.get("shared_clusters", [])
            if len(sc) > 1 or is_cross_domain:
                if not self.is_focused_node(n) or (n_domain == "knowledge" and is_cross_domain):
                    n["is_shared"] = True
                    shared_nodes_set.add(nid)

            if n.get("is_shared"):
                shared_nodes_set.add(nid)

            # 3. Ràng buộc Giới hạn slots & is_block
            if not n.get("is_shared"):
                if len(n_links) >= max_links_per_node:
                    n["is_block"] = True
                    n["links"] = n_links[:max_links_per_node]
                    blocked_nodes_set.add(nid)
                else:
                    n["is_block"] = False
            else:
                # Shared node được cấp tối đa max_links_per_node cho MỖI khoang cluster độc lập
                if isinstance(cl_dict, dict) and cl_dict:
                    for c_key, c_val in list(cl_dict.items()):
                        if len(c_val) > max_links_per_node:
                            cl_dict[c_key] = c_val[:max_links_per_node]
                    self._sync_flat_links(n)
                    all_compartments_full = all(
                        len(v) >= max_links_per_node for v in cl_dict.values()
                    )
                    n["is_block"] = all_compartments_full
                    if all_compartments_full:
                        blocked_nodes_set.add(nid)
                else:
                    n["is_block"] = len(n_links) >= max_links_per_node
                    if n["is_block"]:
                        blocked_nodes_set.add(nid)

        # GIAI ĐOẠN E: AUTO-SAVE NẾU YÊU CẦU
        if auto_save and candidate_pool is None:
            try:
                from MemoryModule.storage import storage
                for n in pool_list:
                    storage.update_node(n)
                logger.info("autoform: Đã lưu thành công %d nodes vào Physical Storage", len(pool_list))
            except Exception as e:
                logger.error("autoform: Lỗi lưu storage: %s", e)

        knowledge_clusters = sorted([
            fid for fid in final_focused_set
            if self._resolve_domain(node_map.get(fid), fid, default="user") == "knowledge"
        ])
        dynamic_clusters = sorted([
            fid for fid in final_focused_set
            if self._resolve_domain(node_map.get(fid), fid, default="user") != "knowledge"
        ])

        return {
            "status": "completed",
            "total_nodes": len(pool_list),
            "total_clusters": len(final_focused_set),
            "focused_nodes": sorted(list(final_focused_set)),
            "locked_nodes": sorted(list(locked_nodes_set)),
            "knowledge_clusters": knowledge_clusters,
            "dynamic_clusters": dynamic_clusters,
            "shared_nodes": sorted(list(shared_nodes_set)),
            "blocked_nodes": sorted(list(blocked_nodes_set)),
            "mitosis_events": mitosis_events,
            "clusters_detail": clusters_detail,
        }

    # =========================================================================
    # 11. TRUY HỒI LEO THANG 4 CẤP ĐỘ & ACTIVE CLARIFICATION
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
        - Cấp độ 2 (Intra-Cluster Rescue): Mở link nội cụm.
        - Cấp độ 3 (Cross-Cluster Jump): Lần theo Shared Nodes (bao gồm Knowledge được mượn dạng Shared)
          để nhảy sang cụm khác (các node từ branch domain được gắn cờ supporting context).
        - Cấp độ 4 (Chained Bridges): Duyệt sâu qua các trạm trung chuyển tiếp theo.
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
                if n["id"] != root_node["id"]
                and (
                    n.get("cluster_id") == foc_id
                    or foc_id in n.get("cluster_links", {})
                )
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
                                # Anti-leak (R4): Khi truy vấn ngoài self, tuyệt đối không rò rỉ node self
                                if focused_domain != "self" and self._resolve_domain(cn) == "self":
                                    continue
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
        primary_hits = [
            n for n in all_nodes
            if n.get("domain", "user") == focused_domain
            and score_node(n) > 0
            and (focused_domain == "self" or self._resolve_domain(n) != "self")
        ]
        supp_hits = [
            n for n in all_nodes
            if n.get("domain", "user") != focused_domain
            and score_node(n) > 0
            and (focused_domain == "self" or self._resolve_domain(n) != "self")
        ]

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
            if str(n.get("domain", "")).lower() == "self" or str(n.get("id", "")).startswith("slf_"):
                continue  # Anti-leak guard: suppress self supporting context from prompt
            dom = n.get("domain", "env").upper()
            content = " ".join(str(n.get("content", "")).split())
            if content:
                lines.append(f"[SUPPORTING CONTEXT - {dom}] {content}")

        return lines


# Khởi tạo singleton mặc định để import và gọi trực tiếp
linktaker = LinkTaker()
