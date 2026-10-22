# -*- coding: utf-8 -*-
"""
MemoryModule/retriever.py — Staging Buffer & Maximum Feature Coverage Retrieval

TẦNG 3: KIẾN TRÚC LẤY FILE & PHÒNG CHỜ (RETRIEVAL & STAGING BUFFER)
Chịu trách nhiệm:
  1. Maximum Feature Coverage ($O(K)$): Tính điểm độ phủ đặc trưng và bốc đúng node khớp nhất.
  2. Phòng chờ ký ức (data/active_context.json): Ném các node thắng cuộc ra file tạm cho AI chính đọc.
  3. Quản lý dọn dẹp, hoàn tất lượt truy xuất (Update access count, last_accessed).
"""

import json
import math
import os
import re
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

from MemoryModule.indexer import external_indexer, indexer, normalize_concept, self_indexer
from MemoryModule.storage import storage

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACTIVE_CONTEXT_FILE = os.path.join(ROOT_DIR, "data", "active_context.json")

VIETNAMESE_STOPWORDS = {
    "là", "và", "của", "có", "cho", "với", "trong", "được", "các", "này", "đó",
    "những", "khi", "người", "như", "đã", "sẽ", "đang", "thì", "mà", "bị", "bởi",
    "từ", "ở", "tại", "vào", "ra", "lên", "xuống", "hôm", "nay", "qua", "ngày",
    "mai", "giờ", "mày", "tao", "tôi", "ông", "bà", "bác", "anh", "chị", "em",
    "chúng", "mình", "nó", "họ", "gì", "nào", "sao", "thế", "đâu", "ai", "không",
    "chưa", "rồi", "rất", "quá", "lắm", "nhé", "nha", "ạ", "ơi", "ê", "ủa", "alo",
    "chào", "hello", "hi", "bye", "xem", "nói", "nghe", "biết", "muốn", "thấy",
    "buổi", "sáng", "trưa", "chiều", "tối"
}

ENGLISH_STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "you", "your", "he", "him", "she",
    "her", "it", "its", "they", "them", "what", "which", "who", "whom", "this",
    "that", "these", "those", "am", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "a", "an", "the", "and",
    "but", "if", "or", "because", "as", "until", "while", "of", "at", "by", "for",
    "with", "about", "into", "through", "during", "before", "after", "to", "from",
    "in", "out", "on", "off", "then", "here", "there", "when", "where", "why",
    "how", "all", "any", "so", "than", "too", "very", "can", "will", "just"
}


class MemoryRetriever:
    def __init__(self, active_context_path: str = ACTIVE_CONTEXT_FILE):
        self.active_context_path = active_context_path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(self.active_context_path), exist_ok=True)
        self._ensure_staging_file()

    def _atomic_write_json(self, filepath: str, data: Any) -> None:
        """Ghi file JSON phòng chờ an toàn thông qua file tạm để tránh đọc file rỗng."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        tmp_path = f"{filepath}.tmp.{os.getpid()}_{threading.get_ident()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, filepath)

    def _ensure_staging_file(self) -> None:
        """Khởi tạo file phòng chờ nếu chưa tồn tại."""
        if not os.path.isfile(self.active_context_path):
            self._atomic_write_json(self.active_context_path, {"staged_at": "", "count": 0, "active_nodes": []})

    def retrieve_and_stage(
        self,
        query_text: str,
        extracted_concepts: Optional[List[str]] = None,
        limit: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        Tìm kiếm Maximum Feature Coverage qua Inverted Index ($O(K)$),
        bốc các node tốt nhất ném vào Phòng Chờ (active_context.json).
        """
        query_indices: List[int] = []

        # 1. Chuyển đổi extracted_concepts thành feature indices (hỗ trợ cả tìm kiếm tương đồng)
        if extracted_concepts:
            for c in extracted_concepts:
                norm_c = normalize_concept(c)
                idx = external_indexer.concept_to_idx.get(norm_c)
                if idx is None:
                    idx = external_indexer.find_similar_concept(norm_c)
                if idx is not None:
                    query_indices.append(idx)

        # 2. Hoặc bóc tách từ khóa tự động nếu chưa có concepts
        if not query_indices and query_text:
            raw_words = re.findall(r"\w+", query_text.lower())
            meaningful_words = [
                w for w in raw_words
                if len(w) >= 2 and w not in VIETNAMESE_STOPWORDS and w not in ENGLISH_STOPWORDS
            ]
            for word in meaningful_words:
                # Kiểm tra xem từ đó có trùng với concept nào trong vocab không
                for concept, idx in external_indexer.concept_to_idx.items():
                    if word in concept.split("."):
                        query_indices.append(idx)

        query_indices = list(set(query_indices))

        # 3. Lấy ứng viên qua Inverted Index (hoàn toàn bỏ qua O(N))
        candidates_ids = external_indexer.get_candidates_for_features(query_indices)
        if not candidates_ids and query_text:
            # Fallback 1: Text search nếu query chứa thực thể cụ thể (tên, món ăn, đồ vật)
            raw_words = re.findall(r"\w+", query_text.lower())
            meaningful_keywords = [
                w for w in raw_words
                if len(w) >= 2 and w not in VIETNAMESE_STOPWORDS and w not in ENGLISH_STOPWORDS
            ]
            if meaningful_keywords:
                matched_cands: Set[str] = set()
                for n in storage.list_nodes():
                    n_content = n.get("content", "").lower()
                    n_raw = n.get("metadata", {}).get("original_user_text", "").lower()
                    space = f"{n_content} {n_raw}"
                    if any(kw in space for kw in meaningful_keywords):
                        matched_cands.add(n["id"])
                candidates_ids.extend(list(matched_cands))

        # Khử trùng lặp ứng viên tuyệt đối trước khi chấm điểm
        candidates_ids = list(set(candidates_ids))

        if not candidates_ids:
            # Fallback 2: Rà soát các anchor bất tử (-1000)
            all_nodes = storage.list_nodes(domain="user")
            candidates_ids = [n["id"] for n in all_nodes if n.get("importance", 0) <= -1000]

        if not candidates_ids:
            self.clear_staging()
            return []

        # 4. Chấm điểm Maximum Feature Coverage
        scored_nodes: List[Tuple[float, Dict[str, Any]]] = []
        target_set = set(query_indices)
        q_clean_words = (
            [
                w for w in re.findall(r"\w+", query_text.lower())
                if len(w) >= 2 and w not in VIETNAMESE_STOPWORDS and w not in ENGLISH_STOPWORDS
            ]
            if query_text else []
        )

        for nid in candidates_ids:
            node = storage.read_node(nid)
            if not node:
                continue

            node_feats = set(node.get("feature_indices", []))
            overlap = len(target_set & node_feats)
            imp = node.get("importance", 10.0)

            # Bỏ qua node đã phân rã hoàn toàn
            if imp > -1000 and imp <= 0.05:
                continue

            # Công thức tính điểm hội tụ kết hợp Vector Similarity
            vec_sim = external_indexer.compute_vector_similarity(query_indices, list(node_feats))
            score = (vec_sim * 8.0) + (overlap * 2.0)

            # Keyword bonus
            if q_clean_words:
                n_text = (node.get("content", "") + " " + node.get("metadata", {}).get("original_user_text", "")).lower()
                kw_hits = sum(1 for kw in q_clean_words if kw in n_text)
                score += kw_hits * 3.0

            # Điểm neo bền vững Ebbinghaus
            if imp <= -1000:
                score += 5.0
            else:
                score += min(imp * 0.1, 5.0)

            scored_nodes.append((score, node))

        # 5. Sắp xếp điểm giảm dần và bốc Top K
        scored_nodes.sort(key=lambda x: x[0], reverse=True)
        winning_nodes = [node for _, node in scored_nodes[:limit]]

        # 6. Cập nhật lượt truy xuất (Plasticity)
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for node in winning_nodes:
            node["last_accessed"] = now_str
            node["access_count"] = node.get("access_count", 0) + 1
            storage.update_node(node)

        # 7. Ném các node thắng cuộc vào Phòng Chờ (active_context.json)
        self.stage_nodes(winning_nodes)
        return winning_nodes

    def stage_nodes(self, nodes: List[Dict[str, Any]]) -> None:
        """Ghi các node được chọn vào active_context.json (Atomic)."""
        payload = {
            "staged_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "count": len(nodes),
            "active_nodes": nodes,
        }
        with self._lock:
            self._atomic_write_json(self.active_context_path, payload)

    def read_staged_nodes(self) -> List[Dict[str, Any]]:
        """Đọc danh sách các node hiện có trong phòng chờ."""
        with self._lock:
            if not os.path.isfile(self.active_context_path):
                return []
            try:
                with open(self.active_context_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return data.get("active_nodes", [])
            except Exception:
                return []

    def clear_staging(self) -> None:
        """Xóa sạch phòng chờ khi kết thúc lượt trò chuyện."""
        self.stage_nodes([])

    def format_prompt_block(
        self,
        nodes: List[Dict[str, Any]],
        focused_domain: Optional[str] = None,
        needs_clarification: bool = False,
    ) -> List[str]:
        """
        Định dạng danh sách node thành các dòng bullet đơn dòng, súc tích
        để nhét thẳng vào Context của Prompt mà không làm xao nhãng LLM.
        """
        lines = []
        if needs_clarification and not nodes:
            lines.append(
                "[MEMORY STATUS] No matching memory found in storage. "
                "Politely inform the user that you don't recall this yet, and ask them for details to remember."
            )
            return lines

        for n in nodes:
            domain_tag = n.get("domain", "usr").upper()
            content = n.get("content", "").strip()
            if content:
                clean_content = " ".join(content.split())
                if focused_domain:
                    tag = "PRIMARY MEMORY" if n.get("domain") == focused_domain else "SUPPORTING CONTEXT"
                    lines.append(f"[{domain_tag}] ({tag}) {clean_content}")
                else:
                    lines.append(f"[{domain_tag}] {clean_content}")
        return lines


retriever = MemoryRetriever()
