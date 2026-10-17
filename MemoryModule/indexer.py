# -*- coding: utf-8 -*-
"""
MemoryModule/indexer.py — Two-Way Concept Registry & Deduplication Engine for Project PPA

TẦNG 2: KIẾN TRÚC NHẬN DIỆN FILE & TỪ ĐIỂN 2 CHIỀU (INDEXING & REGISTRY)
Tách rời hoàn toàn khỏi nội dung văn bản.
Chịu trách nhiệm:
  1. features.json: Vector 1D toàn cục lưu tên các khái niệm tiếng Anh chuẩn hóa (Canonical Concepts).
  2. feature_index.json: Inverted Index ánh xạ { feature_idx -> [node_ids] }.
  3. Deduplication Check: Tìm kiếm kiểm tra trùng lặp siêu tốc qua tập feature con.
"""

import json
import math
import os
import re
import threading
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_DIR = os.path.join(ROOT_DIR, "data")
FEATURES_FILE = os.path.join(INDEX_DIR, "features.json")
FEATURE_INDEX_FILE = os.path.join(INDEX_DIR, "feature_index.json")


def normalize_concept(name: str) -> str:
    """Chuẩn hóa tên concept thành lowercase dot-notation."""
    clean = re.sub(r"[^\w\.]", "_", name.strip().lower())
    clean = re.sub(r"_+", "_", clean).strip("_.")
    return clean or "general.misc"


class FeatureIndexRegistry:
    def __init__(self, features_path: str = FEATURES_FILE, index_path: str = FEATURE_INDEX_FILE):
        self.features_path = features_path
        self.index_path = index_path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(self.features_path), exist_ok=True)

        # In-memory caches for O(1) performance
        self.vocab: List[str] = []                     # idx -> concept name
        self.concept_to_idx: Dict[str, int] = {}       # concept name -> idx
        self.inverted_index: Dict[int, List[str]] = {} # idx -> [node_ids]

        self._load()

    def _load(self) -> None:
        """Nạp từ điển và inverted index từ đĩa vào RAM."""
        # 1. Load 1D Vocabulary
        if os.path.isfile(self.features_path):
            try:
                with open(self.features_path, "r", encoding="utf-8") as f:
                    self.vocab = json.load(f)
                    self.concept_to_idx = {c: i for i, c in enumerate(self.vocab)}
            except Exception:
                self.vocab, self.concept_to_idx = [], {}
        else:
            self.vocab, self.concept_to_idx = [], {}

        # 2. Load Inverted Index
        if os.path.isfile(self.index_path):
            try:
                with open(self.index_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                    # Convert keys back to integers
                    self.inverted_index = {int(k): v for k, v in raw.items()}
            except Exception:
                self.inverted_index = {}
        else:
            self.inverted_index = {}

    def _atomic_write_json(self, filepath: str, data: Any) -> None:
        """Ghi file JSON an toàn qua file tạm để tránh race condition."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        tmp_path = f"{filepath}.tmp.{os.getpid()}_{threading.get_ident()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, filepath)

    def _save(self) -> None:
        """Ghi từ điển và inverted index ra đĩa (Atomic)."""
        self._atomic_write_json(self.features_path, self.vocab)
        self._atomic_write_json(self.index_path, {str(k): v for k, v in self.inverted_index.items()})

    def get_or_create_indices(self, concept_names: List[str]) -> List[int]:
        """
        Chuyển danh sách tên khái niệm (string) thành danh sách chỉ số (int).
        Nếu khái niệm chưa tồn tại, append vào đuôi vector 1D (không cần sort).
        """
        indices: List[int] = []
        dirty = False

        for name in concept_names:
            norm = normalize_concept(name)
            if norm in self.concept_to_idx:
                indices.append(self.concept_to_idx[norm])
            else:
                new_idx = len(self.vocab)
                self.vocab.append(norm)
                self.concept_to_idx[norm] = new_idx
                self.inverted_index[new_idx] = []
                indices.append(new_idx)
                dirty = True

        if dirty:
            self._save()

        return sorted(list(set(indices)))

    def get_concept_name(self, idx: int) -> Optional[str]:
        """Lấy tên khái niệm từ chỉ số nguyên."""
        if 0 <= idx < len(self.vocab):
            return self.vocab[idx]
        return None

    def to_sparse_vector(self, feature_indices: List[int]) -> Dict[str, Any]:
        """Tạo vector đặc tính dạng thưa: gồm danh sách chỉ số, tên concept và trọng số."""
        unique_indices = sorted(list(set(feature_indices)))
        concepts = [self.get_concept_name(i) or f"concept_{i}" for i in unique_indices]
        return {
            "indices": unique_indices,
            "concepts": concepts,
            "weights": [1.0] * len(unique_indices),
        }

    def to_dense_vector(self, feature_indices: List[int]) -> List[float]:
        """Tạo vector đặc tính dạng dày (Multi-hot vector) trên không gian từ điển M chiều."""
        dim = len(self.vocab)
        vec = [0.0] * dim
        for idx in feature_indices:
            if 0 <= idx < dim:
                vec[idx] = 1.0
        return vec

    def compute_vector_similarity(self, indices_a: List[int], indices_b: List[int]) -> float:
        """
        Tính độ tương đồng Cosine giữa 2 vector đặc tính:
        Cosine(A, B) = |A ∩ B| / (sqrt(|A|) * sqrt(|B|))
        """
        set_a = set(indices_a)
        set_b = set(indices_b)
        if not set_a or not set_b:
            return 0.0
        intersection = len(set_a & set_b)
        if intersection == 0:
            return 0.0
        return round(intersection / (math.sqrt(len(set_a)) * math.sqrt(len(set_b))), 4)

    def register_node(self, node_id: str, feature_indices: List[int]) -> None:
        """Đăng ký ID file vào các nhánh của Inverted Index."""
        dirty = False
        for f_idx in feature_indices:
            if f_idx not in self.inverted_index:
                self.inverted_index[f_idx] = []
            if node_id not in self.inverted_index[f_idx]:
                self.inverted_index[f_idx].append(node_id)
                dirty = True

        if dirty:
            self._save()

    def unregister_node(self, node_id: str, feature_indices: Optional[List[int]] = None) -> None:
        """Rút sạch ID file khỏi Inverted Index khi node bị xóa (Decay Garbage Collect)."""
        dirty = False
        target_keys = feature_indices if feature_indices is not None else list(self.inverted_index.keys())
        for f_idx in target_keys:
            if f_idx in self.inverted_index and node_id in self.inverted_index[f_idx]:
                self.inverted_index[f_idx].remove(node_id)
                dirty = True

        if dirty:
            self._save()

    def get_candidates_for_features(self, feature_indices: List[int]) -> List[str]:
        """
        Lấy toàn bộ các node ID có dính ít nhất 1 đặc trưng trong truy vấn ($O(K)$).
        Hoàn toàn bỏ qua việc duyệt $O(N)$ toàn bộ hệ thống file!
        """
        candidates: Set[str] = set()
        for f_idx in feature_indices:
            if f_idx in self.inverted_index:
                candidates.update(self.inverted_index[f_idx])
        return list(candidates)

    def check_duplicate(
        self,
        new_indices: List[int],
        new_content: str,
        from_storage_reader,
    ) -> Optional[str]:
        """
        Kiểm tra trùng lặp siêu tốc:
        Chỉ lôi các node có cùng tập feature con ra so sánh.
        Nếu nội dung có độ tương đồng cao -> trả về node_id cũ để củng cố (không tạo file mới).
        """
        if not new_indices:
            return None

        # 1. Lọc ứng viên qua inverted index
        candidates = self.get_candidates_for_features(new_indices)
        if not candidates:
            return None

        new_words = set(re.findall(r"\w+", new_content.lower()))
        if not new_words:
            return None

        for cid in candidates:
            cnode = from_storage_reader(cid)
            if not cnode:
                continue

            c_indices = set(cnode.get("feature_indices", []))
            # Nếu trùng khớp toàn bộ hoặc phần lớn feature
            shared_feats = len(set(new_indices) & c_indices)
            if shared_feats > 0:
                # Kiểm tra độ tương đồng nội dung văn bản (Jaccard token similarity)
                c_content = cnode.get("content", "").lower()
                c_words = set(re.findall(r"\w+", c_content))
                if c_words:
                    intersection = len(new_words & c_words)
                    union = len(new_words | c_words)
                    similarity = intersection / union if union > 0 else 0.0

                    if similarity >= 0.65:  # Trùng ý nghĩa trên 65%
                        return cid

        return None


indexer = FeatureIndexRegistry()
