# -*- coding: utf-8 -*-
"""
MemoryModule/indexer.py — Two-Way Concept Registry & Deduplication Engine for Project PPA

TẦNG 2: KIẾN TRÚC NHẬN DIỆN FILE & TỪ ĐIỂN 2 CHIỀU (INDEXING & REGISTRY)
Tách rời hoàn toàn khỏi nội dung văn bản.
Chịu trách nhiệm:
  1. features.json / self_features.json: Vector 1D lưu tên các khái niệm tiếng Anh chuẩn hóa.
     Có cơ chế quét toàn mảng để kiểm tra tương đồng (Fuzzy/Semantic match) trước khi append mới.
  2. feature_index.json / self_feature_index.json: Inverted Index ánh xạ { feature_idx -> [node_ids] }.
  3. Deduplication Check: Tìm kiếm kiểm tra trùng lặp siêu tốc qua tập feature con.
  4. Phân tách rõ ràng giữa Registry đối ngoại (user, knowledge, environment) và Registry tự thân (self).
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
SELF_FEATURES_FILE = os.path.join(INDEX_DIR, "self_features.json")
SELF_INDEX_FILE = os.path.join(INDEX_DIR, "self_feature_index.json")


def normalize_concept(name: str) -> str:
    """Chuẩn hóa tên concept thành lowercase dot-notation."""
    clean = re.sub(r"[^\w\.]", "_", name.strip().lower())
    clean = re.sub(r"_+", "_", clean).strip("_.")
    return clean or "general.misc"


def _stem_word(word: str) -> str:
    """Rút gọn số ít / số nhiều cơ bản tiếng Anh để so khớp đặc trưng."""
    w = word.lower().strip()
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("es") and len(w) > 3 and not w.endswith("ies"):
        return w[:-2]
    if w.endswith("s") and len(w) > 3 and not w.endswith("ss"):
        return w[:-1]
    return w


def _concept_tokens(concept: str) -> Set[str]:
    """Tách concept thành tập các token rút gọn."""
    parts = re.split(r"[\._]", concept)
    return {_stem_word(p) for p in parts if p and len(p) > 1}


class FeatureIndexRegistry:
    def __init__(self, features_path: str = FEATURES_FILE, index_path: str = FEATURE_INDEX_FILE, aliases_path: Optional[str] = None):
        self.features_path = features_path
        self.index_path = index_path
        self.aliases_path = aliases_path or features_path.replace("features.json", "aliases.json")
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(self.features_path), exist_ok=True)

        # In-memory caches for O(1) performance
        self.vocab: List[str] = []                     # idx -> concept name
        self.concept_to_idx: Dict[str, int] = {}       # concept name -> idx
        self.aliases: Dict[str, int] = {}              # alias concept -> canonical idx
        self.inverted_index: Dict[int, List[str]] = {} # idx -> [node_ids]

        self._load()

    def _load(self) -> None:
        """Nạp từ điển, alias map và inverted index từ đĩa vào RAM."""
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

        # 2. Load Persistent Aliases (O(1) fuzzy resolution across reboots)
        if os.path.isfile(self.aliases_path):
            try:
                with open(self.aliases_path, "r", encoding="utf-8") as f:
                    self.aliases = json.load(f)
                    self.concept_to_idx.update(self.aliases)
            except Exception:
                self.aliases = {}
        else:
            self.aliases = {}

        # 3. Load Inverted Index
        if os.path.isfile(self.index_path):
            try:
                with open(self.index_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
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
        """Ghi từ điển, alias map và inverted index ra đĩa (Atomic)."""
        self._atomic_write_json(self.features_path, self.vocab)
        self._atomic_write_json(self.index_path, {str(k): v for k, v in self.inverted_index.items()})
        if self.aliases:
            self._atomic_write_json(self.aliases_path, self.aliases)

    def find_similar_concept(self, candidate_name: str) -> Optional[int]:
        """
        Duyệt qua mảng đặc trưng một lượt xem có đặc trưng nào tương đồng không
        trước khi lưu đặc trưng mới (tránh trùng lặp concept phân mảnh).
        """
        cand_norm = normalize_concept(candidate_name)
        if cand_norm in self.concept_to_idx:
            return self.concept_to_idx[cand_norm]

        cand_tokens = _concept_tokens(cand_norm)
        if not cand_tokens:
            return None

        # Quét mảng đặc trưng đã có
        best_idx = None
        best_sim = 0.0

        for idx, ex_name in enumerate(self.vocab):
            ex_norm = normalize_concept(ex_name)
            if ex_norm == cand_norm:
                return idx

            ex_tokens = _concept_tokens(ex_norm)
            if not ex_tokens:
                continue

            # 1. So khớp token Jaccard (ví dụ preference.dislike.scallions vs preference.dislike.scallions_on)
            inter = len(cand_tokens & ex_tokens)
            union = len(cand_tokens | ex_tokens)
            sim = inter / union if union > 0 else 0.0

            # 2. Nếu cùng prefix nhóm, kiểm tra xem entity đích có tương đồng không
            cand_parts = cand_norm.split(".")
            ex_parts = ex_norm.split(".")
            if len(cand_parts) >= 2 and len(ex_parts) >= 2:
                if cand_parts[:-1] == ex_parts[:-1]:
                    # Cùng prefix nhóm (ví dụ preference.dislike)
                    last_cand = _stem_word(cand_parts[-1])
                    last_ex = _stem_word(ex_parts[-1])
                    if last_cand == last_ex or last_cand in last_ex or last_ex in last_cand:
                        sim = 0.95

            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        # Nếu độ tương đồng >= 0.7 -> Coi là cùng 1 đặc tính và tái sử dụng idx
        if best_sim >= 0.7 and best_idx is not None:
            return best_idx

        return None

    def get_or_create_indices(self, concept_names: List[str]) -> List[int]:
        """
        Chuyển danh sách tên khái niệm (string) thành danh sách chỉ số (int).
        Quy trình chuẩn:
        - Đi qua mảng đặc trưng một lần xem có cái nào giống/tương đồng không.
        - Nếu có -> tái sử dụng idx cũ.
        - Nếu chưa có -> append vào cuối mảng và cấp idx mới.
        """
        indices: List[int] = []
        dirty = False

        with self._lock:
            for name in concept_names:
                norm = normalize_concept(name)
                # 1. Kiểm tra trực tiếp trong cache
                if norm in self.concept_to_idx:
                    indices.append(self.concept_to_idx[norm])
                    continue

                # 2. Duyệt qua mảng đặc trưng tìm đặc trưng tương đồng
                similar_idx = self.find_similar_concept(norm)
                if similar_idx is not None:
                    # Tái sử dụng index và lưu alias vào cache & persistent map
                    self.concept_to_idx[norm] = similar_idx
                    self.aliases[norm] = similar_idx
                    indices.append(similar_idx)
                    dirty = True
                    continue

                # 3. Chưa có đặc trưng nào tương đồng -> Thêm mới vào cuối mảng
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
        with self._lock:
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
        with self._lock:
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
        with self._lock:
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
            # Nếu trùng khớp ít nhất 1 feature
            shared_feats = len(set(new_indices) & c_indices)
            if shared_feats > 0:
                # Kiểm tra độ tương đồng nội dung văn bản (Jaccard token similarity)
                c_content = cnode.get("content", "").lower()
                c_words = set(re.findall(r"\w+", c_content))
                if c_words:
                    intersection = len(new_words & c_words)
                    union = len(new_words | c_words)
                    similarity = intersection / union if union > 0 else 0.0

                    has_specific_shared_feat = False
                    for sf_idx in (set(new_indices) & c_indices):
                        feat_name = self.get_concept_name(sf_idx) or ""
                        if feat_name.count(".") >= 2 or (feat_name.count(".") >= 1 and "dislike" in feat_name):
                            has_specific_shared_feat = True
                            break

                    # Trùng khớp từ 50% nội dung HOẶC trùng hoàn toàn tập feature quan trọng HOẶC chung feature chuyên biệt với similarity >= 0.25
                    if similarity >= 0.50 or (set(new_indices) == c_indices and similarity >= 0.35) or (has_specific_shared_feat and similarity >= 0.25):
                        return cid

        return None

    def sync_storage_to_index(self, storage_instance, domain: Optional[str] = None) -> int:
        """
        Đồng bộ tự phục hồi (Self-Healing Sync):
        Quét các file JSON trên đĩa để đảm bảo toàn bộ node có mặt trong Inverted Index.
        """
        nodes = storage_instance.list_nodes(domain=domain)
        synced = 0
        with self._lock:
            dirty = False
            for n in nodes:
                nid = n.get("id")
                f_indices = n.get("feature_indices", [])
                if not nid or not f_indices:
                    continue
                for f_idx in f_indices:
                    if f_idx not in self.inverted_index:
                        self.inverted_index[f_idx] = []
                    if nid not in self.inverted_index[f_idx]:
                        self.inverted_index[f_idx].append(nid)
                        dirty = True
                        synced += 1
            if dirty:
                self._save()
        return synced


# Khởi tạo 2 Registry riêng biệt: Đối ngoại & Tự thân
external_indexer = FeatureIndexRegistry(FEATURES_FILE, FEATURE_INDEX_FILE)
self_indexer = FeatureIndexRegistry(SELF_FEATURES_FILE, SELF_INDEX_FILE)


def get_indexer(domain: str) -> FeatureIndexRegistry:
    """Trả về Registry tương ứng với domain."""
    if domain == "self":
        return self_indexer
    return external_indexer


# Alias tương thích ngược
indexer = external_indexer
