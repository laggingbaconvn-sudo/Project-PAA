# -*- coding: utf-8 -*-
"""
MemoryModule/indexer.py — Unified Concept Registry & Deduplication Engine for Project PAA

TẦNG 2: KIẾN TRÚC NHẬN DIỆN FILE & TỪ ĐIỂN 2 CHIỀU (SHARED INDEXING & REGISTRY)
Tách rời hoàn toàn khỏi nội dung văn bản.
Chịu trách nhiệm:
  1. features.json: Vector 1D lưu tên các khái niệm tiếng Anh chuẩn hóa dùng chung toàn bộ các domain (user, knowledge, environment, self).
     - Tiền tố đặc quyền 5 ký tự 'self.': Chỉ các node thuộc domain 'self' (slf_*) mới được phép đăng ký/sở hữu feature 'self.*'.
     - Các domain đối ngoại (user, knowledge, environment) tuyệt đối bị từ chối/loại bỏ nếu cố tình sử dụng concept 'self.*'.
     - Cơ chế quét toàn mảng kiểm tra tương đồng (Fuzzy/Semantic match) bảo toàn ranh giới domain privilege.
  2. feature_index.json: Inverted Index thống nhất ánh xạ { feature_idx -> [node_ids] }.
  3. Deduplication Check: Tìm kiếm kiểm tra trùng lặp siêu tốc qua tập feature con.
  4. Đảm bảo tính tương thích ngược hoàn hảo cho external_indexer, self_indexer, get_indexer(domain).
"""

import json
import math
import os
import re
import threading
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from tier3_libraries.io_utils import atomic_write_json, safe_read_json, ensure_dir
from tier3_libraries.text_utils import (
    normalize_concept as _t3_normalize_concept,
    validate_self_prefix as _t3_validate_self_prefix,
    is_self_concept as _t3_is_self_concept,
)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INDEX_DIR = (
    os.path.join(ROOT_DIR, "tier4_storage", "data")
    if os.path.exists(os.path.join(ROOT_DIR, "tier4_storage", "data"))
    else os.path.join(ROOT_DIR, "data")
)
FEATURES_FILE = os.path.join(INDEX_DIR, "features.json")
FEATURE_INDEX_FILE = os.path.join(INDEX_DIR, "feature_index.json")
ALIASES_FILE = os.path.join(INDEX_DIR, "aliases.json")

# Legacy file paths preserved for backward reference
SELF_FEATURES_FILE = os.path.join(INDEX_DIR, "self_features.json")
SELF_INDEX_FILE = os.path.join(INDEX_DIR, "self_feature_index.json")

SELF_PREFIX = "self."


def normalize_concept(name: str) -> str:
    """Chuẩn hóa tên concept thành lowercase dot-notation (Tier 3 text_utils)."""
    return _t3_normalize_concept(name)


def is_self_concept(concept_name: str) -> bool:
    """Kiểm tra tên concept có mang tiền tố đặc quyền 5 ký tự 'self.' hay không (Tier 3 text_utils)."""
    return _t3_is_self_concept(concept_name)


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
    def __init__(
        self,
        features_path: str = FEATURES_FILE,
        index_path: str = FEATURE_INDEX_FILE,
        aliases_path: Optional[str] = None,
        domain: Optional[str] = None,
        master: Optional["FeatureIndexRegistry"] = None,
    ):
        self._domain = domain  # "external", "self", or None (standalone)
        self._master = master

        self._direct_features_path = features_path
        self._direct_index_path = index_path
        self._direct_aliases_path = aliases_path or features_path.replace("features.json", "aliases.json")
        self._direct_lock = threading.Lock()

        # In-memory caches for O(1) performance
        self._direct_vocab: List[str] = []                     # idx -> concept name
        self._direct_concept_to_idx: Dict[str, int] = {}       # concept name -> idx
        self._direct_aliases: Dict[str, int] = {}              # alias concept -> canonical idx
        self._direct_inverted_index: Dict[int, List[str]] = {} # idx -> [node_ids]

        if self._master is None:
            os.makedirs(os.path.dirname(self._direct_features_path), exist_ok=True)
            self._load()

    # --- Property Delegation for Shared Master State ---

    @property
    def domain(self) -> Optional[str]:
        return self._domain

    @domain.setter
    def domain(self, val: Optional[str]) -> None:
        self._domain = val

    @property
    def features_path(self) -> str:
        return self._master.features_path if self._master is not None else self._direct_features_path

    @features_path.setter
    def features_path(self, val: str) -> None:
        if self._master is not None:
            self._master.features_path = val
        else:
            self._direct_features_path = val

    @property
    def index_path(self) -> str:
        return self._master.index_path if self._master is not None else self._direct_index_path

    @index_path.setter
    def index_path(self, val: str) -> None:
        if self._master is not None:
            self._master.index_path = val
        else:
            self._direct_index_path = val

    @property
    def aliases_path(self) -> str:
        return self._master.aliases_path if self._master is not None else self._direct_aliases_path

    @aliases_path.setter
    def aliases_path(self, val: str) -> None:
        if self._master is not None:
            self._master.aliases_path = val
        else:
            self._direct_aliases_path = val

    @property
    def _lock(self) -> threading.Lock:
        return self._master._lock if self._master is not None else self._direct_lock

    @_lock.setter
    def _lock(self, val: threading.Lock) -> None:
        if self._master is not None:
            self._master._lock = val
        else:
            self._direct_lock = val

    @property
    def vocab(self) -> List[str]:
        return self._master.vocab if self._master is not None else self._direct_vocab

    @vocab.setter
    def vocab(self, val: List[str]) -> None:
        if self._master is not None:
            self._master._direct_vocab = list(val)
        else:
            self._direct_vocab = list(val)

    @property
    def aliases(self) -> Dict[str, int]:
        return self._master.aliases if self._master is not None else self._direct_aliases

    @aliases.setter
    def aliases(self, val: Dict[str, int]) -> None:
        if self._master is not None:
            self._master._direct_aliases = dict(val)
        else:
            self._direct_aliases = dict(val)

    @property
    def inverted_index(self) -> Dict[int, List[str]]:
        return self._master.inverted_index if self._master is not None else self._direct_inverted_index

    @inverted_index.setter
    def inverted_index(self, val: Dict[int, List[str]]) -> None:
        if self._master is not None:
            self._master._direct_inverted_index = {int(k): v for k, v in val.items()}
        else:
            self._direct_inverted_index = {int(k): v for k, v in val.items()}

    @property
    def concept_to_idx(self) -> Dict[str, int]:
        target = self._master._direct_concept_to_idx if self._master is not None else self._direct_concept_to_idx
        if self._domain == "external":
            # Domain external không được phép nhìn thấy hoặc map concept 'self.'
            return {k: v for k, v in target.items() if not is_self_concept(k)}
        return target

    @concept_to_idx.setter
    def concept_to_idx(self, val: Dict[str, int]) -> None:
        target = self._master._direct_concept_to_idx if self._master is not None else self._direct_concept_to_idx
        target.clear()
        target.update(val)

    def _load(self) -> None:
        """Nạp từ điển, alias map và inverted index từ đĩa vào RAM."""
        # 1. Load 1D Vocabulary
        if os.path.isfile(self.features_path):
            try:
                with open(self.features_path, "r", encoding="utf-8") as f:
                    self._direct_vocab = json.load(f)
                    self._direct_concept_to_idx = {c: i for i, c in enumerate(self._direct_vocab)}
            except Exception:
                self._direct_vocab, self._direct_concept_to_idx = [], {}
        else:
            self._direct_vocab, self._direct_concept_to_idx = [], {}

        # 2. Tự động hợp nhất các concept từ self_features.json cũ (nếu có và chưa được import)
        if os.path.isfile(SELF_FEATURES_FILE):
            try:
                with open(SELF_FEATURES_FILE, "r", encoding="utf-8") as f:
                    legacy_self = json.load(f)
                dirty_legacy = False
                for c in legacy_self:
                    norm = normalize_concept(c)
                    if norm not in self._direct_concept_to_idx:
                        new_idx = len(self._direct_vocab)
                        self._direct_vocab.append(norm)
                        self._direct_concept_to_idx[norm] = new_idx
                        dirty_legacy = True
                if dirty_legacy:
                    self._save()
            except Exception:
                pass

        # 3. Load Persistent Aliases
        if os.path.isfile(self.aliases_path):
            try:
                with open(self.aliases_path, "r", encoding="utf-8") as f:
                    self._direct_aliases = json.load(f)
                    self._direct_concept_to_idx.update(self._direct_aliases)
            except Exception:
                self._direct_aliases = {}
        else:
            self._direct_aliases = {}

        # 4. Load Inverted Index
        if os.path.isfile(self.index_path):
            try:
                with open(self.index_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                    self._direct_inverted_index = {int(k): v for k, v in raw.items()}
            except Exception:
                self._direct_inverted_index = {}
        else:
            self._direct_inverted_index = {}

    def _atomic_write_json(self, filepath: str, data: Any) -> None:
        """Ghi file JSON an toàn qua Tier 3 io_utils atomic_write_json."""
        atomic_write_json(filepath, data, indent=2, ensure_ascii=False)

    def _save(self) -> None:
        """Ghi từ điển, alias map và inverted index ra đĩa (Atomic)."""
        if self._master is not None:
            self._master._save()
            return
        self._atomic_write_json(self.features_path, self.vocab)
        self._atomic_write_json(self.index_path, {str(k): v for k, v in self.inverted_index.items()})
        if self.aliases:
            self._atomic_write_json(self.aliases_path, self.aliases)

    # --- Feature Domain Privilege Helpers ---

    @staticmethod
    def is_self_concept(concept_name: str) -> bool:
        return is_self_concept(concept_name)

    def is_self_feature(self, idx: int) -> bool:
        """Kiểm tra một feature index có mang tiền tố đặc quyền 'self.' hay không."""
        name = self.get_concept_name(idx)
        return bool(name and is_self_concept(name))

    def filter_external_features(self, feature_indices: Sequence[int]) -> List[int]:
        """Lọc bỏ toàn bộ feature mang tiền tố 'self.', chỉ giữ lại feature non-self."""
        return [idx for idx in feature_indices if not self.is_self_feature(idx)]

    def filter_self_features(self, feature_indices: Sequence[int]) -> List[int]:
        """Chỉ giữ lại các feature mang tiền tố 'self.'."""
        return [idx for idx in feature_indices if self.is_self_feature(idx)]

    def find_similar_concept(self, candidate_name: str, domain: Optional[str] = None) -> Optional[int]:
        """
        Duyệt qua mảng đặc trưng một lượt xem có đặc trưng nào tương đồng không
        trước khi lưu đặc trưng mới (tránh trùng lặp concept phân mảnh).
        Bảo toàn ranh giới đặc quyền:
        - Domain ngoài tuyệt đối không được map hoặc resolve concept 'self.'.
        - Không bao giờ so khớp chéo giữa concept 'self.*' và concept non-'self.*'.
        """
        cand_norm = normalize_concept(candidate_name)
        cand_is_self = is_self_concept(cand_norm)

        eff_domain = domain or self._domain
        is_self_caller = (eff_domain == "self")

        if cand_is_self and not is_self_caller:
            return None

        # Kiểm tra trực tiếp trong dict concept_to_idx
        raw_map = self._master._direct_concept_to_idx if self._master is not None else self._direct_concept_to_idx
        if cand_norm in raw_map:
            idx = raw_map[cand_norm]
            if cand_is_self and not is_self_caller:
                return None
            return idx

        cand_tokens = _concept_tokens(cand_norm)
        if not cand_tokens:
            return None

        best_idx = None
        best_sim = 0.0

        for idx, ex_name in enumerate(self.vocab):
            ex_norm = normalize_concept(ex_name)
            ex_is_self = is_self_concept(ex_norm)

            # Bar cross-privilege semantic matching
            if cand_is_self != ex_is_self:
                continue

            if not is_self_caller and ex_is_self:
                continue

            if ex_norm == cand_norm:
                return idx

            ex_tokens = _concept_tokens(ex_norm)
            if not ex_tokens:
                continue

            inter = len(cand_tokens & ex_tokens)
            union = len(cand_tokens | ex_tokens)
            sim = inter / union if union > 0 else 0.0

            cand_parts = cand_norm.split(".")
            ex_parts = ex_norm.split(".")
            if len(cand_parts) >= 2 and len(ex_parts) >= 2:
                if cand_parts[:-1] == ex_parts[:-1]:
                    last_cand = _stem_word(cand_parts[-1])
                    last_ex = _stem_word(ex_parts[-1])
                    if last_cand == last_ex or last_cand in last_ex or last_ex in last_cand:
                        sim = 0.95

            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        if best_sim >= 0.7 and best_idx is not None:
            return best_idx

        return None

    def get_or_create_indices(self, concept_names: List[str], domain: Optional[str] = None) -> List[int]:
        """
        Chuyển danh sách tên khái niệm (string) thành danh sách chỉ số (int).
        Đặc quyền tiền tố 5 ký tự 'self.':
        - Nếu domain != 'self' (hoặc registry là external):
          Bất kỳ concept nào bắt đầu bằng 'self.' đều bị TỪ CHỐI / LỌC BỎ.
        - Nếu domain == 'self':
          Được phép đăng ký và sở hữu cả concept 'self.*' lẫn concept bên ngoài.
        """
        eff_domain = domain or self._domain
        is_self = (eff_domain == "self")

        indices: List[int] = []
        dirty = False

        raw_map = self._master._direct_concept_to_idx if self._master is not None else self._direct_concept_to_idx

        with self._lock:
            for name in concept_names:
                if not name:
                    continue
                norm = normalize_concept(name)
                cand_is_self = is_self_concept(norm)

                # Từ chối / loại trừ nếu domain ngoài cố tình tạo/lấy feature 'self.'
                if cand_is_self and not is_self:
                    continue

                # 1. Kiểm tra trực tiếp trong cache
                if norm in raw_map:
                    indices.append(raw_map[norm])
                    continue

                # 2. Duyệt qua mảng đặc trưng tìm đặc trưng tương đồng
                similar_idx = self.find_similar_concept(norm, domain=eff_domain)
                if similar_idx is not None:
                    raw_map[norm] = similar_idx
                    self.aliases[norm] = similar_idx
                    indices.append(similar_idx)
                    dirty = True
                    continue

                # 3. Chưa có đặc trưng nào tương đồng -> Thêm mới vào cuối mảng chung
                new_idx = len(self.vocab)
                self.vocab.append(norm)
                raw_map[norm] = new_idx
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

    def register_node(
        self,
        node_or_id: Union[str, Dict[str, Any]],
        feature_indices: Optional[List[int]] = None,
        domain: Optional[str] = None,
    ) -> None:
        """
        Đăng ký ID file vào các nhánh của Inverted Index.
        Hỗ trợ cả 2 signature:
          - register_node(node_id: str, feature_indices: List[int])
          - register_node(node_dict: Dict[str, Any])
        Ranh giới đặc quyền:
        - Node thuộc domain ngoài (usr_, knw_, env_ hoặc domain != 'self'):
          Tuyệt đối loại bỏ mọi feature index mang tiền tố 'self.'.
        - Node thuộc domain 'self' (slf_* hoặc domain == 'self'):
          Được phép đăng ký toàn bộ feature.
        """
        if isinstance(node_or_id, dict):
            node_id = str(node_or_id.get("id", ""))
            node_domain = domain or node_or_id.get("domain")
            indices = list(feature_indices if feature_indices is not None else node_or_id.get("feature_indices", []))
        else:
            node_id = str(node_or_id)
            node_domain = domain
            indices = list(feature_indices or [])

        if not node_domain:
            if node_id.startswith("slf_"):
                node_domain = "self"
            elif self._domain:
                node_domain = self._domain
            else:
                node_domain = "user"

        is_self = (node_domain == "self" or node_id.startswith("slf_"))

        # Nếu là external node, lọc sạch toàn bộ feature index mang tiền tố 'self.'
        if not is_self:
            indices = [f_idx for f_idx in indices if not self.is_self_feature(f_idx)]
            if isinstance(node_or_id, dict):
                node_or_id["feature_indices"] = indices
                fv = node_or_id.get("feature_vector")
                if isinstance(fv, dict):
                    c_list = fv.get("concepts", [])
                    i_list = fv.get("indices", [])
                    w_list = fv.get("weights", [])
                    clean_c, clean_i, clean_w = [], [], []
                    for idx_pos, c_name in enumerate(c_list):
                        if not is_self_concept(str(c_name)):
                            clean_c.append(c_name)
                            if idx_pos < len(i_list):
                                clean_i.append(i_list[idx_pos])
                            if idx_pos < len(w_list):
                                clean_w.append(w_list[idx_pos])
                    fv["concepts"] = clean_c
                    fv["indices"] = clean_i
                    fv["weights"] = clean_w

        with self._lock:
            dirty = False
            for f_idx in indices:
                if f_idx not in self.inverted_index:
                    self.inverted_index[f_idx] = []
                if node_id not in self.inverted_index[f_idx]:
                    self.inverted_index[f_idx].append(node_id)
                    dirty = True

            # Đảm bảo external node không tồn tại trong inverted index của bất kỳ self. feature nào
            if not is_self:
                for f_idx, nids in list(self.inverted_index.items()):
                    if self.is_self_feature(f_idx) and node_id in nids:
                        nids.remove(node_id)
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

    def get_candidates_for_features(
        self,
        feature_indices: List[int],
        domain: Optional[str] = None,
    ) -> List[str]:
        """
        Lấy toàn bộ các node ID có dính ít nhất 1 đặc trưng trong truy vấn ($O(K)$).
        Ranh giới truy vấn:
        - Nếu truy vấn từ domain ngoài:
          + Lọc bỏ toàn bộ feature index mang tiền tố 'self.' khỏi truy vấn.
          + Không bao giờ trả về các node ID thuộc domain self ('slf_*').
        - Nếu truy vấn từ domain 'self':
          + Cho phép truy vấn đầy đủ.
        """
        eff_domain = domain or self._domain
        is_self = (eff_domain == "self")

        valid_indices = feature_indices
        if not is_self:
            valid_indices = [idx for idx in feature_indices if not self.is_self_feature(idx)]

        candidates: Set[str] = set()
        with self._lock:
            for f_idx in valid_indices:
                if f_idx in self.inverted_index:
                    for nid in self.inverted_index[f_idx]:
                        if not is_self and str(nid).startswith("slf_"):
                            continue
                        candidates.add(nid)
        return list(candidates)

    def check_duplicate(
        self,
        new_indices: List[int],
        new_content: str,
        from_storage_reader,
        domain: Optional[str] = None,
    ) -> Optional[str]:
        """
        Kiểm tra trùng lặp siêu tốc:
        Chỉ lôi các node có cùng tập feature con ra so sánh.
        """
        eff_domain = domain or self._domain
        is_self = (eff_domain == "self")

        valid_indices = new_indices
        if not is_self:
            valid_indices = [idx for idx in new_indices if not self.is_self_feature(idx)]

        if not valid_indices:
            return None

        candidates = self.get_candidates_for_features(valid_indices, domain=eff_domain)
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
            shared_feats = len(set(valid_indices) & c_indices)
            if shared_feats > 0:
                c_content = cnode.get("content", "").lower()
                c_words = set(re.findall(r"\w+", c_content))
                if c_words:
                    intersection = len(new_words & c_words)
                    union = len(new_words | c_words)
                    similarity = intersection / union if union > 0 else 0.0

                    has_specific_shared_feat = False
                    for sf_idx in (set(valid_indices) & c_indices):
                        feat_name = self.get_concept_name(sf_idx) or ""
                        if feat_name.count(".") >= 2 or (feat_name.count(".") >= 1 and "dislike" in feat_name):
                            has_specific_shared_feat = True
                            break

                    if similarity >= 0.50 or (set(valid_indices) == c_indices and similarity >= 0.35) or (has_specific_shared_feat and similarity >= 0.25):
                        return cid

        return None

    def sync_storage_to_index(self, storage_instance, domain: Optional[str] = None) -> int:
        """
        Đồng bộ tự phục hồi (Self-Healing Sync):
        Quét các file JSON trên đĩa để đảm bảo toàn bộ node có mặt trong Inverted Index.
        Tự động lọc bỏ các feature 'self.' trên các node không thuộc domain 'self'.
        """
        nodes = storage_instance.list_nodes(domain=domain)
        synced = 0
        with self._lock:
            dirty = False
            for n in nodes:
                nid = n.get("id")
                n_domain = n.get("domain", "")
                is_self = (n_domain == "self" or str(nid).startswith("slf_"))

                f_indices = n.get("feature_indices", [])
                if not nid or not f_indices:
                    continue

                for f_idx in f_indices:
                    # Bỏ qua nếu node external dính feature self.
                    if not is_self and self.is_self_feature(f_idx):
                        continue

                    if f_idx not in self.inverted_index:
                        self.inverted_index[f_idx] = []
                    if nid not in self.inverted_index[f_idx]:
                        self.inverted_index[f_idx].append(nid)
                        dirty = True
                        synced += 1
            if dirty:
                self._save()
        return synced


# Khởi tạo shared dictionary: external_indexer là master, self_indexer là delegate domain "self"
external_indexer = FeatureIndexRegistry(FEATURES_FILE, FEATURE_INDEX_FILE, domain="external")
self_indexer = FeatureIndexRegistry(FEATURES_FILE, FEATURE_INDEX_FILE, domain="self", master=external_indexer)


def get_indexer(domain: str) -> FeatureIndexRegistry:
    """Trả về Registry tương ứng với domain."""
    if domain == "self":
        return self_indexer
    return external_indexer


# Alias tương thích ngược
indexer = external_indexer


# Module-level helper functions for LinkingEngine & StorageEngine integration
def is_self_feature(idx: int) -> bool:
    """Kiểm tra feature index có mang tiền tố 'self.' hay không."""
    return external_indexer.is_self_feature(idx)


def filter_external_features(feature_indices: Sequence[int]) -> List[int]:
    """Lọc bỏ toàn bộ feature mang tiền tố 'self.'."""
    return external_indexer.filter_external_features(feature_indices)


def filter_self_features(feature_indices: Sequence[int]) -> List[int]:
    """Chỉ giữ lại feature mang tiền tố 'self.'."""
    return external_indexer.filter_self_features(feature_indices)
