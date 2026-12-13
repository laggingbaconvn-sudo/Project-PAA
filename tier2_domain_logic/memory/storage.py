# -*- coding: utf-8 -*-
"""
MemoryModule/storage.py — Physical Flat File Storage Engine for Project PAA

TẦNG 1: QUẢN LÝ CÁC FILE VẬT LÝ (FILE STORAGE)
Chịu trách nhiệm hoàn toàn về việc đọc, ghi, cập nhật và xóa các node ký ức phẳng
trên ổ cứng, tuyệt đối không lồng ghép cây thư mục sâu gây tốn cluster 4KB.

Cấu trúc:
  Memory/user/               -> usr_00001.json, usr_00002.json ... (phẳng)
  Memory/environment/        -> env_00001.json ... (phẳng)
  Memory/knowledge/          -> knw_00001.json ... (phẳng)
  Memory/self/
      journal/               -> slf_00001.json ... (nhật ký tự vấn)
"""

import json
import os
import re
import shutil
import threading
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from tier3_libraries.io_utils import atomic_write_json, safe_read_json, ensure_dir
from tier3_libraries.text_utils import is_self_concept, validate_self_prefix

# Project root is 3 levels up from tier2_domain_logic/memory/
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MEMORY_DIR = (
    os.path.join(ROOT_DIR, "tier4_storage", "memory")
    if os.path.exists(os.path.join(ROOT_DIR, "tier4_storage", "memory"))
    else os.path.join(ROOT_DIR, "Memory")
)
BACKUP_DIR = (
    os.path.join(ROOT_DIR, "tier4_storage", "data", "backup")
    if os.path.exists(os.path.join(ROOT_DIR, "tier4_storage", "data"))
    else os.path.join(ROOT_DIR, ".backup")
)

DOMAINS = ["user", "environment", "knowledge", "self"]
PREFIX_MAP = {
    "user": "usr",
    "environment": "env",
    "knowledge": "knw",
    "self": "slf",
}
REV_PREFIX_MAP = {v: k for k, v in PREFIX_MAP.items()}


class FlatStorageEngine:
    def __init__(self, memory_dir: str = MEMORY_DIR, backup_dir: str = BACKUP_DIR):
        self.memory_dir = memory_dir
        self.backup_dir = backup_dir
        self._lock = threading.RLock()
        self._counters: Dict[str, int] = {}
        self.on_delete_callback: Optional[Callable[[str], None]] = None
        self._ensure_directories()

    def _atomic_write_json(self, filepath: str, data: Any) -> None:
        """Ghi file JSON an toàn thông qua Tier 3 io_utils atomic_write_json."""
        atomic_write_json(filepath, data, indent=2, ensure_ascii=False)

    def _ensure_directories(self) -> None:
        """Tạo các thư mục phẳng cho 4 domain."""
        os.makedirs(self.memory_dir, exist_ok=True)
        os.makedirs(self.backup_dir, exist_ok=True)

        for d in ["user", "environment", "knowledge"]:
            os.makedirs(os.path.join(self.memory_dir, d), exist_ok=True)

        # Domain self lưu nhật ký tự vấn phẳng trong self/journal
        self_dir = os.path.join(self.memory_dir, "self")
        os.makedirs(self_dir, exist_ok=True)
        os.makedirs(os.path.join(self_dir, "journal"), exist_ok=True)

    def _domain_dir(self, domain: str) -> str:
        """Trả về đường dẫn thư mục phẳng của domain."""
        if domain == "self":
            return os.path.join(self.memory_dir, "self", "journal")
        return os.path.join(self.memory_dir, domain if domain in DOMAINS else "user")

    def _get_next_id(self, domain: str) -> str:
        """Tạo ID tiếp theo theo quy chuẩn phẳng: prefix_00001 (Monotonic counter)."""
        prefix = PREFIX_MAP.get(domain, "usr")
        target_dir = self._domain_dir(domain)

        if prefix not in self._counters:
            pattern = re.compile(rf"^{prefix}_(\d{{5}})\.json$")
            max_idx = 0
            if os.path.exists(target_dir):
                for fname in os.listdir(target_dir):
                    m = pattern.match(fname)
                    if m:
                        idx = int(m.group(1))
                        if idx > max_idx:
                            max_idx = idx
            self._counters[prefix] = max_idx

        self._counters[prefix] += 1
        return f"{prefix}_{self._counters[prefix]:05d}"

    def _sanitize_node_for_storage(self, node_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Enforces Requirement R1: Non-self domain nodes ('user', 'knowledge', 'environment')
        are strictly forbidden from containing any feature/concept starting with 'self.'.
        Any concept starting with 'self.' in feature_vector.concepts, features, or metadata
        is stripped out, and corresponding indices/weights are synchronized.
        """
        domain = str(node_data.get("domain", "")).lower().strip()
        nid = str(node_data.get("id", "")).strip()

        is_self = (domain == "self" or nid.startswith("slf_"))
        if is_self:
            return node_data

        def _is_self_str(s: Any) -> bool:
            return isinstance(s, str) and (s.strip().lower().startswith("self.") or is_self_concept(s))

        def _concept_for_idx(idx: int) -> Optional[str]:
            try:
                try:
                    from tier2_domain_logic.memory.indexer import external_indexer, indexer
                except ImportError:
                    from MemoryModule.indexer import external_indexer, indexer
                reg = external_indexer or indexer
                if reg and hasattr(reg, "get_concept_name"):
                    return reg.get_concept_name(idx)
            except Exception:
                pass
            return None

        # 1. Sanitize feature_vector if present
        fv = node_data.get("feature_vector")
        if isinstance(fv, dict):
            had_concepts = "concepts" in fv
            raw_concepts = fv.get("concepts")
            raw_indices = fv.get("indices")
            raw_weights = fv.get("weights")

            if had_concepts and isinstance(raw_concepts, list):
                new_concepts = []
                new_indices = []
                new_weights = []
                for i, c in enumerate(raw_concepts):
                    if _is_self_str(c):
                        continue
                    idx_val = raw_indices[i] if (isinstance(raw_indices, list) and i < len(raw_indices)) else None
                    if idx_val is not None:
                        c_lookup = _concept_for_idx(idx_val)
                        if _is_self_str(c_lookup):
                            continue
                    new_concepts.append(c)
                    if isinstance(raw_indices, list) and i < len(raw_indices):
                        new_indices.append(raw_indices[i])
                    if isinstance(raw_weights, list) and i < len(raw_weights):
                        new_weights.append(raw_weights[i])
                fv["concepts"] = new_concepts
                if isinstance(raw_indices, list):
                    fv["indices"] = new_indices
                if isinstance(raw_weights, list):
                    fv["weights"] = new_weights
            elif isinstance(raw_indices, list):
                clean_indices = []
                clean_weights = []
                for i, idx_val in enumerate(raw_indices):
                    c_lookup = _concept_for_idx(idx_val)
                    if _is_self_str(c_lookup):
                        continue
                    clean_indices.append(idx_val)
                    if isinstance(raw_weights, list) and i < len(raw_weights):
                        clean_weights.append(raw_weights[i])
                fv["indices"] = clean_indices
                if isinstance(raw_weights, list):
                    fv["weights"] = clean_weights

            node_data["feature_vector"] = fv

        # 2. Sanitize feature_indices
        f_indices = node_data.get("feature_indices", [])
        if isinstance(f_indices, list):
            clean_f_indices = []
            for idx_val in f_indices:
                c_lookup = _concept_for_idx(idx_val)
                if _is_self_str(c_lookup):
                    continue
                clean_f_indices.append(idx_val)
            if isinstance(fv, dict) and "indices" in fv and isinstance(fv["indices"], list):
                clean_f_indices = [idx for idx in clean_f_indices if idx in fv["indices"]]
            node_data["feature_indices"] = clean_f_indices

        # 3. Sanitize top-level features list if present
        if "features" in node_data and isinstance(node_data["features"], list):
            node_data["features"] = [
                f for f in node_data["features"] if not _is_self_str(f)
            ]

        # 4. Sanitize metadata features_raw if present
        meta = node_data.get("metadata")
        if isinstance(meta, dict) and "features_raw" in meta and isinstance(meta["features_raw"], list):
            meta["features_raw"] = [
                f for f in meta["features_raw"] if not _is_self_str(f)
            ]

        return node_data

    def write_node(
        self,
        domain: str,
        content: str,
        feature_indices: List[int],
        importance: float = 10.0,
        links: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        node_id: Optional[str] = None,
        feature_vector: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Ghi một node ký ức phẳng vào ổ cứng (Thread-safe & Atomic)."""
        if domain not in DOMAINS:
            domain = "user"

        with self._lock:
            nid = node_id or self._get_next_id(domain)
            target_dir = self._domain_dir(domain)
            filepath = os.path.join(target_dir, f"{nid}.json")

            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            node_data: Dict[str, Any] = {
                "id": nid,
                "domain": domain,
                "feature_indices": sorted(list(set(feature_indices))),
                "feature_vector": feature_vector or {
                    "indices": sorted(list(set(feature_indices))),
                    "weights": [1.0] * len(set(feature_indices)),
                },
                "content": content.strip(),
                "importance": float(importance),
                "links": sorted(list(set(links or []))),
                "created_at": now_str,
                "last_accessed": now_str,
                "access_count": 1,
                "metadata": metadata or {},
            }

            node_data = self._sanitize_node_for_storage(node_data)
            self._atomic_write_json(filepath, node_data)

        return node_data

    def read_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        """Đọc nội dung một node ký ức bằng ID."""
        filepath = self.find_file(node_id)
        if not filepath or not os.path.isfile(filepath):
            return None

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def update_node(self, node_data: Dict[str, Any]) -> bool:
        """Ghi đè cập nhật lại node dữ liệu (Thread-safe & Atomic)."""
        nid = node_data.get("id")
        if not nid:
            return False
        filepath = self.find_file(nid)
        if not filepath:
            return False

        try:
            with self._lock:
                node_data = self._sanitize_node_for_storage(node_data)
                self._atomic_write_json(filepath, node_data)
            return True
        except Exception:
            return False

    def delete_node(self, node_id: str) -> bool:
        """Xóa vĩnh viễn một node file và kích hoạt callback dọn dẹp chỉ mục (Thread-safe)."""
        with self._lock:
            filepath = self.find_file(node_id)
            if filepath and os.path.isfile(filepath):
                try:
                    os.remove(filepath)
                    if self.on_delete_callback:
                        try:
                            self.on_delete_callback(node_id)
                        except Exception:
                            pass
                    return True
                except OSError:
                    return False
        return False

    def find_file(self, node_id: str) -> Optional[str]:
        """Xác định đường dẫn file tuyệt đối từ ID (O(1) theo prefix)."""
        prefix = node_id.split("_")[0] if "_" in node_id else "usr"
        domain = REV_PREFIX_MAP.get(prefix, "user")
        target_dir = self._domain_dir(domain)
        candidate = os.path.join(target_dir, f"{node_id}.json")
        if os.path.isfile(candidate):
            return candidate

        # Fallback quét toàn bộ nếu ID không chuẩn
        for root, _, files in os.walk(self.memory_dir):
            if f"{node_id}.json" in files:
                return os.path.join(root, f"{node_id}.json")
        return None

    def list_nodes(self, domain: Optional[str] = None) -> List[Dict[str, Any]]:
        """Liệt kê toàn bộ các node, có thể lọc theo domain."""
        search_dirs = [self._domain_dir(domain)] if domain else [
            self._domain_dir(d) for d in DOMAINS
        ]
        results = []
        for sdir in search_dirs:
            if not os.path.exists(sdir):
                continue
            for fname in os.listdir(sdir):
                if fname.endswith(".json"):
                    fpath = os.path.join(sdir, fname)
                    try:
                        with open(fpath, "r", encoding="utf-8") as f:
                            data = json.load(f)
                            if "id" in data and "content" in data:
                                results.append(data)
                    except Exception:
                        continue
        return results

    # --- Backup Snapshot ---

    def create_backup(self, label: Optional[str] = None) -> str:
        """Tạo snapshot toàn bộ Memory/ sang backup/."""
        tag = label or datetime.now().strftime("%Y%m%d_%H%M%S")
        target_folder = os.path.join(self.backup_dir, f"snapshot_{tag}")
        os.makedirs(target_folder, exist_ok=True)

        for d in DOMAINS:
            src = os.path.join(self.memory_dir, d)
            dst = os.path.join(target_folder, d)
            if os.path.exists(src):
                shutil.copytree(src, dst, dirs_exist_ok=True)

        manifest = {
            "snapshot_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "domains": DOMAINS,
            "label": tag,
        }
        with open(os.path.join(target_folder, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        return target_folder

    def batch_write_nodes(self, nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Ghi theo batch nhiều node ký ức (Thread-safe & Atomic),
        áp dụng toàn vẹn quy tắc kiểm tra và cách ly domain (R1).
        """
        written_nodes: List[Dict[str, Any]] = []
        with self._lock:
            for item in nodes:
                if "content" in item and ("domain" in item or "feature_indices" in item):
                    domain = item.get("domain", "user")
                    content = item.get("content", "")
                    f_indices = item.get("feature_indices", [])
                    imp = item.get("importance", 10.0)
                    links = item.get("links")
                    meta = item.get("metadata")
                    nid = item.get("id") or item.get("node_id")
                    fv = item.get("feature_vector")
                    saved = self.write_node(
                        domain=domain,
                        content=content,
                        feature_indices=f_indices,
                        importance=imp,
                        links=links,
                        metadata=meta,
                        node_id=nid,
                        feature_vector=fv,
                    )
                    written_nodes.append(saved)
                elif "id" in item:
                    sanitized = self._sanitize_node_for_storage(dict(item))
                    fpath = self.find_file(sanitized["id"])
                    if not fpath:
                        target_dir = self._domain_dir(sanitized.get("domain", "user"))
                        fpath = os.path.join(target_dir, f"{sanitized['id']}.json")
                    self._atomic_write_json(fpath, sanitized)
                    written_nodes.append(sanitized)
        return written_nodes

    write_nodes_batch = batch_write_nodes
    batch_write = batch_write_nodes

    # Aliases for seamless backward compatibility
    def list_all_memories(self, domain: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        return self.list_nodes(domain=domain)[:limit]

    def delete_memory(self, node_id: str) -> bool:
        return self.delete_node(node_id)

    def get_memory(self, node_id: str) -> Optional[Dict[str, Any]]:
        return self.read_node(node_id)


storage = FlatStorageEngine()

