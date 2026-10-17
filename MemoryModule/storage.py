# -*- coding: utf-8 -*-
"""
MemoryModule/storage.py — Physical Flat File Storage Engine for Project PPA

TẦNG 1: QUẢN LÝ CÁC FILE VẬT LÝ (FILE STORAGE)
Chịu trách nhiệm hoàn toàn về việc đọc, ghi, cập nhật và xóa các node ký ức phẳng
trên ổ cứng, tuyệt đối không lồng ghép cây thư mục sâu gây tốn cluster 4KB.

Cấu trúc:
  Memory/user/               -> usr_00001.json, usr_00002.json ... (phẳng)
  Memory/environment/        -> env_00001.json ... (phẳng)
  Memory/knowledge/          -> knw_00001.json ... (phẳng)
  Memory/self/
      character_state.json   -> Trạng thái cảm xúc 8-trục hiện thời
      journal/               -> slf_00001.json ... (nhật ký tự vấn)
"""

import json
import os
import re
import shutil
import threading
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEMORY_DIR = os.path.join(ROOT_DIR, "Memory")
BACKUP_DIR = os.path.join(ROOT_DIR, "backup")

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
        self._lock = threading.Lock()
        self._counters: Dict[str, int] = {}
        self.on_delete_callback: Optional[Callable[[str], None]] = None
        self._ensure_directories()

    def _atomic_write_json(self, filepath: str, data: Any) -> None:
        """Ghi file JSON an toàn thông qua file tạm để tránh race condition đọc file rỗng."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        tmp_path = f"{filepath}.tmp.{os.getpid()}_{threading.get_ident()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, filepath)

    def _ensure_directories(self) -> None:
        """Tạo các thư mục phẳng cho 4 domain."""
        os.makedirs(self.memory_dir, exist_ok=True)
        os.makedirs(self.backup_dir, exist_ok=True)

        for d in ["user", "environment", "knowledge"]:
            os.makedirs(os.path.join(self.memory_dir, d), exist_ok=True)

        # Domain self có 2 phân khu rõ ràng: character_state và journal
        self_dir = os.path.join(self.memory_dir, "self")
        os.makedirs(self_dir, exist_ok=True)
        os.makedirs(os.path.join(self_dir, "journal"), exist_ok=True)

        # Khởi tạo character_state nếu chưa có
        state_file = os.path.join(self_dir, "character_state.json")
        if not os.path.isfile(state_file):
            default_state = {
                "axes": {
                    "V": 0.0, "T": 0.0, "C": 0.0, "D": 0.0,
                    "Ts": 0.0, "P": 0.0, "En": 0.0, "G": 0.0
                },
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            with open(state_file, "w", encoding="utf-8") as f:
                json.dump(default_state, f, ensure_ascii=False, indent=2)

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
                if fname.endswith(".json") and not fname.startswith("character_state"):
                    fpath = os.path.join(sdir, fname)
                    try:
                        with open(fpath, "r", encoding="utf-8") as f:
                            data = json.load(f)
                            if "id" in data and "content" in data:
                                results.append(data)
                    except Exception:
                        continue
        return results

    # --- Character State (Cảm xúc 8 trục) ---

    def read_character_state(self) -> Dict[str, Any]:
        """Đọc thẻ trạng thái cảm xúc của bot từ self/character_state.json."""
        state_file = os.path.join(self.memory_dir, "self", "character_state.json")
        try:
            with open(state_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {"axes": {}, "updated_at": ""}

    def update_character_state(self, axes: Dict[str, float]) -> None:
        """Cập nhật trạng thái cảm xúc 8-trục."""
        state_file = os.path.join(self.memory_dir, "self", "character_state.json")
        data = {
            "axes": axes,
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        self._atomic_write_json(state_file, data)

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

    # Aliases for seamless backward compatibility
    def list_all_memories(self, domain: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        return self.list_nodes(domain=domain)[:limit]

    def delete_memory(self, node_id: str) -> bool:
        return self.delete_node(node_id)

    def get_memory(self, node_id: str) -> Optional[Dict[str, Any]]:
        return self.read_node(node_id)


storage = FlatStorageEngine()

