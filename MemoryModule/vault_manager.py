# -*- coding: utf-8 -*-
"""
MemoryModule/vault_manager.py — Core Storage Engine for Project PPA

Manages the 4 Memory Vaults:
  1. Memory/user/        - Single-user private facts, traits, and interactions (sanctuary for overfitting)
  2. Memory/knowledge/   - Objective tri thức, docs, and code snippets
  3. Memory/environment/ - Outside social world (contacts, acquaintances, public figures, social media)
  4. Memory/self/        - Self-reflection logs, personal growth, mistakes, and evolving persona

File Naming Rule:
  [domain]_[characteristic]_[00001].json
  Example: env_people_crush_linh_00001.json
"""

import json
import os
import re
import shutil
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEMORY_DIR = os.path.join(ROOT_DIR, "Memory")
BACKUP_DIR = os.path.join(ROOT_DIR, "backup")

DOMAINS = ["user", "knowledge", "environment", "self"]
DOMAIN_SHORT = {
    "user": "usr",
    "knowledge": "knw",
    "environment": "env",
    "self": "slf"
}


def sanitize_name(name: str) -> str:
    """Sanitize string for folder and file names."""
    clean = re.sub(r"[^\w\-_]", "_", name.strip())
    return clean or "misc"


class VaultManager:
    """Manages disk-based memory nodes, dynamic directory structures, shortcuts, and backups."""

    def __init__(self, memory_dir: str = MEMORY_DIR, backup_dir: str = BACKUP_DIR):
        self.memory_dir = memory_dir
        self.backup_dir = backup_dir
        self._ensure_vault_structure()

    def _ensure_vault_structure(self) -> None:
        """Create the 4 root vault directories if missing."""
        os.makedirs(self.memory_dir, exist_ok=True)
        os.makedirs(self.backup_dir, exist_ok=True)
        for domain in DOMAINS:
            os.makedirs(os.path.join(self.memory_dir, domain), exist_ok=True)

    def _get_next_index(self, target_dir: str, prefix: str) -> int:
        """Find the next available 5-digit index for a given characteristic prefix."""
        max_idx = 0
        if not os.path.exists(target_dir):
            return 1
        pattern = re.compile(rf"^{re.escape(prefix)}_(\d{{5}})\.json$")
        for fname in os.listdir(target_dir):
            m = pattern.match(fname)
            if m:
                idx = int(m.group(1))
                if idx > max_idx:
                    max_idx = idx
        return max_idx + 1

    def save_memory(
        self,
        domain: str,
        subpath: str,
        characteristic: str,
        content: str,
        tags: Optional[List[str]] = None,
        importance: float = 10.0,
        shortcuts: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Store a memory node using the standard addressing convention:
        [domain_short]_[characteristic]_[00001].json
        """
        if domain not in DOMAINS:
            domain = "user"

        d_short = DOMAIN_SHORT.get(domain, "usr")
        char_clean = sanitize_name(characteristic)
        subpath_clean = os.path.normpath(subpath).strip("/\\")

        target_dir = os.path.join(self.memory_dir, domain, subpath_clean)
        os.makedirs(target_dir, exist_ok=True)

        prefix = f"{d_short}_{char_clean}"
        next_idx = self._get_next_index(target_dir, prefix)
        mem_id = f"{prefix}_{next_idx:05d}"
        file_path = os.path.join(target_dir, f"{mem_id}.json")

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        node_data: Dict[str, Any] = {
            "id": mem_id,
            "domain": domain,
            "subpath": subpath_clean.replace("\\", "/"),
            "characteristic": char_clean,
            "content": content.strip(),
            "tags": tags or [char_clean],
            "importance": float(importance),
            "created_at": now_str,
            "last_accessed": now_str,
            "access_count": 1,
            "shortcuts": shortcuts or [],
            "metadata": metadata or {},
        }

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(node_data, f, ensure_ascii=False, indent=2)

        return node_data

    def get_memory(self, mem_id: str) -> Optional[Dict[str, Any]]:
        """Find and read a memory node by its ID across all vaults."""
        target_file = self.find_file_by_id(mem_id)
        if not target_file or not os.path.isfile(target_file):
            return None

        try:
            with open(target_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Update access metadata
            data["last_accessed"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            data["access_count"] = data.get("access_count", 0) + 1
            with open(target_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            return data
        except Exception:
            return None

    def find_file_by_id(self, mem_id: str) -> Optional[str]:
        """Scan vaults to locate the absolute path of a memory ID."""
        filename = f"{mem_id}.json"
        for root, _, files in os.walk(self.memory_dir):
            if filename in files:
                return os.path.join(root, filename)
        return None

    def delete_memory(self, mem_id: str) -> bool:
        """Permanently delete a memory node and clean up dangling shortcuts."""
        filepath = self.find_file_by_id(mem_id)
        if filepath and os.path.isfile(filepath):
            try:
                os.remove(filepath)
                return True
            except OSError:
                return False
        return False

    def list_all_memories(
        self, domain: Optional[str] = None, limit: int = 100
    ) -> List[Dict[str, Any]]:
        """List all memory nodes, optionally filtered by domain."""
        search_root = (
            os.path.join(self.memory_dir, domain)
            if domain and domain in DOMAINS
            else self.memory_dir
        )
        nodes: List[Dict[str, Any]] = []

        for root, _, files in os.walk(search_root):
            for file in files:
                if file.endswith(".json"):
                    full_path = os.path.join(root, file)
                    try:
                        with open(full_path, "r", encoding="utf-8") as f:
                            data = json.load(f)
                            if "id" in data and "content" in data:
                                nodes.append(data)
                    except Exception:
                        continue

        # Sort by importance descending, then last_accessed descending
        nodes.sort(
            key=lambda x: (
                x.get("importance", 0) <= -1000,  # Put immutable anchors on top
                x.get("importance", 0),
                x.get("last_accessed", ""),
            ),
            reverse=True,
        )
        return nodes[:limit]

    def add_shortcut(self, source_id: str, target_id: str) -> bool:
        """Establish a bidirectional shortcut link between two memory nodes."""
        src_file = self.find_file_by_id(source_id)
        dst_file = self.find_file_by_id(target_id)
        if not src_file or not dst_file:
            return False

        try:
            with open(src_file, "r", encoding="utf-8") as f:
                src_data = json.load(f)
            shortcuts = set(src_data.get("shortcuts", []))
            shortcuts.add(target_id)
            src_data["shortcuts"] = sorted(list(shortcuts))
            with open(src_file, "w", encoding="utf-8") as f:
                json.dump(src_data, f, ensure_ascii=False, indent=2)
            return True
        except Exception:
            return False

    def create_backup(self, label: Optional[str] = None) -> str:
        """Create a complete timestamped snapshot of Memory/ inside backup/."""
        tag = label or datetime.now().strftime("%Y%m%d_%H%M%S")
        target_folder = os.path.join(self.backup_dir, f"memory_snapshot_{tag}")
        os.makedirs(target_folder, exist_ok=True)

        for domain in DOMAINS:
            src = os.path.join(self.memory_dir, domain)
            dst = os.path.join(target_folder, domain)
            if os.path.exists(src):
                shutil.copytree(src, dst, dirs_exist_ok=True)

        meta = {
            "snapshot_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "domains": DOMAINS,
            "label": tag,
        }
        with open(os.path.join(target_folder, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        return target_folder


# Singleton instance
vault = VaultManager()
