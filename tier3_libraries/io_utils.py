# -*- coding: utf-8 -*-
"""
tier3_libraries/io_utils.py — Unified Atomic File I/O Utilities for Project PAA (Tier 3)

Provides robust file reading and writing utilities:
- Safe JSON reading with graceful fallback.
- Atomic JSON writing via temporary file replacement and Windows file lock collision retry.
- Streaming JSONL reader and writer.
- Directory and parent directory safety ensure helpers.
"""

import json
import os
import random
import tempfile
import threading
import time
from typing import Any, Dict, Generator, Iterable, Optional


def ensure_dir(dir_path: str) -> str:
    """Ensure that the given directory exists, creating it if necessary."""
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)
    return dir_path


def ensure_parent_dir(filepath: str) -> str:
    """Ensure that the parent directory of the given filepath exists."""
    parent = os.path.dirname(filepath)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return filepath


def safe_read_json(filepath: str, default: Any = None) -> Any:
    """Safely read and parse a JSON file. Return default if file does not exist or is invalid."""
    if not filepath or not os.path.isfile(filepath):
        return default
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _atomic_replace(
    tmp_path: str,
    filepath: str,
    max_retries: int = 5,
    initial_delay: float = 0.02,
) -> None:
    """
    Safely replace target file with tmp_path using exponential backoff retry
    to handle transient Windows file-lock collisions (PermissionError/OSError).
    """
    delay = initial_delay
    for attempt in range(max_retries):
        try:
            os.replace(tmp_path, filepath)
            return
        except (PermissionError, OSError) as e:
            if attempt == max_retries - 1:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
                raise e
            time.sleep(delay + random.uniform(0.01, 0.03))
            delay *= 2


def atomic_write_json(
    filepath: str,
    data: Any,
    indent: int = 2,
    ensure_ascii: bool = False,
    max_retries: int = 4,
    initial_delay: float = 0.05,
) -> None:
    """
    Atomically write data to a JSON file via a temporary file and os.replace.
    Includes a retry mechanism with exponential backoff and jitter to mitigate
    Windows file lock collisions (e.g. PermissionError during os.replace).
    """
    ensure_parent_dir(filepath)
    parent_dir = os.path.dirname(filepath) or "."
    tmp_path = os.path.join(
        parent_dir,
        f".tmp_{os.path.basename(filepath)}.{os.getpid()}_{threading.get_ident()}_{random.randint(1000, 9999)}"
    )

    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=ensure_ascii, indent=indent)
            f.flush()
            os.fsync(f.fileno())
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise

    _atomic_replace(tmp_path, filepath, max_retries=max_retries, initial_delay=initial_delay)


def read_jsonl(filepath: str) -> Generator[Dict[str, Any], None, None]:
    """Streamingly yield parsed JSON records from a JSONL file."""
    if not filepath or not os.path.isfile(filepath):
        return
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                try:
                    yield json.loads(stripped)
                except json.JSONDecodeError:
                    continue


def write_jsonl(
    filepath: str,
    records: Iterable[Dict[str, Any]],
    mode: str = "w",
    ensure_ascii: bool = False,
) -> int:
    """
    Write or append records to a JSONL file.
    When mode == 'w', uses atomic file replacement.
    Returns the count of records successfully written.
    """
    ensure_parent_dir(filepath)
    count = 0

    if mode == "a":
        with open(filepath, "a", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=ensure_ascii) + "\n")
                count += 1
            f.flush()
        return count

    # Atomic write for 'w' mode
    parent_dir = os.path.dirname(filepath) or "."
    tmp_path = os.path.join(
        parent_dir,
        f".tmp_{os.path.basename(filepath)}.{os.getpid()}_{threading.get_ident()}_{random.randint(1000, 9999)}"
    )
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=ensure_ascii) + "\n")
                count += 1
            f.flush()
            os.fsync(f.fileno())
        _atomic_replace(tmp_path, filepath)
        return count
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def safe_read_text(filepath: str, default: str = "") -> str:
    """Safely read a text file using UTF-8 encoding. Return default if missing or unreadable."""
    if not filepath or not os.path.isfile(filepath):
        return default
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        return default


def safe_write_text(filepath: str, content: str, encoding: str = "utf-8") -> None:
    """Atomically write text content to a file."""
    ensure_parent_dir(filepath)
    parent_dir = os.path.dirname(filepath) or "."
    tmp_path = os.path.join(
        parent_dir,
        f".tmp_{os.path.basename(filepath)}.{os.getpid()}_{threading.get_ident()}_{random.randint(1000, 9999)}"
    )
    try:
        with open(tmp_path, "w", encoding=encoding) as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        _atomic_replace(tmp_path, filepath)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
