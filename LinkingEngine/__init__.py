# -*- coding: utf-8 -*-
"""
LinkingEngine — Independent System Linking Framework for Antigravity Memory Graph

Cung cấp:
- LinkTaker: Bộ khung tự động tìm và chọn Focused node cấp System.
- linktaker: Singleton instance được khởi tạo sẵn (take, link, autolink, findlink, delete).
- LinkingError: Lỗi nghiệp vụ đồ thị liên kết.
"""

from .exceptions import (
    LinkingError,
    RequiredFocusedNodeError,
    CrossDomainUsurpationError,
    NodeNotFoundError,
    StorageLinkingError,
)
from .link_taker import LinkTaker, linktaker

__all__ = [
    "LinkTaker",
    "linktaker",
    "LinkingError",
    "RequiredFocusedNodeError",
    "CrossDomainUsurpationError",
    "NodeNotFoundError",
    "StorageLinkingError",
]
