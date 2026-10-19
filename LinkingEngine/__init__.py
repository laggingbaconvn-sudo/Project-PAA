# -*- coding: utf-8 -*-
"""
LinkingEngine — Independent System Linking Framework for Antigravity Memory Graph

Cung cấp:
- LinkTaker: Bộ khung tự động tìm và chọn Focused node cấp System.
- linktaker: Singleton instance được khởi tạo sẵn, gọi bằng linktaker.take().
"""

from .link_taker import LinkTaker, linktaker

__all__ = ["LinkTaker", "linktaker"]
