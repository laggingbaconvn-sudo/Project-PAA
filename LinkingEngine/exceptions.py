# -*- coding: utf-8 -*-
"""
LinkingEngine / exceptions.py — Hệ thống biệt lệ (Exceptions) cho LinkingEngine

Tập trung toàn bộ Exception của LinkingEngine vào một file riêng biệt,
chuẩn hóa các mã lỗi và thông điệp nghiệp vụ.
"""


class LinkingError(Exception):
    """Lỗi nghiệp vụ cơ sở phát sinh từ LinkingEngine."""
    pass


class RequiredFocusedNodeError(LinkingError):
    """Ném ra khi một thao tác (như autolink) bắt buộc phải thực thi trên Focused Node."""
    pass


class CrossDomainUsurpationError(LinkingError):
    """Ném ra khi một Branch cố tình đảo chính lật đổ Focused Node của Domain khác."""
    pass


class NodeNotFoundError(LinkingError):
    """Ném ra khi node yêu cầu không tồn tại trong candidate_pool hoặc storage."""
    pass


class StorageLinkingError(LinkingError):
    """Ném ra khi gặp sự cố đọc/ghi dữ liệu liên kết từ storage."""
    pass


__all__ = [
    "LinkingError",
    "RequiredFocusedNodeError",
    "CrossDomainUsurpationError",
    "NodeNotFoundError",
    "StorageLinkingError",
]
