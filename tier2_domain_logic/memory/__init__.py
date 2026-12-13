# -*- coding: utf-8 -*-
"""
MemoryModule — Autonomous Neuromorphic Memory Engine for Project PAA

Kiến trúc 3 Tầng phân tách rõ ràng:
  - storage: Tầng 1 - Quản lý File Vật Lý Phẳng (usr_XXXXX.json, knw_XXXXX.json...)
  - indexer: Tầng 2 - Nhận Diện File, Từ Điển 1D Toàn Cục & Inverted Index 2 Chiều (External & Self)
  - retriever: Tầng 3 - Lấy File, Maximum Feature Coverage & Phòng Chờ active_context.json

Module Hỗ Trợ:
  - gatekeeper: Đầu Não Điều Hành, Chronos Sensor, Softmax (n + 1) & Model AI Qwen 0.5B
  - decay_engine: Vòng Lặp Lãng Quên Ebbinghaus (5 phút)
  - graph_optimizer: Thuật Toán CP Dijkstra Tối Ưu Đồ Thị 4 Pha
"""

import atexit
from .decay_engine import decay_engine
from .gatekeeper import extract_recall_command, gatekeeper
from .graph_optimizer import graph_optimizer
from .indexer import external_indexer, get_indexer, indexer, self_indexer
from .retriever import retriever
from .storage import DOMAINS, storage
from .vgfp import (
    VGFPFeatureEngine,
    is_vgfp_installed,
    resolve_vgfp_model_path,
    vgfp_engine,
)


# Kích hoạt tối ưu đồ thị khi có node bị phân rã/xóa
def _on_decay_cleanup(purged_count: int):
    if purged_count > 0:
        graph_optimizer.run_all_4_phases()


decay_engine.on_cleanup_callback = _on_decay_cleanup


# Kích hoạt rút ID khỏi Inverted Index khi bất kỳ node nào bị xóa thủ công qua storage
def _on_node_deleted(node_id: str):
    if node_id.startswith("slf_"):
        self_indexer.unregister_node(node_id)
    else:
        external_indexer.unregister_node(node_id)


storage.on_delete_callback = _on_node_deleted

# Tự động đồng bộ các file trên đĩa vào Inverted Index khi khởi động (Self-Healing)
external_indexer.sync_storage_to_index(storage)
self_indexer.sync_storage_to_index(storage, domain="self")

# Tự động dọn dẹp tiến trình CPU SLM của Gatekeeper khi tắt ứng dụng
atexit.register(gatekeeper.stop_engine)

# Backward compatibility alias
vault = storage

__all__ = [
    "storage",
    "indexer",
    "external_indexer",
    "self_indexer",
    "get_indexer",
    "retriever",
    "gatekeeper",
    "extract_recall_command",
    "decay_engine",
    "graph_optimizer",
    "vault",
    "DOMAINS",
    "vgfp_engine",
    "VGFPFeatureEngine",
    "is_vgfp_installed",
    "resolve_vgfp_model_path",
]
