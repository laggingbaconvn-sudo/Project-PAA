# -*- coding: utf-8 -*-
"""MemoryModule backward compatibility package."""
import tier2_domain_logic.memory as _impl

vault = _impl.vault
storage = _impl.storage
indexer = _impl.indexer
external_indexer = _impl.external_indexer
self_indexer = _impl.self_indexer
get_indexer = _impl.get_indexer
retriever = _impl.retriever
gatekeeper = _impl.gatekeeper
decay_engine = _impl.decay_engine
graph_optimizer = _impl.graph_optimizer
extract_recall_command = _impl.extract_recall_command
DOMAINS = _impl.DOMAINS
vgfp_engine = _impl.vgfp_engine
VGFPFeatureEngine = _impl.VGFPFeatureEngine
is_vgfp_installed = _impl.is_vgfp_installed
resolve_vgfp_model_path = _impl.resolve_vgfp_model_path

__all__ = _impl.__all__
