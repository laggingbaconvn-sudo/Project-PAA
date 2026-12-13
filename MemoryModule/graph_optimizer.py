# -*- coding: utf-8 -*-
"""MemoryModule/graph_optimizer.py backward compatibility shim."""
import importlib
import sys

_impl = importlib.import_module("tier2_domain_logic.memory.graph_optimizer")
for _k, _v in _impl.__dict__.items():
    if not (_k.startswith("__") and _k.endswith("__")):
        globals()[_k] = _v

class _GraphOptimizerShim(sys.modules[__name__].__class__):
    def __getattr__(self, name):
        return getattr(_impl, name)
    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        setattr(_impl, name, value)

sys.modules[__name__].__class__ = _GraphOptimizerShim
