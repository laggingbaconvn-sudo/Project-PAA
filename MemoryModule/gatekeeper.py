# -*- coding: utf-8 -*-
"""MemoryModule/gatekeeper.py backward compatibility shim."""
import importlib
import sys

_impl = importlib.import_module("tier2_domain_logic.memory.gatekeeper")
for _k, _v in _impl.__dict__.items():
    if not (_k.startswith("__") and _k.endswith("__")):
        globals()[_k] = _v

class _GatekeeperShim(sys.modules[__name__].__class__):
    def __getattr__(self, name):
        return getattr(_impl, name)
    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        setattr(_impl, name, value)

sys.modules[__name__].__class__ = _GatekeeperShim
