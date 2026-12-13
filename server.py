# -*- coding: utf-8 -*-
"""
server.py — Root thin delegator forwarding to Tier 1 Server Orchestrator.
Maintains 100% backward compatibility for run.bat and existing test suites.
"""
import importlib
import sys

_so = importlib.import_module("tier1_orchestrators.server_orchestrator")

# Re-export all attributes (including leading underscore internals) from server_orchestrator
for _k, _v in _so.__dict__.items():
    if not (_k.startswith("__") and _k.endswith("__")):
        globals()[_k] = _v

class _ServerShim(sys.modules[__name__].__class__):
    def __getattr__(self, name):
        return getattr(_so, name)
    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        setattr(_so, name, value)

sys.modules[__name__].__class__ = _ServerShim

from tier1_orchestrators.server_orchestrator import main

if __name__ == "__main__":
    main()
