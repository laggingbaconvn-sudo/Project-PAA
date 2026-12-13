# -*- coding: utf-8 -*-
"""
cli.py — Root thin delegator forwarding to Tier 1 CLI Orchestrator.
Maintains 100% backward compatibility for paa.cmd, run.bat, and existing test suites.
"""
import importlib
import sys

_co = importlib.import_module("tier1_orchestrators.cli_orchestrator")

# Re-export all attributes (including leading underscore internals) from cli_orchestrator
for _k, _v in _co.__dict__.items():
    if not (_k.startswith("__") and _k.endswith("__")):
        globals()[_k] = _v

class _CliShim(sys.modules[__name__].__class__):
    def __getattr__(self, name):
        return getattr(_co, name)
    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        setattr(_co, name, value)

sys.modules[__name__].__class__ = _CliShim

from tier1_orchestrators.cli_orchestrator import main

if __name__ == "__main__":
    main()
