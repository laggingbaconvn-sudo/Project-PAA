# -*- coding: utf-8 -*-
"""core/tts.py — Backward Compatibility Shim aliasing tier2_domain_logic.engines.tts_engine."""
import importlib
import sys

_impl = importlib.import_module("tier2_domain_logic.engines.tts_engine")
for _k, _v in _impl.__dict__.items():
    if not (_k.startswith("__") and _k.endswith("__")):
        globals()[_k] = _v

def _synthesize_piper(*args, **kwargs):
    saved_fn = _impl._get_piper_voice
    try:
        _impl._get_piper_voice = globals().get("_get_piper_voice", saved_fn)
        return _impl._synthesize_piper(*args, **kwargs)
    finally:
        _impl._get_piper_voice = saved_fn

class _TtsShim(sys.modules[__name__].__class__):
    def __getattr__(self, name):
        return getattr(_impl, name)
    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        setattr(_impl, name, value)

sys.modules[__name__].__class__ = _TtsShim
