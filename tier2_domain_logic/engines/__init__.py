# -*- coding: utf-8 -*-
"""
tier2_domain_logic.engines — AI & Multimodal Engines for Project PAA (Tier 2)

Exports:
- api_engine: CloudAPIEngine, PROVIDER_CONFIGS
- browser_channel: browser_channel, TrustedClock, extract_search_command
- engine: Engine, free_port
- engine_manager: EngineManager, is_chat_model_file, is_chat_dir
- key_manager: load_api_keys, get_api_key, save_api_key, delete_api_key, get_masked_keys, mask_key, SUPPORTED_PROVIDERS, DEFAULT_MODELS, PROVIDER_AVAILABLE_MODELS
- outputs: Personality folder manager and [CHARACTER] prompt injector
- tts_engine: Text-to-speech synthesis engine
"""

from .api_engine import CloudAPIEngine, PROVIDER_CONFIGS
from . import browser_channel
from .browser_channel import BrowserChannel, TrustedClock, extract_search_command
browser_channel_instance = browser_channel.browser_channel
from .engine import Engine, free_port
from .engine_manager import EngineManager, is_chat_dir, is_chat_model_file
from .key_manager import (
    DEFAULT_MODELS,
    PROVIDER_AVAILABLE_MODELS,
    SUPPORTED_PROVIDERS,
    delete_api_key,
    get_api_key,
    get_masked_keys,
    load_api_keys,
    mask_key,
    save_api_key,
)
from . import outputs
from . import tts_engine

# Aliases for backward compatibility
tts = tts_engine

__all__ = [
    "CloudAPIEngine",
    "PROVIDER_CONFIGS",
    "TrustedClock",
    "browser_channel",
    "extract_search_command",
    "Engine",
    "free_port",
    "EngineManager",
    "is_chat_model_file",
    "is_chat_dir",
    "SUPPORTED_PROVIDERS",
    "DEFAULT_MODELS",
    "PROVIDER_AVAILABLE_MODELS",
    "load_api_keys",
    "get_api_key",
    "save_api_key",
    "delete_api_key",
    "get_masked_keys",
    "mask_key",
    "outputs",
    "tts_engine",
    "tts",
]
