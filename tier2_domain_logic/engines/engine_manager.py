# -*- coding: utf-8 -*-
"""
engine_manager.py — Lifecycle and Switcher between Local GGUF AI and Cloud API AI.

Key Capabilities:
1. Standby Mode:
   - Default state on server startup, consuming 0 bytes of GPU VRAM (0% VRAM).
   - Near-instant server cold start (< 1 second).
2. On-Demand Activation:
   - Local GGUF: Selects a model from models/ -> spawns llama-server.
   - Cloud API: Gemini, ChatGPT/Hugging Face, Grok, Qwen -> reads key from 'API key/keys.txt'.
   - Stop: Instantly releases engine process and frees GPU VRAM back to 0%.
"""

import logging
import os
import threading

try:
    from tier2_domain_logic.engines.api_engine import CloudAPIEngine, PROVIDER_CONFIGS
    from tier2_domain_logic.engines.engine import Engine
    from tier2_domain_logic.engines.key_manager import get_api_key, load_api_keys
except ImportError:
    from core.api_engine import CloudAPIEngine, PROVIDER_CONFIGS
    from core.engine import Engine
    from core.key_manager import get_api_key, load_api_keys

LOG = logging.getLogger("engine_manager")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODELS_DIR = (
    os.path.join(ROOT_DIR, "tier4_storage", "models")
    if os.path.exists(os.path.join(ROOT_DIR, "tier4_storage", "models"))
    else os.path.join(ROOT_DIR, "models")
)

# Internal / auxiliary GGUF files and directories that must NEVER be offered as a chat model:
#   - "mmproj*"     : vision projector (aux file for multimodal models)
#   - "gatekeeper*" : the Gatekeeper memory SLM (runs separately on CPU RAM)
#   - "gatekeeper" / "system" / "internal" subdirectories
NON_CHAT_MODEL_PREFIXES = ("mmproj", "gatekeeper", "vgfp")
NON_CHAT_DIR_NAMES = {"gatekeeper", "gatekeeper_lora", "vgfp", "system", "internal"}


def is_chat_model_file(filename):
    """True if `filename` is a .gguf chat model the user may select/start."""
    low = os.path.basename(str(filename or "")).lower()
    return low.endswith(".gguf") and not low.startswith(NON_CHAT_MODEL_PREFIXES)


def is_chat_dir(dirpath, root_dir):
    """True if dirpath is an allowed chat model search folder (not gatekeeper/internal)."""
    rel = os.path.relpath(dirpath, root_dir).lower().replace("\\", "/").split("/")
    return not any(part in NON_CHAT_DIR_NAMES for part in rel)


class EngineManager:
    def __init__(self, models_dir=None, log_file=None):
        self.models_dir = models_dir or DEFAULT_MODELS_DIR
        self.log_file = log_file
        self.active_engine = None
        self.active_apis = {}  # { provider: CloudAPIEngine } — all configured API keys active simultaneously
        self.mode = "standby"  # "standby" | "local" | "api"
        self.provider = None   # None | "local" | "gemini" | "openai" | "huggingface" | "grok" | "qwen"
        self.model_name = None
        self.error = None
        self.lock = threading.RLock()

    def get_status(self):
        """Retrieve operational state and VRAM metrics of the current engine."""
        with self.lock:
            try:
                disk_keys = load_api_keys()
                for prov, info in disk_keys.items():
                    if prov not in self.active_apis and info.get("key"):
                        self.active_apis[prov] = CloudAPIEngine(
                            provider=prov,
                            api_key=info["key"],
                            model=info.get("model"),
                        )
            except Exception:
                pass

            running = self.active_engine is not None
            if self.mode == "standby" or not running:
                vram_desc = "0% VRAM (Standby)"
            elif self.mode == "api":
                vram_desc = "0% VRAM (Cloud API)"
            else:
                vram_desc = "Active (Local GPU/VRAM in use)"

            return {
                "running": running,
                "mode": self.mode,
                "provider": self.provider,
                "model": self.model_name,
                "vram_status": vram_desc,
                "error": self.error,
                "active_apis": {p: eng.model_id for p, eng in self.active_apis.items()},
            }

    def activate_all_configured_keys(self, preferred_provider=None):
        """
        Automatically activate ALL configured API keys from 'API key/keys.txt'.
        All configured providers are kept active in self.active_apis (0% VRAM).
        If no local model is running, sets the active chat engine to preferred_provider
        (or 'gemini' / first available key).
        """
        with self.lock:
            keys = load_api_keys()
            new_apis = {}
            for prov, info in keys.items():
                key_val = info.get("key")
                model_val = info.get("model")
                if not key_val:
                    continue
                try:
                    new_apis[prov] = CloudAPIEngine(provider=prov, api_key=key_val, model=model_val)
                except Exception as e:
                    LOG.warning("Could not initialize API key for %s: %s", prov, e)

            self.active_apis = new_apis

            if self.mode != "local":
                chosen_prov = None
                if preferred_provider and preferred_provider in self.active_apis:
                    chosen_prov = preferred_provider
                elif self.provider in self.active_apis and self.active_engine is not None:
                    chosen_prov = self.provider
                elif "gemini" in self.active_apis:
                    chosen_prov = "gemini"
                elif self.active_apis:
                    chosen_prov = next(iter(self.active_apis.keys()))

                if chosen_prov:
                    eng = self.active_apis[chosen_prov]
                    self.active_engine = eng
                    self.mode = "api"
                    self.provider = chosen_prov
                    self.model_name = eng.model_id
                    self.error = None
                else:
                    self.stop_locked()

            return self.get_status()

    def start_local(self, model_filename=None, ctx_size=8192, threads=4):
        """
        Start Local GGUF Model via llama-server.
        If model_filename is omitted, defaults to largest model in models/.
        """
        with self.lock:
            # reject internal models BEFORE stopping anything — a bad request
            # must not kill the engine that is currently serving chat
            if model_filename and not is_chat_model_file(model_filename):
                raise ValueError(
                    f"'{os.path.basename(model_filename)}' is an internal model "
                    f"(Gatekeeper / mmproj) and cannot be used as a chat model.")

            self.stop_locked()
            self.error = None

            if not os.path.isdir(self.models_dir):
                self.error = f"Models directory does not exist: {self.models_dir}"
                raise RuntimeError(self.error)

            target_path = None
            if model_filename:
                # Find matching filename in models root
                cand = os.path.join(self.models_dir, model_filename)
                if os.path.isfile(cand):
                    target_path = cand
                else:
                    # Search nested subdirectories
                    for dirpath, _, files in os.walk(self.models_dir):
                        if not is_chat_dir(dirpath, self.models_dir):
                            continue
                        if model_filename in files:
                            target_path = os.path.join(dirpath, model_filename)
                            break

            if not target_path:
                # Scan for largest GGUF model
                found = []
                for dirpath, _, files in os.walk(self.models_dir):
                    if not is_chat_dir(dirpath, self.models_dir):
                        continue
                    for f in files:
                        if is_chat_model_file(f):
                            p = os.path.join(dirpath, f)
                            found.append((os.path.getsize(p), p))
                if not found:
                    self.error = "No .gguf model files found in models/ directory."
                    raise RuntimeError(self.error)
                found.sort(reverse=True)
                target_path = found[0][1]

            LOG.info("Starting local model: %s", target_path)
            try:
                eng = Engine(target_path, ctx_size=ctx_size, threads=threads, log_file=self.log_file)
                eng.start()
                self.active_engine = eng
                self.mode = "local"
                self.provider = "local"
                self.model_name = os.path.basename(target_path)
                LOG.info("Local engine started successfully: %s", self.model_name)
                return self.get_status()
            except Exception as e:
                self.error = str(e)
                self.stop_locked()
                LOG.error("Failed to start local model: %s", e)
                raise e

    def start_api(self, provider, model=None, api_key=None):
        """
        Start Cloud API Engine (Gemini, Hugging Face, Grok, Qwen).
        Loads key from 'API key/keys.txt' if not supplied explicitly.
        """
        with self.lock:
            self.stop_locked()
            self.error = None

            p = provider.lower().strip()
            if p == "chatgpt":
                p = "openai"
            elif p == "dashscope":
                p = "qwen"

            chosen_key = api_key
            chosen_model = model

            if not chosen_key:
                key_info = get_api_key(p)
                if key_info:
                    chosen_key = key_info.get("key")
                    if not chosen_model:
                        chosen_model = key_info.get("model")

            if not chosen_key:
                self.error = (
                    f"API Key for '{provider}' is not configured. "
                    f"Please add your key to 'API key/keys.txt' or enter it in the Web UI."
                )
                raise ValueError(self.error)

            try:
                eng = CloudAPIEngine(provider=p, api_key=chosen_key, model=chosen_model)
                self.active_apis[p] = eng
                self.active_engine = eng
                self.mode = "api"
                self.provider = p
                self.model_name = eng.model_id
                LOG.info("Cloud API Engine started: provider=%s, model=%s", p, self.model_name)
                return self.get_status()
            except Exception as e:
                self.error = str(e)
                self.stop_locked()
                LOG.error("Failed to start API engine: %s", e)
                raise e

    def stop(self):
        """Stop active engine and return system to Standby mode (0% VRAM)."""
        with self.lock:
            return self.stop_locked()

    def stop_locked(self):
        """Internal lock-protected engine stop and teardown."""
        if self.active_engine is not None:
            try:
                self.active_engine.stop()
            except Exception as e:
                LOG.warning("Error stopping engine: %s", e)
        self.active_engine = None
        self.mode = "standby"
        self.provider = None
        self.model_name = None
        return self.get_status()
