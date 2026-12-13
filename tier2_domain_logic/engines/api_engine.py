# -*- coding: utf-8 -*-
"""
api_engine.py — Cloud API Engine for Gemini, Hugging Face / OpenAI, Grok, and Qwen.

Provides 100% compatible interface with core.engine.Engine:
- chat(messages, temperature, max_tokens, response_format, frequency_penalty, timeout)
- chat_stream(messages, temperature, max_tokens, response_format, frequency_penalty, timeout)
- stop()

All APIs use standard REST / OpenAI-compatible endpoints via stdlib urllib (zero external dependencies).
"""

import json
import logging
import re
import urllib.error
import urllib.request

LOG = logging.getLogger("api_engine")

PROVIDER_CONFIGS = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "default_model": "gemini-3.5-flash",
        "header_auth_type": "Bearer",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1/chat/completions",
        "default_model": "gpt-4o-mini",
        "header_auth_type": "Bearer",
    },
    "huggingface": {
        "base_url": "https://router.huggingface.co/hf-inference/v1/chat/completions",
        "default_model": "meta-llama/Llama-3.3-70B-Instruct",
        "header_auth_type": "Bearer",
    },
    "grok": {
        "base_url": "https://api.x.ai/v1/chat/completions",
        "default_model": "grok-beta",
        "header_auth_type": "Bearer",
    },
    "qwen": {
        "base_url": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions",
        "default_model": "qwen-plus",
        "header_auth_type": "Bearer",
    },
}


class CloudAPIEngine:
    """
    Adapter connecting to Cloud API providers (Gemini, ChatGPT/OpenAI, HF, Grok, Qwen).
    Runs with 0% local GPU VRAM usage.
    """

    def __init__(self, provider, api_key, model=None):
        self.provider = provider.lower()
        if self.provider == "chatgpt":
            self.provider = "openai"
        elif self.provider == "dashscope":
            self.provider = "qwen"

        if self.provider not in PROVIDER_CONFIGS:
            raise ValueError(f"Provider not supported: {provider}")

        self.api_key = api_key.strip() if api_key else ""
        if not self.api_key:
            raise ValueError(f"API key for {provider} cannot be empty")

        cfg = PROVIDER_CONFIGS[self.provider]
        self.base_url = cfg["base_url"]
        self.model_id = model or cfg["default_model"]
        if self.provider == "gemini":
            deprecated_gemini_models = (
                "gemini-2.5-flash", "models/gemini-2.5-flash",
                "gemini-2.5-pro", "models/gemini-2.5-pro",
            )
            if self.model_id in deprecated_gemini_models:
                self.model_id = "gemini-3.5-flash"
        self.model_path = f"api://{self.provider}/{self.model_id}"
        self.port = 0
        self.proc = None

    @property
    def base(self):
        return self.base_url

    def _get_headers(self):
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "ProjectPAA-Engine/1.0",
        }
        cfg = PROVIDER_CONFIGS[self.provider]
        if cfg["header_auth_type"] == "Bearer":
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _sanitize_messages(self, messages):
        """Ensure message array conforms to standard Cloud API structure (system only at index 0)."""
        sanitized = []
        for m in (messages or []):
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "user").strip().lower()
            content = m.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            if role == "system":
                if not sanitized:
                    sanitized.append({"role": "system", "content": content})
                elif sanitized[-1]["role"] == "system" and len(sanitized) == 1:
                    if content:
                        sanitized[0]["content"] = (
                            (sanitized[0]["content"] + "\n\n" + content)
                            if sanitized[0]["content"] else content
                        )
                else:
                    if sanitized[-1]["role"] == "user":
                        if content:
                            sanitized[-1]["content"] = (
                                (sanitized[-1]["content"] + "\n\n" + content)
                                if sanitized[-1]["content"] else content
                            )
                    else:
                        sanitized.append({"role": "user", "content": content})
            elif role == "user":
                if sanitized and sanitized[-1]["role"] == "user":
                    if content:
                        sanitized[-1]["content"] = (
                            (sanitized[-1]["content"] + "\n\n" + content)
                            if sanitized[-1]["content"] else content
                        )
                else:
                    sanitized.append({"role": "user", "content": content})
            else:
                sanitized.append({"role": role, "content": content})
        return sanitized

    def chat(self, messages, temperature=0.7, max_tokens=900, timeout=120,
             response_format=None, frequency_penalty=0.0):
        """
        Invoke chat completion and return full text response from the model.
        """
        clean_messages = self._sanitize_messages(messages)
        base_body = {
            "model": self.model_id,
            "messages": clean_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if frequency_penalty:
            base_body["frequency_penalty"] = frequency_penalty

        # Fallback queue for response_format:
        # 1. Original response_format (json_schema)
        # 2. {"type": "json_object"}
        # 3. None (rely on system prompt constraints)
        format_queue = []
        if response_format is not None:
            format_queue.append(response_format)
            format_queue.append({"type": "json_object"})
        format_queue.append(None)

        last_error = None
        for fmt in format_queue:
            body = dict(base_body)
            if fmt is not None:
                body["response_format"] = fmt

            req = urllib.request.Request(
                self.base_url,
                headers=self._get_headers(),
                data=json.dumps(body).encode("utf-8"),
                method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.load(resp)
                choices = data.get("choices") or []
                if choices:
                    return choices[0].get("message", {}).get("content", "")
                # Format fallback if native-like response
                cands = data.get("candidates") or []
                if cands:
                    parts = cands[0].get("content", {}).get("parts", [])
                    if parts:
                        return parts[0].get("text", "")
                raise RuntimeError(f"Unexpected API response shape: {list(data.keys())}")
            except urllib.error.HTTPError as e:
                last_error = e
                err_text = ""
                try:
                    err_text = e.read().decode("utf-8", "replace")
                except Exception:
                    pass
                LOG.warning("%s API error (HTTP %d): %s", self.provider, e.code, err_text[:300])

                # Stop immediately on auth, quota, not-found, or upstream server errors
                # (retrying format_queue only makes sense for 400/422 schema rejections)
                if e.code in (401, 403):
                    raise RuntimeError(f"API Authentication Failed ({self.provider} HTTP {e.code}): Invalid or expired API Key. Details: {err_text[:200]}")
                if e.code == 429:
                    raise RuntimeError(f"API Rate Limit Exceeded ({self.provider} HTTP 429): Quota exceeded. Details: {err_text[:200]}")
                if e.code == 404:
                    raise RuntimeError(f"Model '{self.model_id}' not found on {self.provider.upper()} (HTTP 404). Pick another model next to the chat box.")
                if e.code >= 500:
                    raise RuntimeError(f"{self.provider.upper()} server is temporarily overloaded (HTTP {e.code} on {self.model_id}). Try again shortly or switch models next to the chat box.")

                # If error is due to schema or parameter support (HTTP 400/422), try next format in fallback queue
                continue
            except Exception as e:
                last_error = e
                LOG.warning("%s connection error: %s", self.provider, e)
                continue

        raise RuntimeError(f"Unable to connect to {self.provider} API: {last_error}")

    def chat_stream(self, messages, temperature=0.7, max_tokens=900, timeout=120,
                    response_format=None, frequency_penalty=0.0):
        """
        Invoke streaming chat completion via SSE, yielding token/delta text.
        """
        clean_messages = self._sanitize_messages(messages)
        base_body = {
            "model": self.model_id,
            "messages": clean_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if frequency_penalty:
            base_body["frequency_penalty"] = frequency_penalty

        format_queue = []
        if response_format is not None:
            format_queue.append(response_format)
            format_queue.append({"type": "json_object"})
        format_queue.append(None)

        last_error = None
        for fmt in format_queue:
            body = dict(base_body)
            if fmt is not None:
                body["response_format"] = fmt

            req = urllib.request.Request(
                self.base_url,
                headers=self._get_headers(),
                data=json.dumps(body).encode("utf-8"),
                method="POST"
            )
            try:
                resp = urllib.request.urlopen(req, timeout=timeout)
            except urllib.error.HTTPError as e:
                last_error = e
                err_text = ""
                try:
                    err_text = e.read().decode("utf-8", "replace")
                except Exception:
                    pass
                LOG.warning("%s stream error (HTTP %d): %s", self.provider, e.code, err_text[:300])
                if e.code in (401, 403):
                    raise RuntimeError(f"API Authentication Failed ({self.provider} HTTP {e.code}): Invalid API Key.")
                if e.code == 429:
                    raise RuntimeError(f"API Rate Limit Exceeded ({self.provider} HTTP 429): Quota exceeded.")
                if e.code == 404:
                    raise RuntimeError(f"Model '{self.model_id}' not found on {self.provider.upper()} (HTTP 404). Pick another model next to the chat box.")
                if e.code >= 500:
                    raise RuntimeError(f"{self.provider.upper()} server is temporarily overloaded (HTTP {e.code} on {self.model_id}). Try again shortly or switch models next to the chat box.")
                continue
            except Exception as e:
                last_error = e
                continue

            with resp:
                try:
                    if hasattr(resp, "fp") and hasattr(resp.fp, "raw") and hasattr(resp.fp.raw, "_sock"):
                        resp.fp.raw._sock.settimeout(timeout)
                except Exception:
                    pass
                for raw_line in resp:
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    try:
                        d = json.loads(line[6:])
                    except json.JSONDecodeError:
                        continue
                    choices = d.get("choices") or [{}]
                    delta = (choices[0].get("delta") or {}).get("content") or ""
                    if delta:
                        yield delta
            return

        raise RuntimeError(f"Unable to establish stream with {self.provider} API: {last_error}")

    def stop(self):
        """No background subprocess running; instant clean shutdown."""
        pass
