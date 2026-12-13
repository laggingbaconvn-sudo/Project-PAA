# -*- coding: utf-8 -*-
"""
engine.py — the "engine": finds llama-server on its own, loads the model from
the models/ folder, and provides chat() calling a standard OpenAI-compatible API.

No extra libraries needed — everything uses the Python stdlib.
"""
import json
import os
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request

LMSTUDIO = os.path.join(os.path.expanduser("~"), ".lmstudio")
# cublas64_12.dll / cudart64_12.dll live in this vendor folder — without them
# the server dies with DLL error 0xC0000135 (verified on this machine).
VENDOR_CUDA = os.path.join(LMSTUDIO, "extensions", "backends", "vendor", "win-llama-cuda12-vendor-v2")


def find_llama_server():
    """Find the newest llama-server.exe in ~/.lmstudio/extensions/backends."""
    backends = os.path.join(LMSTUDIO, "extensions", "backends")
    if not os.path.isdir(backends):
        return None
    cands = []
    for name in os.listdir(backends):
        exe = os.path.join(backends, name, "llama-server.exe")
        if os.path.isfile(exe):
            cands.append((name, exe))
    if not cands:
        return None

    def verkey(folder_name):
        m = re.search(r"(\d+)\.(\d+)\.(\d+)", folder_name)
        return tuple(map(int, m.groups())) if m else (0, 0, 0)

    cands.sort(key=lambda c: verkey(c[0]), reverse=True)
    return cands[0][1]


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Engine:
    def __init__(self, model_path, ctx_size=8192, threads=4, log_file=None,
                 parallel=1, n_gpu_layers=None):
        self.model_path = os.path.abspath(model_path)
        self.ctx_size = ctx_size            # ctx PER SLOT (8192 fits chat + memory core extractions nicely)
        self.threads = threads
        self.log_file = log_file
        self.parallel = parallel            # a single slot to save as much VRAM as possible
        self.n_gpu_layers = n_gpu_layers    # None (default) = omit --n-gpu-layers so
                                            # llama.cpp AUTO-FITS layers to the free
                                            # VRAM (verified: this build logs
                                            # "failed to fit params ... abort" when the
                                            # flag is pinned and the pinned value OOMs).
                                            # An int pins it explicitly (0 = CPU-only).
        self.port = None
        self.proc = None
        self.model_id = None
        self._sink = None   # log file handle — closed in stop() so it doesn't leak

    @property
    def base(self):
        return "http://127.0.0.1:%d" % self.port

    def start(self, timeout=240):
        exe = find_llama_server()
        if not exe:
            raise RuntimeError(
                "No llama-server.exe found in ~/.lmstudio/extensions/backends.\n"
                "Install / open Bionic (LM Studio) at least once so it downloads the engine."
            )
        # log sink opened ONCE, shared across spawn attempts ("ab" — append)
        if self.log_file and self._sink is None:
            self._sink = open(self.log_file, "ab")
        sink = self._sink or subprocess.DEVNULL

        env = dict(os.environ)
        path_parts = [p for p in (VENDOR_CUDA, os.path.dirname(exe)) if os.path.isdir(p)]
        env["PATH"] = ";".join(path_parts) + ";" + env.get("PATH", "")

        # bind-race guard: free_port() must release the port before Popen, so
        # in that window another process can grab it and llama-server dies on
        # bind. Retrying on a fresh random port makes losing the race 3 times
        # in a row practically impossible.
        attempts = 3
        for attempt in range(1, attempts + 1):
            self.port = free_port()
            args = [
                exe, "--model", self.model_path,
                "--host", "127.0.0.1", "--port", str(self.port),
                "--ctx-size", str(self.ctx_size * self.parallel),
                "--parallel", str(self.parallel),
                "--threads", str(self.threads),
                "--no-reasoning-preserve",   # block verbose reasoning/thinking that slows down output
                "--no-webui", "--jinja",
            ]
            if self.n_gpu_layers is not None:
                # pinned explicitly (e.g. 0 = CPU-only on the Kepler box);
                # default omits the flag so llama.cpp auto-fits to free VRAM
                args += ["--n-gpu-layers", str(self.n_gpu_layers)]
            self.proc = subprocess.Popen(
                args, stdout=sink, stderr=subprocess.STDOUT,
                cwd=os.path.dirname(exe), env=env,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )

            deadline = time.time() + timeout
            ready = False
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    break   # died during startup — handled below
                try:
                    urllib.request.urlopen(self.base + "/health", timeout=2)
                    ready = True
                    break
                except Exception:
                    time.sleep(1)
            if ready:
                break
            if self.proc.poll() is None:
                raise RuntimeError("llama-server not ready after %d seconds." % timeout)
            if attempt < attempts:
                continue   # died instantly — most likely lost the port race; try a new port
            raise RuntimeError(
                "llama-server died immediately on startup (exit code %d) after "
                "%d spawn attempts. See engine.log for the reason."
                % (self.proc.returncode, attempts))

        try:
            with urllib.request.urlopen(self.base + "/v1/models", timeout=5) as r:
                self.model_id = json.load(r)["data"][0]["id"]
        except Exception:
            self.model_id = "local-model"

    @staticmethod
    def _normalize_messages_for_jinja(messages):
        """
        Normalize chat messages for strict llama-server Jinja templates
        (such as Qwen3/3.5-2B) that raise:
          'Jinja Exception: System message must be at the beginning.'
        Ensures 'role': 'system' only ever appears at index 0, merging
        consecutive leading system messages and converting any subsequent
        mid-history or tool-followup system messages into user turns.
        """
        if not messages:
            return []
        normalized = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "user").strip().lower()
            content = msg.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            if role == "system":
                if not normalized:
                    normalized.append({"role": "system", "content": content})
                elif normalized[-1]["role"] == "system" and len(normalized) == 1:
                    if content:
                        normalized[0]["content"] = (
                            (normalized[0]["content"] + "\n\n" + content)
                            if normalized[0]["content"] else content
                        )
                else:
                    if normalized[-1]["role"] == "user":
                        if content:
                            normalized[-1]["content"] = (
                                (normalized[-1]["content"] + "\n\n" + content)
                                if normalized[-1]["content"] else content
                            )
                    else:
                        normalized.append({"role": "user", "content": content})
            elif role == "user":
                if normalized and normalized[-1]["role"] == "user":
                    if content:
                        normalized[-1]["content"] = (
                            (normalized[-1]["content"] + "\n\n" + content)
                            if normalized[-1]["content"] else content
                        )
                else:
                    normalized.append({"role": "user", "content": content})
            else:
                normalized.append({"role": role, "content": content})
        return normalized

    def chat(self, messages, temperature=0.2, max_tokens=700, timeout=240,
             response_format=None, frequency_penalty=0.6):
        """
        Send a conversation, return the model's text content.

        response_format: None or a dict like
            {"type": "json_schema", "json_schema": {"name": ..., "schema": {...}}}
        — forces the model to produce JSON matching the schema via grammar
        (llama.cpp). If the old engine doesn't support it, degrade gracefully:
        drop response_format, then drop chat_template_kwargs, and finally call
        bare.

        frequency_penalty: default 0.6 to counter parroting for CHAT.
        Classification tasks (Memory Selector) pass 0.0 — the penalty across
        20 consecutive verdict JSONs skews the "true"/"false" choices toward
        the end of the batch.
        """
        norm_messages = self._normalize_messages_for_jinja(messages)
        base = {
            "model": self.model_id or "local-model",
            "messages": norm_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "frequency_penalty": frequency_penalty,
            "stop": ["<|im_end|>", "<end_of_turn>", "<eos>", "</s>"],
        }
        # fallback queue: full → drop response_format → drop kwargs → bare call.
        # Must pop() from ONE queue instead of for-over-list: a for loop keeps a
        # reference to the original list, so rebinding the `attempts` name has
        # no effect (old bug — after filtering, it still retried with the exact
        # params that had just failed).
        queue = []
        if response_format is not None:
            queue.append({"response_format": response_format,
                          "chat_template_kwargs": {"enable_thinking": False}})
            queue.append({"response_format": response_format})
        queue.append({"chat_template_kwargs": {"enable_thinking": False}})
        queue.append({})

        last_error = None
        while queue:
            extra = queue.pop(0)
            body = dict(base)
            body.update(extra)
            req = urllib.request.Request(
                self.base + "/v1/chat/completions",
                headers={"Content-Type": "application/json"},
                data=json.dumps(body).encode("utf-8"),
            )
            try:
                # with-block: release the socket as soon as the body is read —
                # an unclosed urlopen response lingers until GC and drains
                # descriptors over many calls
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    out = json.load(resp)
                return out["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                last_error = e
                body_txt = ""
                try:
                    body_txt = e.read().decode(errors="replace")
                except Exception:
                    pass
                # whichever parameter the error is about, drop it in later attempts
                if "response_format" in body_txt:
                    queue = [a for a in queue if "response_format" not in a]
                if "chat_template_kwargs" in body_txt:
                    queue = [a for a in queue if "chat_template_kwargs" not in a]
                continue
        raise RuntimeError("Could not reach the engine: %s" % last_error)

    def chat_stream(self, messages, temperature=0.2, max_tokens=700, timeout=600,
                    response_format=None, frequency_penalty=0.6):
        """
        Like chat() but streaming: yields each text delta as soon as the model
        produces it (SSE from llama-server). Used for token-by-token display.

        Fallback tiers are the same as chat(): on HTTPError at connect time
        (before any delta has been yielded) it degrades and retries; an error
        mid-stream raises (the client already received part of it — a clean
        retry isn't possible).
        """
        norm_messages = self._normalize_messages_for_jinja(messages)
        base = {
            "model": self.model_id or "local-model",
            "messages": norm_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "frequency_penalty": frequency_penalty,
            "stop": ["<|im_end|>", "<end_of_turn>", "<eos>", "</s>"],
        }
        base["stream"] = True
        # fallback queue — pop() instead of for-over-list (see chat())
        queue = []
        if response_format is not None:
            queue.append({"response_format": response_format,
                          "chat_template_kwargs": {"enable_thinking": False}})
            queue.append({"response_format": response_format})
        queue.append({"chat_template_kwargs": {"enable_thinking": False}})
        queue.append({})

        last_error = None
        while queue:
            extra = queue.pop(0)
            body = dict(base)
            body.update(extra)
            req = urllib.request.Request(
                self.base + "/v1/chat/completions",
                headers={"Content-Type": "application/json"},
                data=json.dumps(body).encode("utf-8"),
            )
            try:
                resp = urllib.request.urlopen(req, timeout=timeout)
            except urllib.error.HTTPError as e:
                last_error = e
                body_txt = ""
                try:
                    body_txt = e.read().decode(errors="replace")
                except Exception:
                    pass
                if "response_format" in body_txt:
                    queue = [a for a in queue if "response_format" not in a]
                if "chat_template_kwargs" in body_txt:
                    queue = [a for a in queue if "chat_template_kwargs" not in a]
                continue
            # with-block around the streaming loop: the socket is released the
            # moment the stream ends ([DONE]) or the consumer stops early
            # (client disconnect → GeneratorExit → __exit__ closes resp) —
            # never left in CLOSE_WAIT for the GC to clean up
            with resp:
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
        raise RuntimeError("Could not reach the engine: %s" % last_error)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except Exception:
                self.proc.kill()
        if self._sink:
            try:
                self._sink.close()
            except OSError:
                pass
            self._sink = None
