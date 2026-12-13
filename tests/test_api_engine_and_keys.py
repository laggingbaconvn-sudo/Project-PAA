# -*- coding: utf-8 -*-
"""
test_api_engine_and_keys.py — Unit test suite for API Key Manager, Cloud Engine,
Standby Mode, and Message-based Context Window.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.api_engine import CloudAPIEngine
from core.engine import Engine
from core.engine_manager import EngineManager
import tier2_domain_logic.engines.key_manager as km_mod
from core.key_manager import (
    delete_api_key,
    detect_provider_from_key,
    get_api_key,
    get_masked_keys,
    load_api_keys,
    mask_key,
    save_api_key,
)
import server


class TestKeyManager(unittest.TestCase):
    def setUp(self):
        self.test_key_dir = os.path.join(ROOT, "API key")
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_primary = os.path.join(self._tmp_dir.name, "tier4_keys.txt")
        self.tmp_fallback = os.path.join(self._tmp_dir.name, "legacy_keys.txt")
        self._orig_primary = km_mod.PRIMARY_KEY_FILE
        self._orig_fallbacks = list(km_mod.FALLBACK_KEY_FILES)
        km_mod.PRIMARY_KEY_FILE = self.tmp_primary
        km_mod.FALLBACK_KEY_FILES = [self.tmp_primary, self.tmp_fallback]

    def tearDown(self):
        km_mod.PRIMARY_KEY_FILE = self._orig_primary
        km_mod.FALLBACK_KEY_FILES = self._orig_fallbacks
        self._tmp_dir.cleanup()

    def test_provider_auto_detection(self):
        self.assertEqual(detect_provider_from_key("AIzaSyB123456789"), "gemini")
        self.assertEqual(detect_provider_from_key("AQ.Ab8RN6L_test_key"), "gemini")
        self.assertEqual(detect_provider_from_key("xai-9876543210"), "grok")
        self.assertEqual(detect_provider_from_key("hf_abc123xyz"), "huggingface")
        self.assertEqual(detect_provider_from_key("sk-proj-openai999"), "openai")

    def test_multi_file_merge_and_flexible_formats(self):
        # Write a key in legacy fallback file and another in primary file
        with open(self.tmp_fallback, "w", encoding="utf-8") as f:
            f.write("gemini:AQ.Ab8RN6L_test_gemini:gemini-3.5-flash\n")
            f.write('OPENAI_API_KEY="sk-proj-testopenai123" # inline comment\n')
        with open(self.tmp_primary, "w", encoding="utf-8") as f:
            f.write("grok = xai-testgrok999:grok-2-latest\n")

        keys = load_api_keys()
        self.assertIn("gemini", keys)
        self.assertEqual(keys["gemini"]["key"], "AQ.Ab8RN6L_test_gemini")
        self.assertEqual(keys["gemini"]["model"], "gemini-3.5-flash")
        self.assertIn("openai", keys)
        self.assertEqual(keys["openai"]["key"], "sk-proj-testopenai123")
        self.assertIn("grok", keys)
        self.assertEqual(keys["grok"]["key"], "xai-testgrok999")
        self.assertEqual(keys["grok"]["model"], "grok-2-latest")

    def test_key_masking(self):
        self.assertEqual(mask_key("AIzaSyB123456789xyz"), "AIzaSy...9xyz")
        self.assertEqual(mask_key("short"), "********")
        self.assertEqual(mask_key(""), "")

    def test_save_and_retrieve_api_key(self):
        save_api_key("gemini", "AIzaSyTestKey123456789", model="gemini-3.5-flash")
        k = get_api_key("gemini")
        self.assertIsNotNone(k)
        self.assertEqual(k["key"], "AIzaSyTestKey123456789")
        self.assertEqual(k["model"], "gemini-3.5-flash")

        # Update key
        save_api_key("gemini", "AIzaSyUpdatedKey987654", model="gemini-1.5-pro")
        k2 = get_api_key("gemini")
        self.assertEqual(k2["key"], "AIzaSyUpdatedKey987654")
        self.assertEqual(k2["model"], "gemini-1.5-pro")

        # Delete key
        delete_api_key("gemini")
        self.assertIsNone(get_api_key("gemini"))

    def test_masked_keys_summary(self):
        save_api_key("grok", "xai-testkey000111222333", model="grok-beta")
        summary = get_masked_keys()
        self.assertIn("grok", summary)
        self.assertTrue(summary["grok"]["configured"])
        self.assertTrue(summary["grok"]["masked_key"].startswith("xai-te"))
        delete_api_key("grok")

    def test_gitignore_protects_api_key_folder(self):
        # Verify git check-ignore for API key/
        test_target = os.path.join(self.test_key_dir, "keys.txt")
        res = subprocess.run(
            ["git", "check-ignore", test_target],
            cwd=ROOT,
            capture_output=True,
            text=True
        )
        self.assertEqual(res.returncode, 0, "Files in 'API key/' MUST be strictly ignored by git!")


class TestCloudAPIEngine(unittest.TestCase):
    @patch("urllib.request.urlopen")
    def test_chat_call(self, mock_urlopen):
        # Simulate API response conforming to ms_output format
        mock_resp = MagicMock()
        mock_payload = {
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "user_response": "Hello! How can I assist you today?",
                    })
                }
            }]
        }
        mock_resp.read.return_value = json.dumps(mock_payload).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp
        mock_urlopen.return_value = mock_resp

        engine = CloudAPIEngine(provider="gemini", api_key="AIzaSyMockKeyForTesting")
        raw_result = engine.chat([{"role": "user", "content": "Hello"}])

        from server import parse_user_response
        resp, ok = parse_user_response(raw_result)
        self.assertTrue(ok)
        self.assertEqual(resp, "Hello! How can I assist you today?")

    @patch("urllib.request.urlopen")
    def test_chat_stream_call(self, mock_urlopen):
        # Simulate streaming SSE chunks
        mock_resp = MagicMock()
        chunks = [
            b'data: {"choices":[{"delta":{"content":"Hi "}}]}\n\n',
            b'data: {"choices":[{"delta":{"content":"there!"}}]}\n\n',
            b'data: [DONE]\n\n',
        ]
        mock_resp.__iter__.return_value = chunks
        mock_resp.__enter__.return_value = mock_resp
        mock_urlopen.return_value = mock_resp

        engine = CloudAPIEngine(provider="openai", api_key="sk-mock-key")
        collected = []
        for delta in engine.chat_stream([{"role": "user", "content": "hi"}]):
            collected.append(delta)

        self.assertEqual("".join(collected), "Hi there!")


class TestEngineManager(unittest.TestCase):
    def test_standby_initialization_and_switching(self):
        mgr = EngineManager()
        st = mgr.get_status()
        self.assertFalse(st["running"])
        self.assertEqual(st["mode"], "standby")
        self.assertIn("0% VRAM", st["vram_status"])

        # Activate API
        api_st = mgr.start_api("gemini", api_key="AIzaSyMockKey")
        self.assertTrue(api_st["running"])
        self.assertEqual(api_st["mode"], "api")
        self.assertEqual(api_st["provider"], "gemini")

        # Stop engine back to Standby
        stopped_st = mgr.stop()
        self.assertFalse(stopped_st["running"])
        self.assertEqual(stopped_st["mode"], "standby")
        self.assertIn("0% VRAM", stopped_st["vram_status"])

    @patch("core.engine_manager.load_api_keys")
    def test_activate_all_configured_keys(self, mock_get_all):
        mock_get_all.return_value = {
            "gemini": {"key": "AIzaSyMockGeminiKey", "model": "gemini-3.5-flash"},
            "openai": {"key": "sk-mockOpenAIKey", "model": "gpt-4o-mini"},
        }
        mgr = EngineManager(models_dir=os.path.join(ROOT, "models"))
        st = mgr.activate_all_configured_keys()
        self.assertTrue(st["running"])
        self.assertEqual(st["mode"], "api")
        self.assertIn("gemini", st["active_apis"])
        self.assertIn("openai", st["active_apis"])


class TestChatModelFilter(unittest.TestCase):
    def test_is_chat_model_file(self):
        from core.engine_manager import is_chat_dir, is_chat_model_file
        self.assertTrue(is_chat_model_file("Qwen3.5-2B-Q8_0.gguf"))
        self.assertTrue(is_chat_model_file("sub/dir/Llama-3-8B.GGUF"))
        self.assertFalse(is_chat_model_file("gatekeeper-qwen05b-q8_0.gguf"))
        self.assertFalse(is_chat_model_file("Gatekeeper-Other.gguf"))
        self.assertFalse(is_chat_model_file("mmproj-model-f16.gguf"))
        self.assertFalse(is_chat_model_file("README.txt"))
        self.assertFalse(is_chat_model_file(None))
        self.assertTrue(is_chat_dir(os.path.join(ROOT, "models"), ROOT))
        self.assertTrue(is_chat_dir(os.path.join(ROOT, "models", "chat"), ROOT))
        self.assertFalse(is_chat_dir(os.path.join(ROOT, "models", "gatekeeper"), ROOT))

    def test_scan_models_excludes_gatekeeper(self):
        names = [os.path.basename(p).lower() for p in server.scan_models()]
        self.assertFalse(any(n.startswith("gatekeeper") for n in names))
        self.assertFalse(any(n.startswith("mmproj") for n in names))

    def test_start_local_rejects_gatekeeper_without_stopping_engine(self):
        mgr = EngineManager(models_dir=os.path.join(ROOT, "models"))
        mgr.start_api("gemini", api_key="AIzaSyMockKey")
        with self.assertRaises(ValueError):
            mgr.start_local("gatekeeper-qwen05b-q8_0.gguf")
        st = mgr.get_status()
        self.assertTrue(st["running"])
        self.assertEqual(st["mode"], "api")


class TestChatRenameAndDelete(unittest.TestCase):
    def setUp(self):
        self._tmp_chats = tempfile.TemporaryDirectory()
        self._orig_chats_dir = server.CHATS_DIR
        self._orig_private = server.STATE.get("private", False)
        self._orig_sid = server.STATE.get("session_id")
        self._orig_name = server.STATE.get("chat_name")
        self._orig_history = list(server.STATE.get("history", []))
        self._orig_turn = server.STATE.get("turn", 0)
        server.CHATS_DIR = self._tmp_chats.name
        server.STATE["private"] = False

    def tearDown(self):
        server.CHATS_DIR = self._orig_chats_dir
        server.STATE["private"] = self._orig_private
        server.STATE["session_id"] = self._orig_sid
        server.STATE["chat_name"] = self._orig_name
        server.STATE["history"] = self._orig_history
        server.STATE["turn"] = self._orig_turn
        self._tmp_chats.cleanup()

    def test_rename_and_delete_chat_session(self):
        server.start_new_session()
        sid = server.STATE["session_id"]
        server.STATE["history"].append({"role": "user", "content": "Hello test"})
        server.save_chat_session()

        ok = server.rename_chat_session(sid, "My Custom Chat Title")
        self.assertTrue(ok)

        chats = server.list_chat_sessions()
        found = [c for c in chats if c["id"] == sid]
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["name"], "My Custom Chat Title")

        del_ok = server.delete_chat_session(sid)
        self.assertTrue(del_ok)
        chats_after = server.list_chat_sessions()
        self.assertFalse(any(c["id"] == sid for c in chats_after))


class TestMessageContextWindow(unittest.TestCase):
    def setUp(self):
        self._orig_private = server.STATE.get("private", False)
        self._orig_captured = set(server._CAPTURED_TURN_TEXTS)
        server.STATE["private"] = False
        server._CAPTURED_TURN_TEXTS.clear()

    def tearDown(self):
        server.STATE["private"] = self._orig_private
        server._CAPTURED_TURN_TEXTS.clear()
        server._CAPTURED_TURN_TEXTS.update(self._orig_captured)

    @patch("server.tdai_capture")
    def test_context_window_trimming(self, mock_capture):
        # Create 30 messages (15 user-assistant turns)
        history = []
        for i in range(15):
            history.append({"role": "user", "content": f"User turn {i}"})
            history.append({"role": "assistant", "content": f"Assistant reply {i}"})

        self.assertEqual(len(history), 30)

        # Trim with window size = 18 messages
        server.apply_message_context_window(history, window_size=18)
        self.assertEqual(len(history), 18)

        # Ensure first message in trimmed context is a user turn
        self.assertEqual(history[0]["role"], "user")
        self.assertEqual(history[0]["content"], "User turn 6")
        self.assertEqual(history[-1]["content"], "Assistant reply 14")
        self.assertEqual(mock_capture.call_count, 6)

    @patch("server.tdai_capture")
    def test_context_window_clamping(self, mock_capture):
        history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"} for i in range(26)]
        # Passing 10 (less than MIN 14) -> auto-clamps to 14
        server.apply_message_context_window(history, window_size=10)
        self.assertEqual(len(history), 14)


class TestLocalEngineJinjaNormalization(unittest.TestCase):
    def test_normalize_messages_for_strict_jinja_2b_model(self):
        raw_messages = [
            {"role": "system", "content": "Base persona system prompt"},
            {"role": "system", "content": "Staged long-term memory block"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": '[RECALL: query="coffee", vault="user"]'},
            {"role": "system", "content": "[MEMORY RECALL RESULT]\n- User likes iced latte"},
        ]
        norm = Engine._normalize_messages_for_jinja(raw_messages)
        # Only index 0 is permitted to have role == "system"
        for idx, msg in enumerate(norm):
            if idx == 0:
                self.assertEqual(msg["role"], "system")
            else:
                self.assertNotEqual(msg["role"], "system", f"Non-leading system message found at index {idx}!")

        self.assertIn("Base persona system prompt", norm[0]["content"])
        self.assertIn("Staged long-term memory block", norm[0]["content"])
        self.assertEqual(norm[-1]["role"], "user")
        self.assertIn("User likes iced latte", norm[-1]["content"])


class TestServerStandbyBehavior(unittest.TestCase):
    def setUp(self):
        # Ensure ENGINE is in Standby
        server.stop_engine()

    def test_do_chat_in_standby_returns_prompt(self):
        res = server.do_chat("Hello AI")
        self.assertTrue(res.get("standby"))
        self.assertFalse(res.get("parse_ok"))
        self.assertIn("STANDBY", res.get("reply"))

    def test_stream_chat_in_standby_emits_guidance(self):
        events = []
        def mock_sse(obj):
            events.append(obj)

        server.stream_chat("Hello AI", mock_sse)
        self.assertTrue(any("STANDBY" in ev.get("text", "") for ev in events if ev.get("type") == "delta"))
        done_event = [ev for ev in events if ev.get("type") == "done"]
        self.assertTrue(done_event)
        self.assertTrue(done_event[0].get("standby"))


if __name__ == "__main__":
    unittest.main()
