# -*- coding: utf-8 -*-
"""
test_autonomous_memory_recall.py — Verification suite for CPU Gatekeeper
and Autonomous Memory Recall (Tool Calling) pipeline.
"""

import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from MemoryModule.gatekeeper import extract_recall_command, gatekeeper
from MemoryModule.storage import storage
import server


class TestGatekeeperCPUConfiguration(unittest.TestCase):
    def test_gatekeeper_device_is_cpu(self):
        """Verify Gatekeeper SLM runs strictly on CPU with 0% GPU VRAM usage."""
        self.assertEqual(gatekeeper.device, "cpu")


class TestRecallCommandExtractor(unittest.TestCase):
    def test_extract_full_syntax(self):
        cmd = extract_recall_command('[RECALL: query="favorite food", vault="user"]')
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd["query"], "favorite food")
        self.assertEqual(cmd["vault"], "user")

    def test_extract_reverse_syntax(self):
        cmd = extract_recall_command('[RECALL: vault="knowledge", query="neural network"]')
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd["query"], "neural network")
        self.assertEqual(cmd["vault"], "knowledge")

    def test_extract_query_only(self):
        cmd = extract_recall_command('[RECALL: query="my dog name"]')
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd["query"], "my dog name")
        self.assertEqual(cmd["vault"], "all")

    def test_extract_shorthand(self):
        cmd = extract_recall_command('[RECALL: "workplace address", environment]')
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd["query"], "workplace address")
        self.assertEqual(cmd["vault"], "environment")

    def test_extract_raw_keyword(self):
        cmd = extract_recall_command('[RECALL: favorite coffee]')
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd["query"], "favorite coffee")
        self.assertEqual(cmd["vault"], "all")

    def test_no_command_returns_none(self):
        self.assertIsNone(extract_recall_command("Hello AI, how are you today?"))


class TestAutonomousMemoryRecallInServer(unittest.TestCase):
    def setUp(self):
        self._orig_private = server.STATE.get("private", False)
        self._orig_history = list(server.STATE.get("history", []))
        self._orig_turn = server.STATE.get("turn", 0)
        server.STATE["private"] = True  # Avoid background LLM training triggers in test

    def tearDown(self):
        server.STATE["private"] = self._orig_private
        server.STATE["history"] = self._orig_history
        server.STATE["turn"] = self._orig_turn

    def test_do_chat_triggers_recall_and_followup(self):
        # Mock engine to emit recall command on pass 1, then answer on pass 2
        mock_engine = MagicMock()
        mock_engine.model_id = "test-model"

        recall_output = json.dumps({
            "user_response": '[RECALL: query="favorite food", vault="user"]',
        })
        final_output = json.dumps({
            "user_response": "Your favorite food is Pho and Bun cha!",
        })
        mock_engine.chat.side_effect = [recall_output, final_output]

        orig_engine = server.ENGINE
        server.ENGINE = mock_engine

        try:
            with patch("server.tdai_recall") as mock_recall:
                mock_recall.return_value = ["- [USR] User favorite food is Pho and Bun cha (usr_00001)"]

                res = server.do_chat("What is my favorite food?")

                # Verify tdai_recall was called with the query and vault
                mock_recall.assert_called_with("favorite food", domain="user", limit=6)

                # Verify 2 passes through engine.chat
                self.assertEqual(mock_engine.chat.call_count, 2)

                # Verify the follow-up messages contained the retrieved fact
                followup_call_args = mock_engine.chat.call_args_list[1][0][0]
                system_messages = [m["content"] for m in followup_call_args if m["role"] == "system"]
                self.assertTrue(any("Pho and Bun cha" in sm for sm in system_messages))

                # Verify final reply delivered to user
                self.assertEqual(res["reply"], "Your favorite food is Pho and Bun cha!")
                self.assertTrue(res["parse_ok"])
        finally:
            server.ENGINE = orig_engine

    def test_stream_chat_emits_recall_thinking_events(self):
        mock_engine = MagicMock()
        mock_engine.model_id = "test-model"

        recall_chunk = json.dumps({
            "user_response": '[RECALL: query="pet cat", vault="user"]',
        })
        final_chunks = [
            '{"user_response": "You ',
            'have a cat ',
            'named Mimi!"}'
        ]

        mock_engine.chat_stream.side_effect = [
            iter([recall_chunk]),
            iter(final_chunks),
        ]

        orig_engine = server.ENGINE
        server.ENGINE = mock_engine

        events = []
        def mock_sse(obj):
            events.append(obj)

        try:
            with patch("server.tdai_recall") as mock_recall:
                mock_recall.return_value = ["- [USR] User has a cat named Mimi (usr_00002)"]

                server.stream_chat("What is my pet's name?", mock_sse)

                # Verify thinking events emitted
                thinking_starts = [ev for ev in events if ev.get("type") == "thinking_start"]
                self.assertTrue(thinking_starts)
                self.assertEqual(thinking_starts[0].get("tool"), "memory_recall")
                self.assertEqual(thinking_starts[0].get("vault"), "user")
                self.assertEqual(thinking_starts[0].get("query"), "pet cat")

                thinking_steps = [ev for ev in events if ev.get("type") == "thinking_step"]
                self.assertTrue(any("Recalling Long-Term Memory" in ev.get("text", "") for ev in thinking_steps))
                self.assertTrue(any("Retrieved 1 memory facts" in ev.get("text", "") for ev in thinking_steps))

                # Verify final done event
                done_events = [ev for ev in events if ev.get("type") == "done"]
                self.assertTrue(done_events)
                self.assertEqual(done_events[0]["reply"], "You have a cat named Mimi!")
        finally:
            server.ENGINE = orig_engine


class TestGatekeeperModelAutoSetup(unittest.TestCase):
    def test_resolve_gatekeeper_model_path(self):
        from MemoryModule.gatekeeper import resolve_gatekeeper_model_path
        path = resolve_gatekeeper_model_path()
        self.assertTrue(path.endswith("vgfp_54m_fp16.safetensors"))
        self.assertIn("vgfp", path.replace("\\", "/"))

    def test_is_gatekeeper_installed(self):
        from MemoryModule.gatekeeper import is_gatekeeper_installed
        self.assertTrue(is_gatekeeper_installed())

    def test_lfs_pointer_detection(self):
        import tempfile
        from MemoryModule.gatekeeper import is_gatekeeper_installed
        with patch("tier2_domain_logic.memory.vgfp.engine.resolve_vgfp_model_path") as mock_resolve:
            with tempfile.NamedTemporaryFile("w", delete=False) as tf:
                # Write typical 130-byte Git LFS pointer text
                tf.write("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 112299636\n")
                tf_path = tf.name
            try:
                mock_resolve.return_value = tf_path
                self.assertFalse(is_gatekeeper_installed(), "LFS pointer text file must not be treated as installed model!")
            finally:
                if os.path.exists(tf_path):
                    os.remove(tf_path)


if __name__ == "__main__":
    unittest.main()
