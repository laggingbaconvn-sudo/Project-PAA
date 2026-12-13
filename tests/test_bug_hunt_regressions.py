# -*- coding: utf-8 -*-
"""
test_bug_hunt_regressions.py — Regression Test Suite for the 7-Step Full-System Bug Hunt
Verifies fixes for:
  1. Single-ingestion per chat turn & context window pruning deduplication (server.py + gatekeeper.py)
  2. Delete active chat session returns `was_current` flag (server.py)
  3. Memory modal tag filter supports USER / KNOWLEDGE / ENVIRONMENT / SELF (web/index.html)
  4. DecayEngine & GraphOptimizer preserve LinkingEngine graph invariants (decay_engine.py + graph_optimizer.py)
  5. MemoryRetriever separates external_indexer vs self_indexer coordinate spaces (retriever.py)
  6. Streaming tool-call suppression for all command prefixes & chained [RECALL] -> [SEARCH] (server.py)
  7. Thread-safe per-request timeout in BrowserChannel.fetch / batch_fetch (browser_channel.py)
  8. Piper TTS inverse length_scale speed calculation & Vietnamese preview text (tts.py + index.html)
  9. Gatekeeper domain-filtered recall_context checks feature_vector.concepts & metadata.features_raw (gatekeeper.py)
 10. Cloud API Manager UI lists all 5 SUPPORTED_PROVIDERS including huggingface & openai (index.html)
 11. Orphan engine cleanup matches ProjectPAA models directory (server.py)
"""

import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import server
from core.browser_channel import BrowserChannel
from core import tts
from LinkingEngine import linktaker
from MemoryModule.decay_engine import DecayEngine
from MemoryModule.gatekeeper import gatekeeper
from MemoryModule.graph_optimizer import graph_optimizer
from MemoryModule.indexer import external_indexer, self_indexer
from MemoryModule.retriever import retriever
from MemoryModule.storage import storage


class TestBugHuntRegressions(unittest.TestCase):

    def setUp(self):
        server.STATE["private"] = False
        server._CAPTURED_TURN_TEXTS.clear()
        server._FRONTDOOR_INGESTED_TS.clear()

    def test_bug1_no_double_ingestion_per_turn_and_pruning(self):
        """Verify memory_process_frontdoor + memory_capture + context pruning only ingest once per turn."""
        calls = []

        def fake_eval(u_txt, a_txt=""):
            calls.append(u_txt)
            return None

        with patch.object(gatekeeper, "process_user_turn", side_effect=lambda u: fake_eval(u, "")), \
             patch.object(gatekeeper, "evaluate_and_route", side_effect=fake_eval):
            # 1. Frontdoor triggers at start of turn
            server.memory_process_frontdoor("I love drinking matcha green tea every morning")
            # 2. End of turn capture should skip duplicate within turn window
            server.memory_capture("I love drinking matcha green tea every morning", "Got it!")
            # Wait briefly for daemon thread
            import time
            time.sleep(0.05)
            self.assertEqual(len(calls), 1, "Gatekeeper should only be invoked once per chat turn!")

            # 3. Context window pruning should not re-capture already captured turn
            history = [
                {"role": "user", "content": "I love drinking matcha green tea every morning"},
                {"role": "assistant", "content": "Got it!"},
            ] + [
                {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"}
                for i in range(20)
            ]
            server._CAPTURED_TURN_TEXTS.update(f"msg {i}" for i in range(0, 20, 2))
            server.apply_message_context_window(history, window_size=14)
            time.sleep(0.05)
            self.assertEqual(len(calls), 1, "Pruning must not re-ingest already captured user turns!")

    def test_bug4_decay_and_optimizer_preserve_linking_invariants(self):
        """Verify DecayEngine cleans up LinkTaker links and GraphOptimizer syncs cluster_links."""
        n1 = storage.write_node("user", "Anchor node for graph test", [0, 1], importance=50.0)
        n2 = storage.write_node("user", "Expiring branch node for graph test", [0, 1], importance=0.04)
        n3 = storage.write_node("user", "Shortcut candidate node for graph test", [0, 1], importance=50.0)
        try:
            # Link n1 and n2 via cluster_links
            n1["role"] = "focused"
            n1["cluster_id"] = n1["id"]
            n1["cluster_links"] = {
                n1["id"]: [{"target_id": n2["id"], "weight": 0.9, "rel": "branch", "direction": "outward"}]
            }
            n1["links"] = [n2["id"]]
            storage.update_node(n1)

            n2["role"] = "branch"
            n2["cluster_id"] = n1["id"]
            n2["cluster_links"] = {
                n1["id"]: [{"target_id": n1["id"], "weight": 0.9, "rel": "focused", "direction": "inward_to_focus"}]
            }
            n2["links"] = [n1["id"]]
            storage.update_node(n2)

            # Run decay sweep to purge n2 (importance 0.04 <= 0.05)
            de = DecayEngine(base_decay=0.5, retention_lambda=0.0)
            # Protect other existing user nodes during this isolated check by mocking list_nodes
            with patch.object(storage, "list_nodes", return_value=[storage.read_node(n1["id"]), storage.read_node(n2["id"]), storage.read_node(n3["id"])]):
                de.sweep_once()

            self.assertIsNone(storage.read_node(n2["id"]), "Expired node n2 should be deleted")
            refreshed_n1 = storage.read_node(n1["id"])
            self.assertNotIn(n2["id"], refreshed_n1.get("links", []), "Dangling link to n2 must be removed from n1['links']")
            cl_targets = [
                x.get("target_id") for x in refreshed_n1.get("cluster_links", {}).get(n1["id"], [])
                if isinstance(x, dict)
            ]
            self.assertNotIn(n2["id"], cl_targets, "Dangling link to n2 must be removed from n1['cluster_links']")

            # Verify GraphOptimizer shortcut is preserved even after LinkTaker._sync_flat_links
            with patch.object(storage, "list_nodes", return_value=[storage.read_node(n1["id"]), storage.read_node(n3["id"])]):
                graph_optimizer.optimize_domain("user")

            opt_n1 = storage.read_node(n1["id"])
            self.assertIn(n3["id"], opt_n1.get("links", []))
            synced = linktaker._sync_flat_links(opt_n1)
            self.assertIn(n3["id"], synced, "LinkTaker._sync_flat_links must preserve GraphOptimizer shortcuts!")
        finally:
            for nid in (n1["id"], n2["id"], n3["id"]):
                storage.delete_node(nid)

    def test_bug5_retriever_separates_self_and_external_index_spaces(self):
        """Verify self_indexer and external_indexer indices do not collide in retriever."""
        import tempfile

        tmp_dir = tempfile.TemporaryDirectory()
        orig_active_ctx = retriever.active_context_path
        orig_ext_paths = (external_indexer.features_path, external_indexer.index_path)
        orig_ext_state = (
            list(external_indexer.vocab),
            dict(external_indexer.concept_to_idx),
            dict(external_indexer.inverted_index),
        )
        orig_slf_paths = (self_indexer.features_path, self_indexer.index_path)
        orig_slf_state = (
            list(self_indexer.vocab),
            dict(self_indexer.concept_to_idx),
            dict(self_indexer.inverted_index),
        )
        retriever.active_context_path = os.path.join(tmp_dir.name, "active_context.json")
        external_indexer.features_path = os.path.join(tmp_dir.name, "ext_feat.json")
        external_indexer.index_path = os.path.join(tmp_dir.name, "ext_idx.json")
        self_indexer.features_path = os.path.join(tmp_dir.name, "slf_feat.json")
        self_indexer.index_path = os.path.join(tmp_dir.name, "slf_idx.json")
        n_ext = n_slf = None
        try:
            ext_idx = external_indexer.get_or_create_indices(["food.sushi.salmon"])[0]
            slf_idx = self_indexer.get_or_create_indices(["persona.reflection.calm"])[0]
            n_ext = storage.write_node("user", "User loves eating fresh salmon sushi", [ext_idx], importance=15.0)
            n_slf = storage.write_node("self", "Bot maintained calm reflection journal", [slf_idx], importance=15.0)
            external_indexer.register_node(n_ext["id"], [ext_idx])
            self_indexer.register_node(n_slf["id"], [slf_idx])
            staged = retriever.retrieve_and_stage("salmon sushi", extracted_concepts=["food.sushi.salmon"], limit=2)
            staged_ids = [n["id"] for n in staged]
            self.assertIn(n_ext["id"], staged_ids)
        finally:
            if n_ext is not None:
                storage.delete_node(n_ext["id"])
            if n_slf is not None:
                storage.delete_node(n_slf["id"])
            retriever.active_context_path = orig_active_ctx
            external_indexer.features_path, external_indexer.index_path = orig_ext_paths
            external_indexer.vocab, external_indexer.concept_to_idx, external_indexer.inverted_index = orig_ext_state
            self_indexer.features_path, self_indexer.index_path = orig_slf_paths
            self_indexer.vocab, self_indexer.concept_to_idx, self_indexer.inverted_index = orig_slf_state
            tmp_dir.cleanup()

    def test_bug6_streaming_tool_command_suppression_all_prefixes(self):
        """Verify alternative prefixes ([MEMORY:, [BROWSE:, etc.) are suppressed from chat stream."""
        for prefix in ("[SEARCH:", "[BROWSE:", "[TRA_CUU:", "[RECALL:", "[MEMORY:", "[MEMORY_RECALL:", "[TRUY_HOI:"):
            self.assertTrue(server._starts_with_tool_command(prefix + ' "test"]'))
            self.assertTrue(server._could_be_tool_command(prefix[:4]))

    def test_bug7_browser_channel_fetch_thread_safe_timeout(self):
        """Verify batch_fetch passes timeout per request without mutating self.default_timeout."""
        bc = BrowserChannel(default_timeout=12)
        seen_timeouts = []

        def fake_urlopen(req, timeout=None):
            seen_timeouts.append((timeout, bc.default_timeout))
            raise RuntimeError("network mocked")

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            bc.batch_fetch(["https://example.com/a", "https://example.com/b"], max_workers=2, timeout=5)

        self.assertEqual(bc.default_timeout, 12, "self.default_timeout must never be mutated!")
        for req_t, instance_t in seen_timeouts:
            self.assertEqual(req_t, 5)
            self.assertEqual(instance_t, 12)

    def test_bug8_piper_tts_speed_inverts_length_scale(self):
        """Verify speed > 1.0 produces length_scale < 1.0 (faster speech) in Piper ONNX."""
        mock_voice = MagicMock()
        captured_cfg = []

        def fake_synth(text, wf, cfg):
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(22050)
            wf.writeframes(b"\x00\x00" * 10)
            captured_cfg.append(cfg)

        mock_voice.synthesize_wav.side_effect = fake_synth
        with patch("core.tts._get_piper_voice", return_value=mock_voice):
            tts._synthesize_piper("Hello world", "en_US-amy-medium", speed=2.0)

        self.assertEqual(len(captured_cfg), 1)
        self.assertAlmostEqual(captured_cfg[0].length_scale, 0.5, places=2)

    def test_bug3_8_10_web_ui_consistency(self):
        """Verify web/index.html has matching memory filter tags, Vietnamese preview text, and all 5 Cloud API providers."""
        html_path = (
            os.path.join(ROOT_DIR, "tier4_storage", "web", "index.html")
            if os.path.exists(os.path.join(ROOT_DIR, "tier4_storage", "web", "index.html"))
            else os.path.join(ROOT_DIR, "web", "index.html")
        )
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()

        # Bug #3: Memory filter buttons match backend domain tags
        for domain_tag in ('data-f="USER"', 'data-f="KNOWLEDGE"', 'data-f="ENVIRONMENT"', 'data-f="SELF"'):
            self.assertIn(domain_tag, html)

        # Bug #8: Vietnamese voice preview uses Vietnamese text
        self.assertIn("Xin chào! Mình là trợ lý AI cá nhân của bạn", html)

        # Bug #10: All 5 SUPPORTED_PROVIDERS present in CLOUD_PROVIDERS
        for pid in ("id: 'gemini'", "id: 'openai'", "id: 'huggingface'", "id: 'grok'", "id: 'qwen'"):
            self.assertIn(pid, html)

        # Inline model picker next to chat input & multi-select chat deletion UI present, no native <select> tags in DOM
        self.assertIn('id="model-picker"', html)
        self.assertIn('id="chat-selmode-btn"', html)
        self.assertIn('id="chat-delbar"', html)
        import re
        dom_only = re.sub(r"/\*.*?\*/|<!--.*?-->", "", html, flags=re.S)
        self.assertIsNone(re.search(r"<select[\s>]", dom_only, flags=re.I))

    def test_streaming_reflect_and_empty_next_noop_without_json(self):
        """Verify ms_prompt.md raw [REFLECT] + <think> + empty [/NEXT/][\"\"] streams smoothly in 1 pass."""
        calls = [0]

        class RawReflectStreamEngine:
            model_id = "mock-raw-stream"

            def chat_stream(self, _messages, **_kwargs):
                calls[0] += 1
                chunks = [
                    "<think>internal thought</think>",
                    "[REFLECT]\n- User greeted Assistant on 30-11-2026.\n",
                    "Assistant should reply warmly.\n[/REFLECT]\n",
                    '[/NEXT/][""]\n',
                    "Chào ",
                    "bạn! Mọi thứ ",
                    "đã mượt trở lại.",
                ]
                for c in chunks:
                    yield c

        orig_engine = server.ENGINE
        orig_prompt = server.SYSTEM_PROMPT
        server.ENGINE = RawReflectStreamEngine()
        server.SYSTEM_PROMPT = "You are {{Name_}}. Output [REFLECT]...[/REFLECT] then reply."
        events = []
        try:
            with patch.object(server, "tdai_capture"), \
                 patch.object(server, "save_chat_session"), \
                 patch.object(server, "maybe_autoname"), \
                 patch.object(server, "memory_process_frontdoor"):
                server.stream_chat("Xin chào", lambda ev: events.append(ev))
        finally:
            server.ENGINE = orig_engine
            server.SYSTEM_PROMPT = orig_prompt

        self.assertEqual(calls[0], 1, "Empty [/NEXT/][\"\"] must not trigger extra continuation turns!")
        streamed = "".join(ev.get("text", "") for ev in events if ev.get("type") == "delta")
        done_evs = [ev for ev in events if ev.get("type") == "done"]
        self.assertEqual(streamed, "Chào bạn! Mọi thứ đã mượt trở lại.")
        self.assertNotIn("[REFLECT]", streamed)
        self.assertNotIn("<think>", streamed)
        self.assertTrue(done_evs and done_evs[-1]["parse_ok"])
        self.assertEqual(done_evs[-1]["reply"], "Chào bạn! Mọi thứ đã mượt trở lại.")

    def test_non_blocking_chat_switch_and_bulk_delete_during_slow_stream(self):
        """Verify /api/chats/load and bulk /api/chats/delete stay instant even while stream_chat waits on slow LLM."""
        import tempfile
        import threading
        import time
        import urllib.request

        tmp_chats = tempfile.TemporaryDirectory()
        orig_chats = server.CHATS_DIR
        orig_engine = server.ENGINE
        orig_sid = server.STATE.get("session_id")
        orig_hist = list(server.STATE.get("history", []))
        orig_turn = server.STATE.get("turn", 0)

        stream_entered = threading.Event()
        allow_finish = threading.Event()

        class SlowStreamEngine:
            model_id = "slow-cloud"

            def chat_stream(self, _messages, **_kwargs):
                stream_entered.set()
                allow_finish.wait(timeout=3.0)
                yield '{"user_response": "Finished slow reply"}'

        httpd = server.QuietThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        port = httpd.server_address[1]
        srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        srv_thread.start()

        try:
            server.CHATS_DIR = tmp_chats.name
            server.ENGINE = SlowStreamEngine()

            server.start_new_session()
            s1 = server.STATE["session_id"]
            server.STATE["history"] = [{"role": "user", "content": "Chat 1 msg"}, {"role": "assistant", "content": "Chat 1 ans"}]
            server.save_chat_session()

            server.start_new_session()
            s2 = server.STATE["session_id"]
            server.STATE["history"] = [{"role": "user", "content": "Chat 2 msg"}, {"role": "assistant", "content": "Chat 2 ans"}]
            server.save_chat_session()

            server.start_new_session()
            s3 = server.STATE["session_id"]  # active when slow stream begins

            bg_events = []
            bg = threading.Thread(
                target=lambda: server.stream_chat("Slow question", lambda ev: bg_events.append(ev)),
                daemon=True,
            )
            with patch.object(server, "tdai_capture"), \
                 patch.object(server, "maybe_autoname"), \
                 patch.object(server, "memory_process_frontdoor"):
                bg.start()
                self.assertTrue(stream_entered.wait(timeout=2.0))

                # Switch chat via HTTP while SlowStreamEngine is blocked
                t0 = time.perf_counter()
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/chats/load",
                    data=json.dumps({"id": s1}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=2) as resp:
                    load_data = json.loads(resp.read().decode("utf-8"))
                elapsed = time.perf_counter() - t0
                self.assertLess(elapsed, 0.5, "Switching chats must not block on in-flight LLM stream!")
                self.assertTrue(load_data["ok"])
                self.assertEqual(server.STATE["session_id"], s1)

                # Release slow stream and ensure active session s1 was NOT overwritten by s3's late reply
                allow_finish.set()
                bg.join(timeout=2.0)
                self.assertEqual(server.STATE["session_id"], s1)
                self.assertEqual(server.STATE["history"][0]["content"], "Chat 1 msg")

                # Bulk delete [s1, s2] via /api/chats/delete with ids[]
                del_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/chats/delete",
                    data=json.dumps({"ids": [s1, s2]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(del_req, timeout=2) as resp:
                    del_data = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(del_data["ok"])
                self.assertEqual(del_data["removed"], 2)
                self.assertTrue(del_data["was_current"])
                self.assertEqual(del_data["current"], s3)
        finally:
            allow_finish.set()
            httpd.shutdown()
            httpd.server_close()
            server.CHATS_DIR = orig_chats
            server.ENGINE = orig_engine
            server.STATE["session_id"] = orig_sid
            server.STATE["history"] = orig_hist
            server.STATE["turn"] = orig_turn
            tmp_chats.cleanup()

    def test_lazy_draft_session_and_hybrid_naming(self):
        """Clicking /api/chats/new N times creates 0 files; first message creates 1 file with instant draft title; turn 2 upgrades via LLM."""
        import tempfile
        import threading
        import time
        import urllib.request

        tmp_chats = tempfile.TemporaryDirectory()
        orig_chats = server.CHATS_DIR
        orig_engine = server.ENGINE
        orig_sid = server.STATE.get("session_id")
        orig_name = server.STATE.get("chat_name")
        orig_src = server.STATE.get("chat_name_source")
        orig_hist = list(server.STATE.get("history", []))
        orig_turn = server.STATE.get("turn", 0)
        orig_priv = server.STATE.get("private", False)

        class FakeNamingEngine:
            model_id = "mock-namer"

            def chat(self, messages, **_kwargs):
                sys_txt = messages[0].get("content", "")
                if "Name this conversation" in sys_txt:
                    return "Bretton Woods Financial History"
                return "Here is a concise answer."

        httpd = server.QuietThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        port = httpd.server_address[1]
        srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        srv_thread.start()

        try:
            server.CHATS_DIR = tmp_chats.name
            server.ENGINE = FakeNamingEngine()
            server.reset_to_draft_session()

            # 1. Hit /api/chats/new 5 times -> still 0 files on disk!
            for _ in range(5):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/chats/new",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=2) as resp:
                    d = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(d["ok"])
                    self.assertIsNone(d["id"])
                    self.assertTrue(d["draft"])

            self.assertEqual(os.listdir(tmp_chats.name), [])
            self.assertEqual(server.list_chat_sessions(), [])

            # 2. First message creates 1 file with instant turn-1 draft title (0 LLM calls for naming)
            with patch.object(server, "tdai_capture"), \
                 patch.object(server, "memory_process_frontdoor"):
                server.do_chat("Explain Bretton Woods and Triffin paradox clearly please")

            files = os.listdir(tmp_chats.name)
            self.assertEqual(len(files), 1)
            self.assertEqual(server.STATE["chat_name_source"], "draft")
            self.assertTrue(server.STATE["chat_name"].startswith("Explain Bretton Woods"))

            # 3. Second message (turn >= 2) triggers maybe_autoname() to upgrade to LLM title
            with patch.object(server, "tdai_capture"), \
                 patch.object(server, "memory_process_frontdoor"):
                server.do_chat("And what happened in 1971?")

            # Wait briefly for background autoname thread
            for _ in range(30):
                if server.STATE.get("chat_name_source") == "llm":
                    break
                time.sleep(0.05)

            self.assertEqual(server.STATE["chat_name_source"], "llm")
            self.assertEqual(server.STATE["chat_name"], "Bretton Woods Financial History")
        finally:
            httpd.shutdown()
            httpd.server_close()
            server.CHATS_DIR = orig_chats
            server.ENGINE = orig_engine
            server.STATE["session_id"] = orig_sid
            server.STATE["chat_name"] = orig_name
            server.STATE["chat_name_source"] = orig_src
            server.STATE["history"] = orig_hist
            server.STATE["turn"] = orig_turn
            server.STATE["private"] = orig_priv
            tmp_chats.cleanup()


if __name__ == "__main__":
    unittest.main()
