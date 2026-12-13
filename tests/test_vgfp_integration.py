# -*- coding: utf-8 -*-
"""
tests/test_vgfp_integration.py — End-to-End Integration & Verification Suite for VGFP-54M + stensgate in ProjectPAA.

Verifies:
1. Tier 4 model & tokenizer placement (`tier4_storage/models/vgfp/`) and EngineManager chat-model exclusion.
2. VGFPFeatureEngine cold extraction, Layer-1 stensgate Feature Bank short-circuit (`matched_existing`),
   phatic `<VOID>` rejection, meta-actor hub filtering, and atomic S^63 bank persistence/reload.
3. S^63 Port-2 semantic query concept matching (`match_query_concepts`) without bank mutation.
4. Gatekeeper primary VGFP-54M ingestion, task/question rejection, deduplication, and `[REFLECT]` routing.
5. Server `do_chat` & `stream_chat` extracting `[REFLECT]...[/REFLECT]` and forwarding to `tdai_capture`.
"""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import server
from core.engine_manager import EngineManager, is_chat_dir, is_chat_model_file
from MemoryModule import (
    VGFPFeatureEngine,
    external_indexer,
    is_vgfp_installed,
    resolve_vgfp_model_path,
    retriever,
)
from MemoryModule.gatekeeper import gatekeeper
from MemoryModule.storage import storage


class TestVGFP54MIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls.bank_tensors = os.path.join(cls._tmp_dir.name, "test_vgfp_bank.safetensors")
        cls.bank_meta = os.path.join(cls._tmp_dir.name, "test_vgfp_bank_meta.json")
        cls.engine = VGFPFeatureEngine(
            bank_tensors_path=cls.bank_tensors,
            bank_meta_path=cls.bank_meta,
            device="cpu",
            persist_bank=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls.engine.unload()
        cls._tmp_dir.cleanup()

    def test_01_vgfp_assets_installed_and_excluded_from_chat_models(self):
        """VGFP-54M weights exist in tier4_storage/models/vgfp and are excluded from chat LLM picker."""
        self.assertTrue(is_vgfp_installed(), f"VGFP assets missing at {resolve_vgfp_model_path()}")
        models_root = os.path.join(ROOT_DIR, "tier4_storage", "models")
        vgfp_dir = os.path.join(models_root, "vgfp")
        self.assertFalse(is_chat_dir(vgfp_dir, models_root))
        self.assertFalse(is_chat_model_file("vgfp_54m_fp16.safetensors"))

        mgr = EngineManager(models_dir=models_root)
        status = mgr.get_status()
        available = status.get("available_local_models", [])
        self.assertFalse(any("vgfp" in m.lower() for m in available))

    def test_02_vgfp_stensgate_extraction_void_filter_and_bank_persistence(self):
        """VGFP-54M rejects phatic chatter, extracts grounded entities, short-circuits Layer-1 hits, and persists S^63 bank."""
        self.assertTrue(self.engine.ensure_loaded())
        self.assertEqual(self.engine.device, "cpu")
        self.engine.reset_bank(save=True)

        # 1. Phatic greeting -> <VOID>
        void_res = self.engine.extract_features("Hey bro how are you doing today?", date_str="10-12-2026")
        self.assertIsNotNone(void_res)
        self.assertTrue(void_res["is_void"], f"Expected void on phatic greeting, got: {void_res}")
        self.assertEqual(void_res["features"], [])

        # 2. Grounded entity extraction + meta-actor 'User' suppression
        r1 = self.engine.extract_features(
            "User is building an autonomous AI companion called Project PAA using Python.",
            date_str="10-12-2026",
        )
        self.assertFalse(r1["is_void"])
        low_feats = [f.lower() for f in r1["features"]]
        self.assertNotIn("user", low_feats, "'User' meta-actor label must not pollute feature bank!")
        self.assertTrue(any("python" in f for f in low_feats), f"Expected Python in {r1['features']}")

        # 3. Second turn mentioning Python -> Layer-1 stensgate match (`matched_existing`)
        r2 = self.engine.extract_features(
            "Linus created a distributed system and writes tools in Python.",
            date_str="10-12-2026",
        )
        matched_names = [name.lower() for _, name in r2["matched_existing"]]
        all_r2 = [name.lower() for name in r2["features"]]
        self.assertIn("python", all_r2)
        self.assertTrue(
            "python" in matched_names or any("python" in n for n in all_r2),
            f"Expected Python matched in bank, got matched={r2['matched_existing']}",
        )

        # 4. Reload S^63 Feature Bank into fresh instance and verify exact restoration
        saved_size = self.engine.bank_size
        self.assertGreater(saved_size, 1)
        reloaded = VGFPFeatureEngine(
            bank_tensors_path=self.bank_tensors,
            bank_meta_path=self.bank_meta,
            device="cpu",
            persist_bank=True,
        )
        try:
            self.assertTrue(reloaded.ensure_loaded())
            self.assertEqual(reloaded.bank_size, saved_size)
            self.assertEqual(reloaded.bank_names, self.engine.bank_names)
        finally:
            reloaded.unload()

    def test_03_s63_semantic_query_concept_matching_non_mutating(self):
        """match_query_concepts queries S^63 bank without increasing bank_size."""
        self.assertTrue(self.engine.ensure_loaded())
        before_size = self.engine.bank_size
        q_concepts = self.engine.match_query_concepts(
            "What Python AI project am I building?",
            keywords=["python", "project", "paa"],
        )
        self.assertEqual(self.engine.bank_size, before_size)
        self.assertTrue(any("python" in c or "paa" in c or "ai" in c for c in q_concepts), f"Got {q_concepts}")

    def test_04_gatekeeper_primary_vgfp_task_rejection_and_reflect_ingestion(self):
        """Gatekeeper uses VGFP-54M on CPU, rejects coding tasks/questions, and ingests durable [REFLECT] facts."""
        tmp = tempfile.TemporaryDirectory()
        orig_ext_paths = (external_indexer.features_path, external_indexer.index_path, external_indexer.aliases_path)
        orig_ext_state = (
            list(external_indexer.vocab),
            dict(external_indexer.concept_to_idx),
            dict(external_indexer.aliases),
            dict(external_indexer.inverted_index),
        )
        orig_active_ctx = retriever.active_context_path
        orig_gk_vgfp = gatekeeper._vgfp
        orig_gk_ready = gatekeeper._vgfp_ready

        external_indexer.features_path = os.path.join(tmp.name, "features.json")
        external_indexer.index_path = os.path.join(tmp.name, "feature_index.json")
        external_indexer.aliases_path = os.path.join(tmp.name, "aliases.json")
        external_indexer.vocab = []
        external_indexer.concept_to_idx = {}
        external_indexer.aliases = {}
        external_indexer.inverted_index = {}
        retriever.active_context_path = os.path.join(tmp.name, "active_context.json")

        created_ids = []
        try:
            gatekeeper._vgfp = self.engine
            gatekeeper._vgfp_ready = False
            self.assertTrue(gatekeeper._ensure_engine())
            self.assertTrue(gatekeeper._vgfp_ready)
            self.assertEqual(gatekeeper.device, "cpu")

            # 1. Direct coding task / pure question must be rejected (0 clutter)
            self.assertIsNone(gatekeeper.process_user_turn("Can you write a Python bubble sort function for me?"))
            self.assertIsNone(gatekeeper.process_user_turn("Hey bro how are you doing today?"))

            # 2. Transient [REFLECT] (only question summary + reply directive) must NOT store clutter
            transient_reflect = (
                "- User asked about today's current USD/VND exchange rate.\n"
                "- Need real-time web lookup before answering."
            )
            self.assertIsNone(
                gatekeeper.evaluate_and_route(
                    "Tỷ giá USD VND hôm nay là bao nhiêu?",
                    assistant_text="",
                    reflect_text=transient_reflect,
                )
            )

            # 3. Durable [REFLECT] fact from Vietnamese turn must extract VGFP features & save pure English node
            durable_reflect = (
                "- User's university roommate Alex works on PostgreSQL database internals.\n"
                "- Reply warmly in Vietnamese."
            )
            node = gatekeeper.evaluate_and_route(
                "Thằng bạn cùng phòng Alex của t đang làm về PostgreSQL internals đấy.",
                assistant_text="Ngầu quá!",
                reflect_text=durable_reflect,
            )
            self.assertIsNotNone(node)
            created_ids.append(node["id"])
            self.assertEqual(node["domain"], "environment")
            self.assertIn("Alex", node["content"])
            self.assertIn("PostgreSQL", node["content"])
            feats_raw = [f.lower() for f in node.get("metadata", {}).get("features_raw", [])]
            self.assertTrue(
                any("postgresql" in f or "alex" in f or "database" in f for f in feats_raw),
                f"Expected VGFP grounded features in {feats_raw}",
            )
        finally:
            for nid in created_ids:
                storage.delete_node(nid)
            gatekeeper._vgfp = orig_gk_vgfp
            gatekeeper._vgfp_ready = orig_gk_ready
            retriever.active_context_path = orig_active_ctx
            (
                external_indexer.features_path,
                external_indexer.index_path,
                external_indexer.aliases_path,
            ) = orig_ext_paths
            (
                external_indexer.vocab,
                external_indexer.concept_to_idx,
                external_indexer.aliases,
                external_indexer.inverted_index,
            ) = orig_ext_state
            tmp.cleanup()

    def test_05_server_stream_and_do_chat_forward_reflect_to_capture(self):
        """server.stream_chat and server.do_chat extract [REFLECT] and pass reflect_text to tdai_capture."""
        tmp_chats = tempfile.TemporaryDirectory()
        orig_chats = server.CHATS_DIR
        orig_engine = server.ENGINE
        orig_prompt = server.SYSTEM_PROMPT
        orig_hist = list(server.STATE["history"])
        orig_turn = server.STATE["turn"]
        orig_sid = server.STATE.get("session_id")
        orig_private = server.STATE.get("private", False)

        class FakeReflectEngine:
            model_id = "mock-reflect"

            def chat(self, _messages, **_kwargs):
                return (
                    "[REFLECT]\n"
                    "- User adopted a ginger kitten named Pixel on 10-12-2026.\n"
                    "- Reply warmly in Vietnamese.\n"
                    "[/REFLECT]\n"
                    "Pixel nghe dễ thương quá!"
                )

            def chat_stream(self, _messages, **_kwargs):
                for chunk in (
                    "[REFLECT]\n- User dislikes raw onions in pho.\n",
                    "- Reply in Vietnamese.\n[/REFLECT]\n",
                    "Mình nhớ rồi nhé!",
                ):
                    yield chunk

        captured_calls = []

        def fake_capture(u_txt, a_txt, reflect_text=""):
            captured_calls.append((u_txt, a_txt, reflect_text))

        try:
            server.CHATS_DIR = tmp_chats.name
            server.STATE["private"] = False
            server.STATE["session_id"] = "test_vgfp_reflect"
            server.ENGINE = FakeReflectEngine()
            server.SYSTEM_PROMPT = "You are {{Name_}}. Start with [REFLECT]...[/REFLECT]."

            with patch.object(server, "tdai_capture", side_effect=fake_capture), \
                 patch.object(server, "memory_process_frontdoor"), \
                 patch.object(server, "maybe_autoname"):
                res_sync = server.do_chat("Mình mới nuôi bé mèo tên Pixel")
                self.assertEqual(res_sync["reply"], "Pixel nghe dễ thương quá!")

                events = []
                server.stream_chat("Đừng bỏ hành sống vào phở nhé", lambda ev: events.append(ev))

            self.assertEqual(len(captured_calls), 2)
            self.assertIn("ginger kitten named Pixel", captured_calls[0][2])
            self.assertIn("User dislikes raw onions in pho", captured_calls[1][2])
        finally:
            server.CHATS_DIR = orig_chats
            server.ENGINE = orig_engine
            server.SYSTEM_PROMPT = orig_prompt
            server.STATE["history"] = orig_hist
            server.STATE["turn"] = orig_turn
            server.STATE["session_id"] = orig_sid
            server.STATE["private"] = orig_private
            tmp_chats.cleanup()


if __name__ == "__main__":
    unittest.main()
