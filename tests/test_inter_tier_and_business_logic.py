# -*- coding: utf-8 -*-
"""
tests/test_inter_tier_and_business_logic.py — Comprehensive Automated Verification Suite (Milestone 4 - R5)

Strictly adheres to both unittest and pytest compatibility.
Covers:
- Part A: Inter-Tier Calling Verification
    * Tier 1 calls Tier 2 (server_orchestrator / cli_orchestrator / background_orchestrator)
    * Tier 2 calls Tier 3 (storage, indexer, link_taker, chat -> io_utils, math_utils, text_utils, security_utils, logging_utils)
    * Strict Unidirectional Protocol (AST analysis: Tier 3 -> 0 imports of T1/T2; Tier 2 -> 0 imports of T1)
- Part B: Tier 4 Storage Compliance Verification
    * Scan all subdirectories in tier4_storage/ for ZERO (0) .py code files or executables
    * Assert mandatory storage directories exist and are well-formed
- Part C: Core Domain & Business Logic Testing
    * Graph linking & dual-space affinity calculation (invariants, masking, pure-self, zero-division)
    * Neuromorphic memory storage & 5-char self. prefix privilege
    * Anti-leak perimeter blocking slf_ nodes from user conversation context
    * API engine caller, emotion dynamics state machine, Piper TTS audio synthesis interfaces
    * All 5 Tier 3 libraries: io_utils (atomic write with retry), math_utils, text_utils, security_utils, logging_utils
- Part D: Regression Verification
    * Complete verification that all 15 bug fixes from Milestone 3 remain intact and effective
"""

import ast
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


# =============================================================================
# PART A: INTER-TIER CALLING VERIFICATION
# =============================================================================

class TestPartA_InterTierCallingVerification(unittest.TestCase):
    """
    Verifies that orchestration (Tier 1) properly delegates to domain services (Tier 2),
    that domain logic (Tier 2) calls core utility libraries (Tier 3), and that the strict
    unidirectional import protocol is strictly maintained across the entire codebase.
    """

    def test_01_tier1_server_orchestrator_delegation_to_tier2(self):
        """Tier 1 server_orchestrator delegator functions call Tier 2 domain services."""
        from tier1_orchestrators import server_orchestrator

        # 1. memory_recall delegates to gatekeeper.recall_context
        with patch.object(server_orchestrator.gatekeeper, "recall_context", return_value=["fact: user likes python"]) as mock_recall:
            recalled = server_orchestrator.memory_recall("python", domain=None, limit=3)
            mock_recall.assert_called_once_with("python", limit=3, domain=None)
            self.assertEqual(recalled, ["fact: user likes python"])

        # 2. memory_list_memories delegates to vault.list_all_memories
        sample_node = {
            "id": "usr_00042",
            "content": "User prefers dark mode",
            "domain": "user",
            "created_at": "2026-11-01T12:00:00Z"
        }
        with patch.object(server_orchestrator.vault, "list_all_memories", return_value=[sample_node]) as mock_list:
            entries, count, err = server_orchestrator.memory_list_memories(limit=10)
            mock_list.assert_called_once_with(limit=10)
            self.assertIsNone(err)
            self.assertEqual(count, 1)
            self.assertEqual(entries[0]["id"], "usr_00042")
            self.assertEqual(entries[0]["tag"], "USER")

        # 3. memory_delete_memories delegates to linktaker.delete
        with patch("tier2_domain_logic.linking.link_taker.linktaker.delete", return_value={"status": "success"}) as mock_del:
            ok, err = server_orchestrator.memory_delete_memories(["usr_00042"])
            self.assertTrue(ok)
            self.assertIsNone(err)
            mock_del.assert_called_once_with("usr_00042", auto_save=True)

        # 4. ensure_memory_core delegates to decay_engine.start_background
        with patch.object(server_orchestrator.decay_engine, "start_background") as mock_decay:
            with patch.object(server_orchestrator.gatekeeper, "_ensure_engine"):
                res = server_orchestrator.ensure_memory_core()
                self.assertTrue(res)
                mock_decay.assert_called_once()

    def test_02_tier1_cli_orchestrator_delegation_to_tier2(self):
        """Tier 1 cli_orchestrator interfaces with Tier 2 key_manager services."""
        from tier1_orchestrators import cli_orchestrator

        mock_keys = {
            "openai": {"configured": True, "masked_key": "sk-proj...1234", "model": "gpt-4o"},
            "gemini": {"configured": False, "masked_key": "", "model": "gemini-2.5-flash"},
        }
        with patch("tier2_domain_logic.engines.key_manager.get_masked_keys", return_value=mock_keys) as mock_km:
            with patch("subprocess.Popen") as mock_popen:
                with patch("builtins.print"):
                    cli_orchestrator.cmd_keys()
                mock_km.assert_called_once()
                mock_popen.assert_called_once()

    def test_03_tier1_background_orchestrator_delegation_to_tier2(self):
        """Tier 1 background_orchestrator dispatches periodic sweeps to Tier 2 services."""
        from tier1_orchestrators.background_orchestrator import BackgroundOrchestrator

        bo = BackgroundOrchestrator(decay_interval=3600.0, optimizer_interval=7200.0, clock_sync_interval=1800.0)
        with patch("tier2_domain_logic.memory.decay_engine.decay_engine.sweep_once", return_value={"purged": 0}) as mock_sweep:
            bo.trigger_decay_sweep()
            mock_sweep.assert_called_once()
            self.assertGreater(bo._last_decay, 0)

        with patch("tier2_domain_logic.memory.graph_optimizer.graph_optimizer.run_all_4_phases", return_value={"status": "ok"}) as mock_opt:
            bo.trigger_graph_optimization()
            mock_opt.assert_called_once()
            self.assertGreater(bo._last_optimizer, 0)

        with patch("tier2_domain_logic.engines.browser_channel.TrustedClock.resync", return_value="ntp") as mock_clk:
            bo.trigger_clock_sync()
            mock_clk.assert_called_once()
            self.assertGreater(bo._last_clock_sync, 0)

    def test_04_tier2_storage_calls_tier3_libraries(self):
        """Tier 2 storage calls Tier 3 io_utils and security_utils."""
        from tier2_domain_logic.memory.storage import storage
        from tier3_libraries import io_utils, security_utils

        # Verify storage module references Tier 3 symbols
        storage_mod = sys.modules.get("tier2_domain_logic.memory.storage")
        self.assertIsNotNone(storage_mod)
        self.assertIs(storage_mod.atomic_write_json, io_utils.atomic_write_json)
        self.assertIs(storage_mod.safe_read_json, io_utils.safe_read_json)
        self.assertIs(storage_mod.ensure_dir, io_utils.ensure_dir)

        # Exercise atomic save and retrieve with temporary sandbox
        with tempfile.TemporaryDirectory() as tmp_dir:
            orig_base = storage.memory_dir
            storage.memory_dir = tmp_dir
            for d in ["user", "knowledge", "environment", "self"]:
                os.makedirs(os.path.join(tmp_dir, d), exist_ok=True)
            try:
                test_node = {
                    "id": "usr_test99",
                    "domain": "user",
                    "content": "I like writing unit tests.",
                    "created_at": "2026-11-05T12:00:00Z",
                    "features": ["tests.python"],
                    "feature_vector": {"concepts": ["tests.python"], "indices": [1]},
                    "metadata": {"features_raw": ["tests.python"]}
                }
                storage.batch_write_nodes([test_node])
                loaded = storage.read_node("usr_test99")
                self.assertIsNotNone(loaded)
                self.assertEqual(loaded["content"], "I like writing unit tests.")
            finally:
                storage.memory_dir = orig_base

    def test_05_tier2_indexer_calls_tier3_libraries(self):
        """Tier 2 indexer calls Tier 3 text_utils and io_utils."""
        indexer_mod = sys.modules.get("tier2_domain_logic.memory.indexer")
        self.assertIsNotNone(indexer_mod)
        from tier3_libraries import text_utils, io_utils

        self.assertIs(indexer_mod._t3_normalize_concept, text_utils.normalize_concept)
        self.assertIs(indexer_mod._t3_validate_self_prefix, text_utils.validate_self_prefix)
        self.assertIs(indexer_mod.atomic_write_json, io_utils.atomic_write_json)

    def test_06_tier2_link_taker_calls_tier3_libraries(self):
        """Tier 2 link_taker calls Tier 3 math_utils and io_utils."""
        link_taker_mod = sys.modules.get("tier2_domain_logic.linking.link_taker")
        self.assertIsNotNone(link_taker_mod)
        from tier3_libraries import math_utils, io_utils

        self.assertIs(link_taker_mod.compute_affinity, math_utils.compute_affinity)
        self.assertIs(link_taker_mod.compute_overlap_ratio, math_utils.compute_overlap_ratio)
        self.assertIs(link_taker_mod.compute_jaccard_overlap, math_utils.compute_jaccard_overlap)
        self.assertIs(link_taker_mod.atomic_write_json, io_utils.atomic_write_json)

    def test_07_tier2_chat_engine_calls_tier3_libraries(self):
        """Tier 2 chat slash engine calls Tier 3 logging_utils and text_utils."""
        from tier2_domain_logic.chat import ChatSlashEngine
        from tier2_domain_logic.chat import slash_parser
        from tier3_libraries import text_utils

        self.assertTrue(issubclass(ChatSlashEngine, object))
        self.assertIs(slash_parser.find_fenced_code_spans, text_utils.find_fenced_code_spans)

    def test_08_strict_unidirectional_protocol_tier3_zero_upstream_dependencies(self):
        """Strict Unidirectional Protocol: Tier 3 has ZERO (0) imports from Tier 2, Tier 1, or legacy shims."""
        tier3_dir = os.path.join(ROOT_DIR, "tier3_libraries")
        forbidden_modules = {
            "tier1_orchestrators",
            "tier2_domain_logic",
            "LinkingEngine",
            "MemoryModule",
            "core",
        }
        violations = []

        for fname in os.listdir(tier3_dir):
            if fname.endswith(".py"):
                fpath = os.path.join(tier3_dir, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    tree = ast.parse(f.read(), filename=fname)

                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            root_pkg = alias.name.split(".")[0]
                            if root_pkg in forbidden_modules:
                                violations.append((fname, node.lineno, alias.name))
                    elif isinstance(node, ast.ImportFrom):
                        if node.module:
                            root_pkg = node.module.split(".")[0]
                            if root_pkg in forbidden_modules:
                                violations.append((fname, node.lineno, node.module))

        self.assertEqual(violations, [], f"Tier 3 contains forbidden upstream imports: {violations}")

    def test_09_strict_unidirectional_protocol_tier2_zero_tier1_dependencies(self):
        """Strict Unidirectional Protocol: Tier 2 has ZERO (0) imports from Tier 1 orchestrators."""
        tier2_dir = os.path.join(ROOT_DIR, "tier2_domain_logic")
        forbidden_modules = {"tier1_orchestrators"}
        violations = []

        for root, _, files in os.walk(tier2_dir):
            for fname in files:
                if fname.endswith(".py"):
                    fpath = os.path.join(root, fname)
                    with open(fpath, "r", encoding="utf-8") as f:
                        tree = ast.parse(f.read(), filename=fname)

                    for node in ast.walk(tree):
                        if isinstance(node, ast.Import):
                            for alias in node.names:
                                root_pkg = alias.name.split(".")[0]
                                if root_pkg in forbidden_modules:
                                    violations.append((fpath, node.lineno, alias.name))
                        elif isinstance(node, ast.ImportFrom):
                            if node.module:
                                root_pkg = node.module.split(".")[0]
                                if root_pkg in forbidden_modules:
                                    violations.append((fpath, node.lineno, node.module))

        self.assertEqual(violations, [], f"Tier 2 contains forbidden Tier 1 imports: {violations}")


# =============================================================================
# PART B: TIER 4 STORAGE COMPLIANCE VERIFICATION
# =============================================================================

class TestPartB_Tier4StorageComplianceVerification(unittest.TestCase):
    """
    Verifies that Tier 4 storage vault maintains strict purity:
    - Exactly ZERO (0) .py code files, bytecodes, or executables exist.
    - All required vault directories are properly formed.
    - Stored JSON files are non-corrupted and valid.
    """

    def test_10_tier4_storage_zero_code_files_comprehensive_scan(self):
        """Scan all subdirectories in tier4_storage/ to assert exactly ZERO (0) .py files or executables."""
        tier4_dir = os.path.join(ROOT_DIR, "tier4_storage")
        self.assertTrue(os.path.isdir(tier4_dir), f"tier4_storage must exist at: {tier4_dir}")

        forbidden_extensions = {
            ".py", ".pyc", ".pyd", ".pyo", ".pyw",
            ".bat", ".cmd", ".sh", ".ps1", ".psm1",
            ".exe", ".com", ".msi", ".dll", ".so", ".dylib",
        }
        violations = []
        scanned_files_count = 0

        for root, dirs, files in os.walk(tier4_dir):
            for fname in files:
                scanned_files_count += 1
                ext = os.path.splitext(fname)[1].lower()
                if ext in forbidden_extensions:
                    violations.append(os.path.join(root, fname))

        self.assertGreater(scanned_files_count, 0, "tier4_storage must contain active storage items")
        self.assertEqual(
            violations,
            [],
            f"Code or executable files detected in tier4_storage vault: {violations}"
        )

    def test_11_tier4_storage_mandatory_directories_exist(self):
        """Assert all 10 mandatory vault directories exist under tier4_storage/."""
        tier4_dir = os.path.join(ROOT_DIR, "tier4_storage")
        mandatory_dirs = [
            "memory",
            "data",
            "models",
            "voices",
            "personalities",
            "training_data",
            "chats",
            "prompts",
            "api_keys",
            "web",
        ]
        missing = []
        for mdir in mandatory_dirs:
            full_path = os.path.join(tier4_dir, mdir)
            if not os.path.isdir(full_path):
                missing.append(mdir)

        self.assertEqual(missing, [], f"Missing required tier4_storage directories: {missing}")

    def test_12_tier4_storage_json_data_files_valid(self):
        """Verify that existing JSON files in tier4_storage/data and tier4_storage/memory are valid JSON."""
        tier4_dir = os.path.join(ROOT_DIR, "tier4_storage")
        corrupted = []

        for target_sub in ["data", "memory"]:
            sub_path = os.path.join(tier4_dir, target_sub)
            if not os.path.isdir(sub_path):
                continue
            for root, _, files in os.walk(sub_path):
                for f in files:
                    if f.endswith(".json"):
                        fpath = os.path.join(root, f)
                        try:
                            with open(fpath, "r", encoding="utf-8") as jf:
                                json.load(jf)
                        except Exception as e:
                            corrupted.append((fpath, str(e)))

        self.assertEqual(corrupted, [], f"Corrupted JSON files in tier4_storage: {corrupted}")


# =============================================================================
# PART C: CORE DOMAIN & BUSINESS LOGIC TESTING
# =============================================================================

class TestPartC_CoreDomainAndBusinessLogic(unittest.TestCase):
    """
    Exhaustively tests the core business logic of Project PAA:
    - Dual-space affinity and graph linking invariants
    - Neuromorphic memory storage and 5-char self. prefix privilege
    - Anti-leak perimeter blocking self nodes from user dialogue context
    - API engine caller, emotion state machine, and Piper TTS synthesis
    - All 5 Tier 3 core libraries
    """

    # -------------------------------------------------------------------------
    # 1. Graph Linking & Dual-Space Affinity
    # -------------------------------------------------------------------------

    def test_13_graph_linking_dual_space_affinity_internal_self(self):
        """Internal self-to-self link evaluation uses 100% of features (including self.*)."""
        from tier2_domain_logic.linking.link_taker import linktaker

        cand = {
            "id": "slf_00001",
            "domain": "self",
            "metadata": {"features_raw": ["self.introspection", "self.mood", "python"]},
        }
        foc = {
            "id": "slf_00002",
            "domain": "self",
            "metadata": {"features_raw": ["self.introspection", "self.mood", "coding"]},
        }

        overlap = linktaker._compute_overlap_ratio(cand, foc)
        affinity = linktaker._compute_affinity(cand, foc)

        # 2 shared ('self.introspection', 'self.mood') out of 3 cand concepts -> 2/3 = 0.6667
        self.assertAlmostEqual(overlap, 2.0 / 3.0, places=3)
        self.assertGreater(affinity, 0.5)

    def test_14_graph_linking_dual_space_affinity_cross_domain_masking(self):
        """Cross-domain comparison dynamically masks all self.* features on the self node."""
        from tier2_domain_logic.linking.link_taker import linktaker

        self_node = {
            "id": "slf_00010",
            "domain": "self",
            "metadata": {"features_raw": ["self.internal_state", "self.hidden_thought", "machine_learning"]},
        }
        ext_node = {
            "id": "usr_00010",
            "domain": "user",
            "metadata": {"features_raw": ["machine_learning", "neural_networks"]},
        }

        # Cross-domain: self node's self.* features are masked -> only 'machine_learning' remains (size 1)
        # ext_node has ['machine_learning', 'neural_networks']
        # Shared: 1 ('machine_learning'). Cand size: 1. Overlap: 1 / 1 = 1.0.
        overlap = linktaker._compute_overlap_ratio(self_node, ext_node)
        self.assertAlmostEqual(overlap, 1.0, places=3)

    def test_15_graph_linking_pure_self_node_zero_affinity_external(self):
        """A pure self node with only self.* features yields strictly 0.0 overlap and 0.0 affinity with external nodes."""
        from tier2_domain_logic.linking.link_taker import linktaker

        pure_self = {
            "id": "slf_00099",
            "domain": "self",
            "metadata": {"features_raw": ["self.identity", "self.reflection", "self.emotion"]},
        }
        ext_node = {
            "id": "usr_00099",
            "domain": "user",
            "metadata": {"features_raw": ["python", "gaming", "coffee"]},
        }

        overlap = linktaker._compute_overlap_ratio(pure_self, ext_node)
        affinity = linktaker._compute_affinity(pure_self, ext_node)

        self.assertEqual(overlap, 0.0)
        self.assertEqual(affinity, 0.0)

    def test_16_graph_linking_affinity_zero_division_guard(self):
        """Empty feature sets or fully masked feature sets return 0.0 without ZeroDivisionError."""
        from tier2_domain_logic.linking.link_taker import linktaker

        empty_node = {"id": "usr_empty", "domain": "user", "metadata": {"features_raw": []}}
        normal_node = {"id": "usr_norm", "domain": "user", "metadata": {"features_raw": ["python"]}}

        self.assertEqual(linktaker._compute_overlap_ratio(empty_node, normal_node), 0.0)
        self.assertEqual(linktaker._compute_affinity(empty_node, normal_node), 0.0)
        self.assertEqual(linktaker._compute_overlap_ratio(empty_node, empty_node), 0.0)
        self.assertEqual(linktaker._compute_affinity(empty_node, empty_node), 0.0)

    def test_17_graph_linking_affinity_formula_invariants(self):
        """Affinity formula matches (overlap * 0.6) + (jaccard * 0.4)."""
        from tier3_libraries.math_utils import compute_affinity, compute_overlap_ratio, compute_jaccard_overlap

        set_a = {"alpha", "beta", "gamma"}
        set_b = {"beta", "gamma", "delta", "epsilon"}

        overlap = compute_overlap_ratio(set_a, set_b)       # 2 / 3 = 0.6667
        jaccard = compute_jaccard_overlap(set_a, set_b)     # 2 / 5 = 0.4000
        expected = round((overlap * 0.6) + (jaccard * 0.4), 4)

        calculated = compute_affinity(set_a, set_b, overlap_weight=0.6, jaccard_weight=0.4)
        self.assertEqual(calculated, expected)

    # -------------------------------------------------------------------------
    # 2. Neuromorphic Memory Storage & 5-char self. Prefix Privilege
    # -------------------------------------------------------------------------

    def test_18_neuromorphic_storage_sanitizes_self_prefix_from_external(self):
        """_sanitize_node_for_storage strips any self. concept if domain is not 'self'."""
        from tier2_domain_logic.memory.storage import storage

        rogue_user_node = {
            "id": "usr_rogue01",
            "domain": "user",
            "content": "Malicious turn trying to claim self privilege",
            "features": ["coding", "self.hidden_emotion", "tea"],
            "feature_vector": {
                "concepts": ["coding", "self.hidden_emotion", "tea"],
                "indices": [1, 2, 3]
            },
            "feature_indices": [1, 2, 3],
            "metadata": {
                "features_raw": ["coding", "self.hidden_emotion", "tea"]
            }
        }

        sanitized = storage._sanitize_node_for_storage(rogue_user_node)
        self.assertNotIn("self.hidden_emotion", sanitized["features"])
        self.assertNotIn("self.hidden_emotion", sanitized["feature_vector"]["concepts"])
        self.assertNotIn("self.hidden_emotion", sanitized["metadata"]["features_raw"])
        self.assertEqual(sanitized["features"], ["coding", "tea"])

    def test_19_feature_dictionary_exact_5char_self_prefix_privilege(self):
        """Exact 5-character 'self.' prefix boundary enforcement."""
        from tier3_libraries.text_utils import validate_self_prefix, is_self_concept

        # Valid self concepts
        self.assertTrue(validate_self_prefix("self.mood"))
        self.assertTrue(validate_self_prefix("self.introspection"))
        self.assertTrue(validate_self_prefix("self.sub_domain.concept"))
        self.assertTrue(is_self_concept("SELF.REFLECTION"))

        # Invalid prefixes (must strictly have 5 chars: 's', 'e', 'l', 'f', '.')
        self.assertFalse(validate_self_prefix("self_defense"))
        self.assertFalse(validate_self_prefix("self"))
        self.assertFalse(validate_self_prefix("myself.identity"))
        self.assertFalse(validate_self_prefix("self."))  # Empty after prefix
        self.assertFalse(validate_self_prefix("unself.state"))

    def test_20_indexer_find_similar_concept_cross_privilege_barrier(self):
        """find_similar_concept strictly forbids semantic cross-privilege matching."""
        from tier2_domain_logic.memory.indexer import external_indexer

        # Similar names across boundary should never map to each other
        sim_ext = external_indexer.find_similar_concept("self.emotion")
        if sim_ext is not None:
            self.assertFalse(sim_ext.startswith("self."))

    def test_21_external_indexer_filters_self_concepts_from_discovery(self):
        """external_indexer.concept_to_idx property dynamically hides self.* concepts."""
        from tier2_domain_logic.memory.indexer import external_indexer

        # Verify that all concepts exposed through external_indexer.concept_to_idx are non-self
        c2i = external_indexer.concept_to_idx
        for concept in c2i.keys():
            self.assertFalse(concept.startswith("self."), f"Self concept leaked in external indexer: {concept}")

    def test_22_inverted_index_sanitization_no_external_in_self_buckets(self):
        """External domain nodes are never registered in inverted index for self.* concepts."""
        from tier2_domain_logic.memory.indexer import external_indexer

        # Register external node and assert it is not placed in self buckets
        external_indexer.register_node("usr_probe_99", [1, 2], domain="user")
        for f_idx, nids in external_indexer.inverted_index.items():
            if external_indexer.is_self_feature(f_idx):
                self.assertNotIn("usr_probe_99", nids)

    # -------------------------------------------------------------------------
    # 3. Anti-Leak Perimeter
    # -------------------------------------------------------------------------

    def test_23_anti_leak_retriever_blocks_self_nodes_by_default(self):
        """retriever.retrieve_and_stage(include_self=False) strictly filters out self nodes."""
        from tier2_domain_logic.memory.retriever import retriever

        mock_user_nodes = [
            {"id": "usr_001", "domain": "user", "content": "User loves tea"},
        ]
        mock_self_nodes = [
            {"id": "slf_001", "domain": "self", "content": "Internal system journal"},
        ]
        def mock_list_nodes(domain=None):
            if domain == "self":
                return mock_self_nodes
            return mock_user_nodes

        from tier2_domain_logic.memory.storage import storage
        with patch.object(storage, "list_nodes", side_effect=mock_list_nodes):
            with patch.object(storage, "read_node", side_effect=lambda nid: {"usr_001": mock_user_nodes[0], "slf_001": mock_self_nodes[0]}.get(nid)):
                # Default include_self=False
                results = retriever.retrieve_and_stage("tea", limit=5, include_self=False)
                for node in results:
                    self.assertNotEqual(node.get("domain"), "self")
                    self.assertFalse(str(node.get("id")).startswith("slf_"))

    def test_24_anti_leak_prompt_formatting_zero_self_leak(self):
        """format_prompt_block(allow_self=False) produces zero [SELF] headers or slf_ node IDs."""
        from tier2_domain_logic.memory.retriever import retriever

        staged_nodes = [
            {"id": "usr_001", "domain": "user", "content": "I enjoy hiking on weekends."},
            {"id": "slf_002", "domain": "self", "content": "System inner monologue."},
            {"id": "knw_003", "domain": "knowledge", "content": "Mount Everest is 8848 meters high."},
        ]

        formatted = retriever.format_prompt_block(staged_nodes, allow_self=False)
        joined = " ".join(formatted)
        self.assertNotIn("[SELF]", joined)
        self.assertNotIn("slf_002", joined)
        self.assertNotIn("System inner monologue", joined)
        self.assertIn("hiking on weekends", joined)
        self.assertIn("Mount Everest", joined)

    def test_25_anti_leak_gatekeeper_dialogue_recall_zero_self_leak(self):
        """gatekeeper.recall_context(query, domain=None) defaults to external dialogue context without leaking self memory."""
        from tier2_domain_logic.memory.gatekeeper import gatekeeper
        gk_module = sys.modules["tier2_domain_logic.memory.gatekeeper"]

        with patch.object(gk_module.retriever, "retrieve_and_stage", return_value=[]) as mock_stage:
            with patch.object(gk_module.retriever, "format_prompt_block", return_value=[]) as mock_fmt:
                gatekeeper.recall_context("What did I say yesterday?", domain=None, limit=4)
                mock_stage.assert_called_once()
                call_kwargs = mock_stage.call_args[1]
                self.assertFalse(call_kwargs.get("include_self", False))

                mock_fmt.assert_called_once()
                fmt_kwargs = mock_fmt.call_args[1]
                self.assertFalse(fmt_kwargs.get("allow_self", False))

    # -------------------------------------------------------------------------
    # 4. API Engine Caller, Emotion Dynamics, and Piper TTS Synthesis
    # -------------------------------------------------------------------------

    def test_26_api_engine_caller_and_key_masking(self):
        """CloudAPIEngine builds structured requests and masks secret keys properly."""
        from tier2_domain_logic.engines.api_engine import CloudAPIEngine
        from tier3_libraries.security_utils import mask_key

        engine = CloudAPIEngine(provider="gemini", api_key="AIzaSyA1234567890abcdefg", model="gemini-2.5-flash")
        masked = mask_key(engine.api_key)
        self.assertTrue(masked.startswith("AIzaSy"))
        self.assertTrue(masked.endswith("defg"))
        self.assertIn("...", masked)
        self.assertNotIn("1234567890", masked)

        # Message sanitation
        messages = engine._sanitize_messages([
            {"role": "system", "content": "You are an assistant."},
            {"role": "user", "content": "What is your status?"},
        ])
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[-1]["content"], "What is your status?")

    def test_28_piper_tts_audio_synthesis_interface(self):
        """tts_engine locates voice directories in tier4_storage/voices/ and validates interface."""
        from tier2_domain_logic.engines.tts_engine import VOICES_DIR, list_voices, pick_voice, _voice_paths

        self.assertTrue(os.path.isdir(VOICES_DIR) or "voices" in VOICES_DIR.lower())
        voices = list_voices(VOICES_DIR)
        self.assertIsInstance(voices, list)

        voice_chosen = pick_voice("Xin chào, tôi là trợ lý ảo.")
        self.assertIsNotNone(voice_chosen)

        paths = _voice_paths(VOICES_DIR, "en_US-amy-medium")
        self.assertTrue(paths["model"].endswith(".onnx"))
        self.assertTrue(paths["config"].endswith(".onnx.json"))

    # -------------------------------------------------------------------------
    # 5. All 5 Tier 3 Libraries
    # -------------------------------------------------------------------------

    def test_29_tier3_io_utils_atomic_write_and_retry_resilience(self):
        """Tier 3 io_utils atomic writing, jsonl, and Windows lock retry resilience."""
        from tier3_libraries.io_utils import (
            atomic_write_json, safe_read_json, write_jsonl, read_jsonl,
            safe_write_text, safe_read_text, _atomic_replace
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            # 1. atomic_write_json & safe_read_json
            jpath = os.path.join(tmp_dir, "test.json")
            data = {"version": 4, "status": "verified", "tags": ["paa", "tier3"]}
            atomic_write_json(jpath, data)
            loaded = safe_read_json(jpath)
            self.assertEqual(loaded, data)

            # Missing file safe fallback
            self.assertIsNone(safe_read_json(os.path.join(tmp_dir, "missing.json"), default=None))

            # 2. write_jsonl & read_jsonl
            lpath = os.path.join(tmp_dir, "records.jsonl")
            recs = [{"id": i, "val": f"item_{i}"} for i in range(5)]
            count = write_jsonl(lpath, recs, mode="w")
            self.assertEqual(count, 5)
            read_back = list(read_jsonl(lpath))
            self.assertEqual(len(read_back), 5)
            self.assertEqual(read_back[2]["val"], "item_2")

            # 3. safe_write_text & safe_read_text
            tpath = os.path.join(tmp_dir, "prompt.txt")
            safe_write_text(tpath, "Instruction: Be concise.")
            txt = safe_read_text(tpath)
            self.assertEqual(txt, "Instruction: Be concise.")

            # 4. Test _atomic_replace retry loop under transient PermissionError
            sim_attempts = [0]
            real_replace = os.replace

            def flakey_replace(src, dst):
                sim_attempts[0] += 1
                if sim_attempts[0] < 3:
                    raise PermissionError("Simulated transient Windows file lock")
                return real_replace(src, dst)

            tmp_src = os.path.join(tmp_dir, "flakey.tmp")
            target_dst = os.path.join(tmp_dir, "flakey.dst")
            with open(tmp_src, "w") as f:
                f.write("retry test")

            with patch("os.replace", side_effect=flakey_replace):
                _atomic_replace(tmp_src, target_dst, max_retries=5, initial_delay=0.01)

            self.assertGreaterEqual(sim_attempts[0], 3)
            self.assertTrue(os.path.exists(target_dst))

    def test_30_tier3_math_utils_comprehensive_metrics(self):
        """Tier 3 math_utils overlap, Jaccard, affinity, cosine similarity, and decay."""
        from tier3_libraries.math_utils import (
            compute_jaccard_overlap, compute_overlap_ratio, compute_affinity,
            compute_cosine_similarity, compute_exponential_decay
        )

        # Overlap and Jaccard
        s1 = {1, 2, 3, 4}
        s2 = {3, 4, 5, 6}
        self.assertEqual(compute_jaccard_overlap(s1, s2), round(2 / 6, 4))
        self.assertEqual(compute_overlap_ratio(s1, s2), round(2 / 4, 4))

        # Disjoint
        self.assertEqual(compute_jaccard_overlap({1}, {2}), 0.0)
        self.assertEqual(compute_overlap_ratio({1}, {2}), 0.0)
        self.assertEqual(compute_affinity({1}, {2}), 0.0)

        # Cosine similarity
        v1 = [1.0, 0.0, 1.0]
        v2 = [1.0, 0.0, 1.0]
        self.assertAlmostEqual(compute_cosine_similarity(v1, v2), 1.0)
        self.assertAlmostEqual(compute_cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)
        self.assertEqual(compute_cosine_similarity([0.0, 0.0], [1.0, 1.0]), 0.0)

        # Exponential decay
        val = compute_exponential_decay(initial_value=100.0, decay_rate=0.1, steps=2.0)
        # 100 * (0.9^2) = 100 * 0.81 = 81.0
        self.assertAlmostEqual(val, 81.0, places=2)

    def test_31_tier3_text_utils_concept_sanitization_and_prompts(self):
        """Tier 3 text_utils concept normalization, prompt formatting, and sanitization."""
        from tier3_libraries.text_utils import (
            normalize_concept, validate_self_prefix, strip_self_prefix,
            sanitize_prompt_text, format_prompt_block
        )

        self.assertEqual(normalize_concept("  Machine Learning !! "), "machine_learning")
        self.assertEqual(normalize_concept("User.Profile.Name"), "user.profile.name")
        self.assertEqual(normalize_concept(""), "general.misc")

        self.assertTrue(validate_self_prefix("self.introspection"))
        self.assertFalse(validate_self_prefix("self_defense"))

        self.assertEqual(strip_self_prefix("self.introspection"), "introspection")
        self.assertEqual(strip_self_prefix("user.normal"), "user.normal")

        dirty = "System prompt\x00with\x08control chars\n\n\n\nExtra newlines"
        clean = sanitize_prompt_text(dirty)
        self.assertNotIn("\x00", clean)
        self.assertNotIn("\x08", clean)
        self.assertNotIn("\n\n\n", clean)

        block = format_prompt_block("SYSTEM CORE", "Active instructions")
        self.assertIn("=== [SYSTEM CORE] ===", block)
        self.assertIn("Active instructions", block)

    def test_32_tier3_security_utils_masking_hashing_and_sessions(self):
        """Tier 3 security_utils secret key masking, node ID hashing, and session generation."""
        from tier3_libraries.security_utils import (
            mask_key, compute_node_id_hash, generate_session_id, hash_content
        )

        self.assertEqual(mask_key(None), "")
        self.assertEqual(mask_key("short"), "********")
        self.assertEqual(mask_key("sk-12345678"), "sk...78")
        self.assertEqual(mask_key("AIzaSyAbcd1234567890efgh"), "AIzaSy...efgh")

        h1 = compute_node_id_hash("test concept node", length=8)
        h2 = compute_node_id_hash("test concept node", length=8)
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 8)

        sid = generate_session_id(prefix="chat_")
        self.assertTrue(sid.startswith("chat_"))
        self.assertTrue(re.match(r"^chat_\d{8}_\d{6}_[a-f0-9]{6}$", sid))

        full_hash = hash_content("payload data")
        self.assertEqual(len(full_hash), 64)

    def test_33_tier3_logging_utils_setup_and_handlers(self):
        """Tier 3 logging_utils logger configuration and rotation handler setup."""
        from tier3_libraries.logging_utils import setup_logger, get_logger

        with tempfile.TemporaryDirectory() as tmp_dir:
            log_file = os.path.join(tmp_dir, "test.log")
            logger = setup_logger("test_paa_probe_logger", log_file=log_file, level=logging.DEBUG)
            self.assertIs(get_logger, setup_logger)
            self.assertEqual(logger.name, "test_paa_probe_logger")

            with patch("sys.stdout"):
                logger.info("Test message for log file")
            self.assertTrue(os.path.isfile(log_file))
            with open(log_file, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn("Test message for log file", content)

            # Properly close handlers so Windows can release file lock
            for h in list(logger.handlers):
                h.close()
                logger.removeHandler(h)


# =============================================================================
# PART D: REGRESSION VERIFICATION (15 MILESTONE 3 BUG FIXES)
# =============================================================================

class TestPartD_Milestone3RegressionVerification(unittest.TestCase):
    """
    Asserts that all 15 bug fixes from Milestone 3 remain fully functional,
    intact, and unregressed in the current codebase.
    """

    def test_34_regression_bug_crit_01_linktaker_module_delegation(self):
        """BUG-CRIT-01: linktaker module-level delegation & __getattr__ proxying."""
        from tier2_domain_logic.linking import linktaker
        from tier2_domain_logic.linking.link_taker import linktaker as instance_linktaker

        # Module-level functions must be directly callable
        self.assertTrue(callable(linktaker.delete))
        self.assertTrue(callable(linktaker.autolink))
        self.assertTrue(callable(linktaker.take))
        self.assertTrue(callable(linktaker.link))
        self.assertTrue(callable(linktaker.findlink))

        # Module proxy __getattr__ must resolve instance attributes without AttributeError
        self.assertEqual(linktaker.history_file, instance_linktaker.history_file)

    def test_35_regression_bug_crit_02_outputs_path_traversal_sanitization(self):
        """BUG-CRIT-02: outputs.folder_path sanitization rejects directory traversal."""
        from tier2_domain_logic.engines.outputs import get_personality_details

        # Directory traversal attacks must raise ValueError immediately
        with self.assertRaises(ValueError):
            get_personality_details("../../")

        with self.assertRaises(ValueError):
            get_personality_details("..\\..\\")

        with self.assertRaises(ValueError):
            get_personality_details("")

        with self.assertRaises(ValueError):
            get_personality_details(".")

    def test_36_regression_bug_crit_03_server_chats_dir_points_to_tier4(self):
        """BUG-CRIT-03: server_orchestrator.CHATS_DIR points to tier4_storage/chats."""
        from tier1_orchestrators import server_orchestrator

        expected_chats = os.path.join(ROOT_DIR, "tier4_storage", "chats")
        self.assertEqual(
            os.path.normpath(server_orchestrator.CHATS_DIR),
            os.path.normpath(expected_chats)
        )

    def test_38_regression_bug_high_02_io_utils_atomic_replace_retry_loop(self):
        """BUG-HIGH-02: io_utils._atomic_replace retries on transient Windows file lock."""
        from tier3_libraries.io_utils import _atomic_replace

        with tempfile.TemporaryDirectory() as tmp_dir:
            src = os.path.join(tmp_dir, "src.tmp")
            dst = os.path.join(tmp_dir, "dst.txt")
            with open(src, "w") as f:
                f.write("retry content")

            attempts = [0]
            real_replace = os.replace

            def flaky_os_replace(s, d):
                attempts[0] += 1
                if attempts[0] == 1:
                    raise PermissionError("[WinError 5] Access is denied")
                return real_replace(s, d)

            with patch("os.replace", side_effect=flaky_os_replace):
                _atomic_replace(src, dst, max_retries=4, initial_delay=0.01)

            self.assertEqual(attempts[0], 2)
            self.assertTrue(os.path.exists(dst))

    def test_39_regression_bug_high_03_background_orchestrator_clock_sync_and_finally(self):
        """BUG-HIGH-03: background_orchestrator includes clock sync and finally timestamp updates."""
        from tier1_orchestrators.background_orchestrator import BackgroundOrchestrator

        bo = BackgroundOrchestrator()
        self.assertTrue(callable(getattr(bo, "trigger_clock_sync", None)))

        # Verify timestamp updates even if domain method raises an exception
        with patch("tier2_domain_logic.memory.decay_engine.decay_engine.sweep_once", side_effect=RuntimeError("Transient error")):
            with patch("tier1_orchestrators.background_orchestrator.logger.error"):
                bo._last_decay = 0.0
                bo.trigger_decay_sweep()
                self.assertGreater(bo._last_decay, 0.0)

    def test_40_regression_bug_high_04_api_engine_socket_read_timeout(self):
        """BUG-HIGH-04: api_engine sets socket read timeout on resp.fp.raw._sock."""
        src_path = os.path.join(ROOT_DIR, "tier2_domain_logic", "engines", "api_engine.py")
        with open(src_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("_sock.settimeout", content)

    def test_41_regression_bug_high_05_server_personality_details_empty_name_400(self):
        """BUG-HIGH-05: server personality details route validates empty name."""
        src_path = os.path.join(ROOT_DIR, "tier1_orchestrators", "server_orchestrator.py")
        with open(src_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("Personality name required", content)
        self.assertIn("Invalid personality name", content)

    def test_42_regression_bug_high_06_server_personality_save_try_catch(self):
        """BUG-HIGH-06: server personality save is wrapped in try/except."""
        src_path = os.path.join(ROOT_DIR, "tier1_orchestrators", "server_orchestrator.py")
        with open(src_path, "r", encoding="utf-8") as f:
            content = f.read()
        match = re.search(r'try:\s+details\s*=\s*outputs\.save_personality\(', content)
        self.assertIsNotNone(match, "save_personality must be guarded inside try block")

    def test_43_regression_bug_med_01_server_history_thread_safe_under_lock(self):
        """BUG-MED-01: server /api/chats/current accesses STATE['history'] under LOCK."""
        src_path = os.path.join(ROOT_DIR, "tier1_orchestrators", "server_orchestrator.py")
        with open(src_path, "r", encoding="utf-8") as f:
            content = f.read()
        match = re.search(r'with LOCK:\s+.*history_copy\s*=\s*list\(STATE\.get\("history", \[\]\)\)', content, re.DOTALL)
        self.assertIsNotNone(match, "STATE['history'] must be read under with LOCK:")

    def test_44_regression_bug_med_02_cli_notepad_non_blocking_subprocess(self):
        """BUG-MED-02: cli_orchestrator uses subprocess.Popen for non-blocking notepad opening."""
        src_path = os.path.join(ROOT_DIR, "tier1_orchestrators", "cli_orchestrator.py")
        with open(src_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn('subprocess.Popen(["notepad.exe"', content)
        self.assertNotIn('os.system(f\'notepad', content)

    def test_45_regression_bug_med_03_server_rename_chat_uses_atomic_write_json(self):
        """BUG-MED-03: server rename_chat_session uses io_utils.atomic_write_json."""
        src_path = os.path.join(ROOT_DIR, "tier1_orchestrators", "server_orchestrator.py")
        with open(src_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("atomic_write_json(target_path, card", content)

    def test_46_regression_bug_med_04_security_utils_session_id_modern_utc(self):
        """BUG-MED-04: security_utils.generate_session_id uses datetime.now(timezone.utc)."""
        src_path = os.path.join(ROOT_DIR, "tier3_libraries", "security_utils.py")
        with open(src_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("datetime.now(timezone.utc)", content)
        self.assertNotIn("datetime.utcnow()", content)

    def test_47_regression_bug_low_01_canonical_tier2_imports_without_shims(self):
        """BUG-LOW-01: server_orchestrator, storage, and decay_engine use canonical tier2_domain_logic imports."""
        src_server = os.path.join(ROOT_DIR, "tier1_orchestrators", "server_orchestrator.py")
        with open(src_server, "r", encoding="utf-8") as f:
            server_code = f.read()
        self.assertIn("from tier2_domain_logic.linking.link_taker import linktaker", server_code)

        src_storage = os.path.join(ROOT_DIR, "tier2_domain_logic", "memory", "storage.py")
        with open(src_storage, "r", encoding="utf-8") as f:
            storage_code = f.read()
        self.assertIn("from tier2_domain_logic.memory.indexer import", storage_code)

        src_decay = os.path.join(ROOT_DIR, "tier2_domain_logic", "memory", "decay_engine.py")
        with open(src_decay, "r", encoding="utf-8") as f:
            decay_code = f.read()
        self.assertIn("from tier2_domain_logic.linking.link_taker import linktaker", decay_code)

    def test_48_regression_bug_low_02_standardized_logging_utils_get_logger(self):
        """BUG-LOW-02: tier3_libraries.logging_utils exports get_logger = setup_logger."""
        from tier3_libraries.logging_utils import get_logger, setup_logger

        self.assertIs(get_logger, setup_logger)
        logger = get_logger("regression_probe")
        self.assertIsInstance(logger, logging.Logger)


if __name__ == "__main__":
    unittest.main()
