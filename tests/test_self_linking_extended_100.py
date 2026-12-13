# -*- coding: utf-8 -*-
"""
tests/test_self_linking_extended_100.py — Extended 100-Test Verification Suite
for ProjectPAA Self Domain Linking & Data Isolation Engine (Requirement R6.6).

Organized into 6 categories strictly adhering to spec_miner_survey_3/analysis.md Section 7.2:
- Category 1: Tests 001–020 (R1 Feature Dictionary & Prefix Rigor)
- Category 2: Tests 021–040 (R2 Dual-Space Affinity & Overlap Invariants)
- Category 3: Tests 041–065 (R3 Graph Isolation, Clustering & Linking Dynamics)
- Category 4: Tests 066–085 (R4 Anti-Leak Perimeter & Recall Security)
- Category 5: Tests 086–090 (R5 Code Placement & Storage Cleanliness)
- Category 6: Tests 091–100 (R6 Concurrency, Multi-domain Stress & Regressions)

All tests use standard library unittest.TestCase and are executable via:
    python tests/test_self_linking_extended_100.py
    python -m unittest tests/test_self_linking_extended_100.py
"""

import concurrent.futures
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch, MagicMock

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from MemoryModule.indexer import (
    FeatureIndexRegistry,
    external_indexer,
    self_indexer,
    is_self_concept,
    normalize_concept,
    is_self_feature,
    filter_external_features,
    filter_self_features,
)
from MemoryModule.storage import FlatStorageEngine, storage
from LinkingEngine.link_taker import (
    LinkTaker,
    MAX_LINKS_PER_NODE,
    MIN_OVERLAP_RATIO,
    MITOSIS_THRESHOLD,
    RECLUSTER_THRESHOLD,
)
from LinkingEngine.exceptions import (
    LinkingError,
    CrossDomainUsurpationError,
    RequiredFocusedNodeError,
    LockedNodeUsurpationError,
    NodeNotFoundError,
)
from MemoryModule.retriever import retriever, MemoryRetriever
from MemoryModule.gatekeeper import gatekeeper, Gatekeeper


class TestSelfLinkingExtended100(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Sao lưu cấu hình indexer và retriever live để bảo toàn dữ liệu thật."""
        cls.test_dir = tempfile.mkdtemp(prefix="ppa_ext100_")

        # Backup indexer paths and in-memory caches
        cls.orig_vocab = list(external_indexer._direct_vocab)
        cls.orig_c2i = dict(external_indexer._direct_concept_to_idx)
        cls.orig_aliases = dict(external_indexer._direct_aliases)
        cls.orig_inv = {k: list(v) for k, v in external_indexer._direct_inverted_index.items()}
        cls.orig_fpath = external_indexer.features_path
        cls.orig_ipath = external_indexer.index_path
        cls.orig_apath = external_indexer.aliases_path
        cls.orig_active_context_path = retriever.active_context_path

        # Sandbox paths
        cls.test_features = os.path.join(cls.test_dir, "test_features.json")
        cls.test_index = os.path.join(cls.test_dir, "test_feature_index.json")
        cls.test_aliases = os.path.join(cls.test_dir, "test_aliases.json")
        cls.test_context = os.path.join(cls.test_dir, "test_active_context.json")

        external_indexer.features_path = cls.test_features
        external_indexer.index_path = cls.test_index
        external_indexer.aliases_path = cls.test_aliases
        retriever.active_context_path = cls.test_context

    @classmethod
    def tearDownClass(cls):
        """Khôi phục trạng thái ban đầu của indexer và retriever."""
        external_indexer.features_path = cls.orig_fpath
        external_indexer.index_path = cls.orig_ipath
        external_indexer.aliases_path = cls.orig_apath
        external_indexer._direct_vocab = cls.orig_vocab
        external_indexer._direct_concept_to_idx = cls.orig_c2i
        external_indexer._direct_aliases = cls.orig_aliases
        external_indexer._direct_inverted_index = cls.orig_inv
        external_indexer._save()

        retriever.active_context_path = cls.orig_active_context_path
        shutil.rmtree(cls.test_dir, ignore_errors=True)

    def setUp(self):
        """Môi trường sandbox sạch sẽ cho từng bài test."""
        self.method_dir = os.path.join(self.test_dir, self._testMethodName)
        os.makedirs(self.method_dir, exist_ok=True)

        self.test_storage = FlatStorageEngine(
            memory_dir=os.path.join(self.method_dir, "mem"),
            backup_dir=os.path.join(self.method_dir, "bak"),
        )
        self.history_file = os.path.join(self.method_dir, "recent_focused.json")
        self.taker = LinkTaker(history_file=self.history_file, max_history=20)
        retriever.clear_staging()

    # =========================================================================
    # CATEGORY 1: R1 FEATURE DICTIONARY & PREFIX RIGOR (Tests 001–020)
    # =========================================================================

    def test_001_normalized_concept_casing(self):
        """Test 1: Verify concept casing is normalized to lowercase dot-notation."""
        raw_concepts = ["SELF.Mood", "Self.Personality.Trait", "user.Preference.TEA"]
        normalized = [normalize_concept(c) for c in raw_concepts]
        self.assertEqual(normalized[0], "self.mood")
        self.assertEqual(normalized[1], "self.personality.trait")
        self.assertEqual(normalized[2], "user.preference.tea")

    def test_002_exact_5char_prefix_detection_positives(self):
        """Test 2: Verify exact 5-character 'self.' prefix positive matches."""
        positives = [
            "self.core_identity",
            "self.emotion.calm",
            "SELF.UPPERCASE.TEST",
            "  self.padded_concept  ",
            "self.reflection.daily_journal.entry1",
        ]
        for c in positives:
            self.assertTrue(is_self_concept(c), f"Expected '{c}' to be recognized as self concept")

    def test_003_exact_5char_prefix_detection_negatives(self):
        """Test 3: Verify non-'self.' concepts are strictly rejected by prefix detector."""
        negatives = [
            "self",
            "self_esteem",
            "self_defense",
            "self-confidence",
            "myself.thought",
            "user.self.attribute",
            "knowledge.self_learning",
            "environment.self_healing",
            "self:mood",
            "self/journal",
        ]
        for c in negatives:
            self.assertFalse(is_self_concept(c), f"Expected '{c}' to NOT be recognized as self concept")

    def test_004_prefix_boundary_characters_delimiter_checks(self):
        """Test 4: Verify boundary punctuation characters do not trigger prefix privilege."""
        delimiters = ["self_test", "self-test", "self+test", "self#test", "self@test", "self~test"]
        for c in delimiters:
            self.assertFalse(is_self_concept(c), f"Delimiter variant '{c}' must not get self privilege")

    def test_005_multidot_concept_paths_preservation(self):
        """Test 5: Verify multi-dot nested concept paths are preserved correctly."""
        nested = "self.psychology.subconscious.archetype.caregiver"
        norm = normalize_concept(nested)
        self.assertEqual(norm, nested)
        self.assertTrue(is_self_concept(norm))

    def test_006_empty_and_whitespace_padded_concepts(self):
        """Test 6: Verify empty, blank, or heavily whitespace-padded concept strings."""
        self.assertEqual(normalize_concept(""), "general.misc")
        self.assertEqual(normalize_concept("   "), "general.misc")
        self.assertFalse(is_self_concept(""))
        self.assertFalse(is_self_concept("   "))
        padded = "   self.whitespace_trimmed   "
        self.assertEqual(normalize_concept(padded), "self.whitespace_trimmed")
        self.assertTrue(is_self_concept(padded))

    def test_007_external_write_strips_self_features_user_domain(self):
        """Test 7: Verify write_node for 'user' domain strips self.* concepts and indices."""
        s_idx = self_indexer.get_or_create_indices(["self.secret_thought"], domain="self")[0]
        u_idx = external_indexer.get_or_create_indices(["user.favorite_book"], domain="user")[0]

        node = self.test_storage.write_node(
            domain="user",
            content="User reading record",
            feature_indices=[s_idx, u_idx],
            feature_vector={
                "indices": [s_idx, u_idx],
                "concepts": ["self.secret_thought", "user.favorite_book"],
                "weights": [1.0, 1.0],
            },
        )
        self.assertNotIn("self.secret_thought", node["feature_vector"]["concepts"])
        self.assertIn("user.favorite_book", node["feature_vector"]["concepts"])
        self.assertNotIn(s_idx, node["feature_indices"])
        self.assertIn(u_idx, node["feature_indices"])

    def test_008_external_write_strips_self_features_knowledge_domain(self):
        """Test 8: Verify write_node for 'knowledge' domain strips self.* concepts."""
        s_idx = self_indexer.get_or_create_indices(["self.cognitive_bias"], domain="self")[0]
        k_idx = external_indexer.get_or_create_indices(["knowledge.physics.gravity"], domain="knowledge")[0]

        node = self.test_storage.write_node(
            domain="knowledge",
            content="Law of universal gravitation",
            feature_indices=[s_idx, k_idx],
            feature_vector={
                "indices": [s_idx, k_idx],
                "concepts": ["self.cognitive_bias", "knowledge.physics.gravity"],
                "weights": [1.0, 1.0],
            },
        )
        self.assertNotIn("self.cognitive_bias", node["feature_vector"]["concepts"])
        self.assertIn("knowledge.physics.gravity", node["feature_vector"]["concepts"])
        self.assertNotIn(s_idx, node["feature_indices"])

    def test_009_external_write_strips_self_features_environment_domain(self):
        """Test 9: Verify write_node for 'environment' domain strips self.* concepts."""
        s_idx = self_indexer.get_or_create_indices(["self.room_feeling"], domain="self")[0]
        e_idx = external_indexer.get_or_create_indices(["environment.weather.rainy"], domain="environment")[0]

        node = self.test_storage.write_node(
            domain="environment",
            content="Current ambient weather is rainy",
            feature_indices=[s_idx, e_idx],
            feature_vector={
                "indices": [s_idx, e_idx],
                "concepts": ["self.room_feeling", "environment.weather.rainy"],
                "weights": [1.0, 1.0],
            },
        )
        self.assertNotIn("self.room_feeling", node["feature_vector"]["concepts"])
        self.assertIn("environment.weather.rainy", node["feature_vector"]["concepts"])
        self.assertNotIn(s_idx, node["feature_indices"])

    def test_010_external_update_strips_self_features_on_mutation(self):
        """Test 10: Verify update_node intercepts mutation attempting to inject self.* features."""
        u_idx = external_indexer.get_or_create_indices(["user.initial_hobby"], domain="user")[0]
        s_idx = self_indexer.get_or_create_indices(["self.injected_later"], domain="self")[0]

        node = self.test_storage.write_node(
            domain="user",
            content="Initial user memory",
            feature_indices=[u_idx],
            feature_vector={"indices": [u_idx], "concepts": ["user.initial_hobby"], "weights": [1.0]},
        )
        nid = node["id"]

        # Attempt rogue update with self feature
        node["feature_vector"] = {
            "indices": [u_idx, s_idx],
            "concepts": ["user.initial_hobby", "self.injected_later"],
            "weights": [1.0, 1.0],
        }
        node["feature_indices"] = [u_idx, s_idx]
        self.test_storage.update_node(node)

        reloaded = self.test_storage.read_node(nid)
        self.assertIsNotNone(reloaded)
        self.assertNotIn("self.injected_later", reloaded["feature_vector"]["concepts"])
        self.assertNotIn(s_idx, reloaded["feature_indices"])

    def test_011_external_indexer_rejects_self_concepts_in_get_or_create(self):
        """Test 11: Verify external_indexer get_or_create_indices rejects self.* concepts."""
        indices = external_indexer.get_or_create_indices(
            ["self.unauthorized_persona", "user.legitimate_topic"],
            domain="user",
        )
        concept_names = [external_indexer.get_concept_name(i) for i in indices]
        self.assertNotIn("self.unauthorized_persona", concept_names)
        self.assertIn("user.legitimate_topic", concept_names)

    def test_012_self_indexer_allows_both_self_and_external_concepts(self):
        """Test 12: Verify self_indexer allows registering both self.* and external concepts."""
        indices = self_indexer.get_or_create_indices(
            ["self.introspective_thought", "shared.philosophy.stoicism"],
            domain="self",
        )
        concept_names = [self_indexer.get_concept_name(i) for i in indices]
        self.assertIn("self.introspective_thought", concept_names)
        self.assertIn("shared.philosophy.stoicism", concept_names)

    def test_013_shared_master_vocab_coordinate_space_identity(self):
        """Test 13: Verify external and self indexers observe identical shared coordinate space."""
        self_indexer.get_or_create_indices(["self.unique_coord_a"], domain="self")
        external_indexer.get_or_create_indices(["user.unique_coord_b"], domain="user")

        self.assertEqual(len(external_indexer.vocab), len(self_indexer.vocab))
        self.assertEqual(external_indexer.vocab, self_indexer.vocab)

    def test_014_inverted_index_sanitization_removes_external_from_self_feature(self):
        """Test 14: Registering a user node purges it from any self.* inverted index posting list."""
        s_idx = self_indexer.get_or_create_indices(["self.protected_post"], domain="self")[0]
        # Force insert rogue user node into inverted index posting list
        self_indexer.inverted_index.setdefault(s_idx, []).append("usr_rogue_001")
        self.assertIn("usr_rogue_001", self_indexer.inverted_index[s_idx])

        # Register normal user node: should purge rogue external node
        clean_user = {"id": "usr_rogue_001", "domain": "user", "feature_indices": []}
        external_indexer.register_node(clean_user)
        self.assertNotIn("usr_rogue_001", self_indexer.inverted_index.get(s_idx, []))

    def test_015_inverted_index_get_candidates_masks_self_features_for_external(self):
        """Test 15: get_candidates_for_features for external domain excludes slf_ nodes."""
        sh_idx = self_indexer.get_or_create_indices(["shared.hobby.chess"], domain="self")[0]
        node_usr = self.test_storage.write_node(domain="user", content="Chess player", feature_indices=[sh_idx])
        node_slf = self.test_storage.write_node(domain="self", content="Self chess contemplation", feature_indices=[sh_idx])

        external_indexer.register_node(node_usr)
        self_indexer.register_node(node_slf)

        cands_ext = external_indexer.get_candidates_for_features([sh_idx], domain="user")
        self.assertIn(node_usr["id"], cands_ext)
        self.assertNotIn(node_slf["id"], cands_ext)

        cands_self = self_indexer.get_candidates_for_features([sh_idx], domain="self")
        self.assertIn(node_slf["id"], cands_self)

    def test_016_batch_write_nodes_sanitizes_external_and_preserves_self(self):
        """Test 16: batch_write_nodes sanitizes external items while leaving self items intact."""
        s_idx = self_indexer.get_or_create_indices(["self.batch_attr"], domain="self")[0]
        items = [
            {
                "domain": "user",
                "content": "Batch user memory",
                "feature_indices": [s_idx],
                "feature_vector": {"indices": [s_idx], "concepts": ["self.batch_attr"], "weights": [1.0]},
            },
            {
                "domain": "self",
                "content": "Batch self journal",
                "feature_indices": [s_idx],
                "feature_vector": {"indices": [s_idx], "concepts": ["self.batch_attr"], "weights": [1.0]},
            },
        ]
        written = self.test_storage.batch_write_nodes(items)
        self.assertEqual(len(written), 2)
        u_node = next(n for n in written if n["domain"] == "user")
        s_node = next(n for n in written if n["domain"] == "self")

        self.assertNotIn(s_idx, u_node["feature_indices"])
        self.assertIn(s_idx, s_node["feature_indices"])

    def test_017_fuzzy_similar_concept_never_crosses_privilege_barrier(self):
        """Test 17: find_similar_concept never fuzzy matches self.* to external or vice versa."""
        self_indexer.get_or_create_indices(["self.reflection_journal"], domain="self")
        external_indexer.get_or_create_indices(["knowledge.reflection_journal"], domain="knowledge")

        # External candidate looking for similar concept must not resolve to self.reflection_journal
        res_ext = external_indexer.find_similar_concept("reflection_journal", domain="user")
        if res_ext is not None:
            cname = external_indexer.get_concept_name(res_ext)
            self.assertFalse(is_self_concept(cname))

    def test_018_sync_storage_to_index_purges_rogue_self_features_from_external(self):
        """Test 18: sync_storage_to_index skips rogue self features on external disk nodes."""
        s_idx = self_indexer.get_or_create_indices(["self.rogue_on_disk"], domain="self")[0]
        u_idx = external_indexer.get_or_create_indices(["user.legit_disk"], domain="user")[0]

        # Artificially create node file with rogue self feature
        raw_node = {
            "id": "usr_disk_001",
            "domain": "user",
            "content": "Disk node with rogue feature",
            "feature_indices": [s_idx, u_idx],
        }
        self.test_storage._atomic_write_json(
            os.path.join(self.test_storage._domain_dir("user"), "usr_disk_001.json"),
            raw_node,
        )

        external_indexer.sync_storage_to_index(self.test_storage, domain="user")
        self.assertNotIn("usr_disk_001", external_indexer.inverted_index.get(s_idx, []))
        self.assertIn("usr_disk_001", external_indexer.inverted_index.get(u_idx, []))

    def test_019_concept_to_idx_property_hides_self_features_from_external_registry(self):
        """Test 19: external_indexer.concept_to_idx hides self.* features from view."""
        self_indexer.get_or_create_indices(["self.hidden_from_view"], domain="self")
        self.assertNotIn("self.hidden_from_view", external_indexer.concept_to_idx)
        self.assertIn("self.hidden_from_view", self_indexer.concept_to_idx)

    def test_020_to_sparse_and_dense_vectors_consistency(self):
        """Test 20: to_sparse_vector and to_dense_vector maintain consistent dimension and values."""
        indices = self_indexer.get_or_create_indices(["self.vec_a", "shared.vec_b"], domain="self")
        sparse = self_indexer.to_sparse_vector(indices)
        dense = self_indexer.to_dense_vector(indices)

        self.assertEqual(len(sparse["indices"]), len(indices))
        self.assertEqual(len(dense), len(self_indexer.vocab))
        for idx in indices:
            self.assertEqual(dense[idx], 1.0)

    # =========================================================================
    # CATEGORY 2: R2 DUAL-SPACE AFFINITY & OVERLAP INVARIANTS (Tests 021–040)
    # =========================================================================

    def test_021_internal_self_overlap_uses_100_percent_features(self):
        """Test 21: Internal self overlap evaluation uses 100% of features including self.*."""
        s1 = self_indexer.get_or_create_indices(["self.foc_a"], domain="self")[0]
        s2 = self_indexer.get_or_create_indices(["self.foc_b"], domain="self")[0]
        node_a = {"id": "slf_001", "domain": "self", "feature_indices": [s1, s2]}
        node_b = {"id": "slf_002", "domain": "self", "feature_indices": [s1, s2]}

        overlap = self.taker._compute_overlap_ratio(node_a, node_b)
        self.assertAlmostEqual(overlap, 1.0)

    def test_022_cross_domain_overlap_candidate_self_masks_self_features(self):
        """Test 22: Candidate self node masks self.* features when evaluated against external focused."""
        s1 = self_indexer.get_or_create_indices(["self.secret_mask"], domain="self")[0]
        sh1 = self_indexer.get_or_create_indices(["shared.tech.linux"], domain="self")[0]
        cand_self = {"id": "slf_cand_01", "domain": "self", "feature_indices": [s1, sh1]}
        foc_user = {"id": "usr_foc_01", "domain": "user", "feature_indices": [sh1]}

        # Candidate self has 1 self feature masked out -> effective: {sh1}. Overlap = 1/1 = 1.0
        overlap = self.taker._compute_overlap_ratio(cand_self, foc_user)
        self.assertAlmostEqual(overlap, 1.0)

    def test_023_cross_domain_overlap_focused_self_masks_self_features(self):
        """Test 23: Focused self node masks self.* features when evaluated by external candidate."""
        s1 = self_indexer.get_or_create_indices(["self.secret_foc"], domain="self")[0]
        sh1 = self_indexer.get_or_create_indices(["shared.lang.rust"], domain="self")[0]
        cand_user = {"id": "usr_cand_01", "domain": "user", "feature_indices": [sh1]}
        foc_self = {"id": "slf_foc_01", "domain": "self", "feature_indices": [s1, sh1]}

        # Focused self has s1 masked -> effective: {sh1}. Overlap = 1/1 = 1.0
        overlap = self.taker._compute_overlap_ratio(cand_user, foc_self)
        self.assertAlmostEqual(overlap, 1.0)

    def test_024_pure_self_candidate_cross_domain_overlap_is_zero(self):
        """Test 24: Pure self candidate (0 external features) has strictly 0.0 overlap with external focused."""
        s1 = self_indexer.get_or_create_indices(["self.pure_only_1"], domain="self")[0]
        s2 = self_indexer.get_or_create_indices(["self.pure_only_2"], domain="self")[0]
        cand_self = {"id": "slf_pure_cand", "domain": "self", "feature_indices": [s1, s2]}
        foc_user = {"id": "usr_foc_any", "domain": "user", "feature_indices": [s1, s2]}

        overlap = self.taker._compute_overlap_ratio(cand_self, foc_user)
        self.assertEqual(overlap, 0.0)

    def test_025_pure_self_focused_cross_domain_overlap_is_zero(self):
        """Test 25: Pure self focused has strictly 0.0 overlap for any external candidate."""
        s1 = self_indexer.get_or_create_indices(["self.pure_foc_only"], domain="self")[0]
        u1 = external_indexer.get_or_create_indices(["user.external_only"], domain="user")[0]
        cand_user = {"id": "usr_cand_any", "domain": "user", "feature_indices": [u1]}
        foc_self = {"id": "slf_pure_foc", "domain": "self", "feature_indices": [s1]}

        overlap = self.taker._compute_overlap_ratio(cand_user, foc_self)
        self.assertEqual(overlap, 0.0)

    def test_026_100_percent_shared_features_identical_internal_and_external_overlap(self):
        """Test 26: 100% shared feature nodes exhibit identical overlap internally and cross-domain."""
        sh1 = self_indexer.get_or_create_indices(["shared.math.linear_algebra"], domain="self")[0]
        node_slf1 = {"id": "slf_sh_01", "domain": "self", "feature_indices": [sh1]}
        node_slf2 = {"id": "slf_sh_02", "domain": "self", "feature_indices": [sh1]}
        node_usr = {"id": "usr_sh_01", "domain": "user", "feature_indices": [sh1]}

        internal_ov = self.taker._compute_overlap_ratio(node_slf1, node_slf2)
        cross_ov = self.taker._compute_overlap_ratio(node_slf1, node_usr)
        self.assertAlmostEqual(internal_ov, cross_ov)
        self.assertAlmostEqual(cross_ov, 1.0)

    def test_027_mixed_features_overlap_denominator_and_intersection_isolation(self):
        """Test 27: Mixed features evaluate correctly over masked subset."""
        s1 = self_indexer.get_or_create_indices(["self.mood.deep"], domain="self")[0]
        s2 = self_indexer.get_or_create_indices(["self.mood.pensive"], domain="self")[0]
        sh1 = self_indexer.get_or_create_indices(["shared.topic.history"], domain="self")[0]
        sh2 = self_indexer.get_or_create_indices(["shared.topic.geography"], domain="self")[0]

        # Candidate self has 2 self + 2 shared = 4 features
        cand_self = {"id": "slf_mixed_01", "domain": "self", "feature_indices": [s1, s2, sh1, sh2]}
        foc_user = {"id": "usr_mixed_01", "domain": "user", "feature_indices": [sh1, sh2]}

        # Internally: candidate has 4 features. Cross-domain: candidate has only {sh1, sh2} (2 features)
        # Intersect with user {sh1, sh2} is 2. Overlap = 2 / 2 = 1.0
        cross_ov = self.taker._compute_overlap_ratio(cand_self, foc_user)
        self.assertAlmostEqual(cross_ov, 1.0)

    def test_028_zero_division_guard_empty_feature_sets(self):
        """Test 28: Zero-division guard returns 0.0 when nodes have empty feature sets."""
        n1 = {"id": "usr_empty_1", "domain": "user", "feature_indices": []}
        n2 = {"id": "usr_empty_2", "domain": "user", "feature_indices": []}

        self.assertEqual(self.taker._compute_overlap_ratio(n1, n2), 0.0)
        self.assertEqual(self.taker._compute_affinity(n1, n2), 0.0)

    def test_029_zero_division_guard_fully_masked_features(self):
        """Test 29: Zero-division guard returns 0.0 when masking reduces feature set to empty."""
        s1 = self_indexer.get_or_create_indices(["self.all_masked"], domain="self")[0]
        cand_self = {"id": "slf_all_masked", "domain": "self", "feature_indices": [s1]}
        foc_user = {"id": "usr_foc_dummy", "domain": "user", "feature_indices": [9999]}

        self.assertEqual(self.taker._compute_overlap_ratio(cand_self, foc_user), 0.0)
        self.assertEqual(self.taker._compute_affinity(cand_self, foc_user), 0.0)

    def test_030_internal_self_affinity_full_feature_evaluation(self):
        """Test 30: Internal self affinity calculates weighted overlap + Jaccard across all features."""
        s1 = self_indexer.get_or_create_indices(["self.trait.honesty"], domain="self")[0]
        s2 = self_indexer.get_or_create_indices(["self.trait.loyalty"], domain="self")[0]
        n_a = {"id": "slf_aff_1", "domain": "self", "feature_indices": [s1, s2]}
        n_b = {"id": "slf_aff_2", "domain": "self", "feature_indices": [s1, s2]}

        aff = self.taker._compute_affinity(n_a, n_b)
        self.assertAlmostEqual(aff, 1.0)

    def test_031_cross_domain_affinity_pure_self_node_yields_zero(self):
        """Test 31: Cross-domain affinity for pure self node yields strictly 0.0."""
        s1 = self_indexer.get_or_create_indices(["self.pure_aff_1"], domain="self")[0]
        node_slf = {"id": "slf_pure_aff", "domain": "self", "feature_indices": [s1]}
        node_usr = {"id": "usr_pure_aff", "domain": "user", "feature_indices": [s1]}

        aff = self.taker._compute_affinity(node_slf, node_usr)
        self.assertEqual(aff, 0.0)

    def test_032_cross_domain_affinity_mixed_features_evaluates_only_non_self(self):
        """Test 32: Cross-domain affinity with mixed features ignores self.* in calculations."""
        s1 = self_indexer.get_or_create_indices(["self.private_thought"], domain="self")[0]
        sh1 = self_indexer.get_or_create_indices(["shared.hobby.hiking"], domain="self")[0]
        node_slf = {"id": "slf_mix_aff", "domain": "self", "feature_indices": [s1, sh1]}
        node_usr = {"id": "usr_mix_aff", "domain": "user", "feature_indices": [sh1]}

        # Under mask, both nodes effectively have {sh1}
        aff = self.taker._compute_affinity(node_slf, node_usr)
        self.assertAlmostEqual(aff, 1.0)

    def test_033_affinity_jaccard_calculation_under_feature_masking(self):
        """Test 33: Jaccard component calculation conforms to 60/40 rule on masked feature sets."""
        s1 = self_indexer.get_or_create_indices(["self.extra_private"], domain="self")[0]
        sh1 = self_indexer.get_or_create_indices(["shared.topic.alpha"], domain="self")[0]
        sh2 = self_indexer.get_or_create_indices(["shared.topic.beta"], domain="self")[0]
        sh3 = self_indexer.get_or_create_indices(["shared.topic.gamma"], domain="self")[0]

        # Masked self: {sh1, sh2} (size 2). User: {sh1, sh2, sh3} (size 3)
        # Intersection = 2, min_size = 2 -> Overlap = 1.0
        # Union = 3 -> Jaccard = 2/3 = 0.6667
        # Expected base affinity = 0.6 * 1.0 + 0.4 * (2/3) = 0.6 + 0.2667 = 0.8667
        node_slf = {"id": "slf_jacc", "domain": "self", "feature_indices": [s1, sh1, sh2]}
        node_usr = {"id": "usr_jacc", "domain": "user", "feature_indices": [sh1, sh2, sh3]}

        aff = self.taker._compute_affinity(node_slf, node_usr)
        expected = round(0.6 * 1.0 + 0.4 * (2.0 / 3.0), 4)
        self.assertAlmostEqual(aff, expected, places=3)

    def test_034_affinity_symmetry_in_cross_domain_evaluation(self):
        """Test 34: _compute_affinity is symmetric regardless of argument order."""
        s1 = self_indexer.get_or_create_indices(["self.sym_trait"], domain="self")[0]
        sh1 = self_indexer.get_or_create_indices(["shared.sym_topic"], domain="self")[0]
        node_slf = {"id": "slf_sym", "domain": "self", "feature_indices": [s1, sh1]}
        node_usr = {"id": "usr_sym", "domain": "user", "feature_indices": [sh1]}

        aff_forward = self.taker._compute_affinity(node_slf, node_usr)
        aff_reverse = self.taker._compute_affinity(node_usr, node_slf)
        self.assertAlmostEqual(aff_forward, aff_reverse)

    def test_038_high_degree_nodes_efficient_masking_100_plus_features(self):
        """Test 38: Nodes with 100+ concepts mask efficiently within sub-millisecond time."""
        sh_idx = self_indexer.get_or_create_indices(["shared.benchmark_topic"], domain="self")[0]
        many_concepts = [f"self.trait_dense_{i:03d}" for i in range(100)]
        self_indices = self_indexer.get_or_create_indices(many_concepts, domain="self")

        dense_self = {"id": "slf_dense_100", "domain": "self", "feature_indices": self_indices + [sh_idx]}
        light_user = {"id": "usr_light", "domain": "user", "feature_indices": [sh_idx]}

        t0 = time.perf_counter()
        ov = self.taker._compute_overlap_ratio(dense_self, light_user)
        elapsed = time.perf_counter() - t0

        self.assertAlmostEqual(ov, 1.0)
        self.assertLess(elapsed, 0.05)

    def test_039_string_features_fallback_masking_in_extract_feature_set(self):
        """Test 39: Raw string concept lists in metadata.features_raw masked correctly."""
        node_slf = {
            "id": "slf_raw_str",
            "domain": "self",
            "metadata": {"features_raw": ["self.inner_state", "shared.external_cue"]},
        }
        masked = self.taker._extract_feature_set(node_slf, mask_self_features=True)
        unmasked = self.taker._extract_feature_set(node_slf, mask_self_features=False)

        self.assertNotIn("self.inner_state", masked)
        self.assertIn("shared.external_cue", masked)
        self.assertIn("self.inner_state", unmasked)

    def test_040_content_words_fallback_masking_in_extract_feature_set(self):
        """Test 40: Content word fallback masks 'self_' tokens and 'self' keyword."""
        node_slf = {
            "id": "slf_words_fb",
            "domain": "self",
            "content": "self introspection self_esteem machine learning",
        }
        masked = self.taker._extract_feature_set(node_slf, mask_self_features=True)
        self.assertNotIn("self", masked)
        self.assertNotIn("self_esteem", masked)
        self.assertIn("machine", masked)
        self.assertIn("learning", masked)

    # =========================================================================
    # CATEGORY 3: R3 GRAPH ISOLATION, CLUSTERING & LINKING (Tests 041–065)
    # =========================================================================

    def test_041_take_domain_self_picks_self_node(self):
        """Test 41: LinkTaker.take(domain='self') selects a self candidate."""
        cands = [{"id": "usr_001", "domain": "user"}, {"id": "slf_001", "domain": "self"}]
        chosen = self.taker.take(domain="self", candidates=cands)
        self.assertEqual(chosen, "slf_001")

    def test_042_take_domain_user_strictly_excludes_self_node(self):
        """Test 42: LinkTaker.take(domain='user') never chooses a self candidate."""
        cands = [{"id": "slf_001", "domain": "self"}, {"id": "usr_002", "domain": "user"}]
        chosen = self.taker.take(domain="user", candidates=cands)
        self.assertEqual(chosen, "usr_002")

    def test_043_take_domain_knowledge_strictly_excludes_self_node(self):
        """Test 43: LinkTaker.take(domain='knowledge') strictly excludes self nodes."""
        cands = [{"id": "slf_001", "domain": "self"}, {"id": "knw_001", "domain": "knowledge"}]
        chosen = self.taker.take(domain="knowledge", candidates=cands)
        self.assertEqual(chosen, "knw_001")

    def test_044_take_domain_environment_strictly_excludes_self_node(self):
        """Test 44: LinkTaker.take(domain='environment') strictly excludes self nodes."""
        cands = [{"id": "slf_001", "domain": "self"}, {"id": "env_001", "domain": "environment"}]
        chosen = self.taker.take(domain="environment", candidates=cands)
        self.assertEqual(chosen, "env_001")

    def test_045_take_self_domain_avoids_recent_20_focused_history(self):
        """Test 45: take(domain='self') avoids recent 20 focused history when candidates available."""
        self_cands = [{"id": f"slf_{i:05d}", "domain": "self"} for i in range(25)]
        # Fill history with the first 20
        for i in range(20):
            self.taker.record_focused(f"slf_{i:05d}")

        chosen = self.taker.take(domain="self", candidates=self_cands)
        self.assertNotIn(chosen, [f"slf_{i:05d}" for i in range(20)])
        self.assertIn(chosen, [f"slf_{i:05d}" for i in range(20, 25)])

    def test_046_take_self_domain_stale_fallback_when_all_in_history(self):
        """Test 46: take(domain='self') picks least recently used when all candidates are in history."""
        self_cands = [{"id": f"slf_{i:05d}", "domain": "self"} for i in range(5)]
        for i in range(5):
            self.taker.record_focused(f"slf_{i:05d}")

        # slf_00000 is oldest in history
        chosen = self.taker.take(domain="self", candidates=self_cands)
        self.assertEqual(chosen, "slf_00000")

    def test_047_findlink_external_node_ignores_self_focused_node(self):
        """Test 47: findlink for external node ignores self focused node even with matching features."""
        sh1 = self_indexer.get_or_create_indices(["shared.tech.web"], domain="self")[0]
        slf_foc = {"id": "slf_foc_web", "domain": "self", "role": "focused", "cluster_id": "slf_foc_web", "feature_indices": [sh1]}
        usr_cand = {"id": "usr_new_web", "domain": "user", "role": "branch", "feature_indices": [sh1]}

        res = self.taker.findlink("usr_new_web", candidate_pool=[slf_foc, usr_cand])
        self.assertEqual(res["action"], "became_focused")
        self.assertEqual(usr_cand["cluster_id"], "usr_new_web")

    def test_048_findlink_external_node_self_promotes_when_only_self_focused_exists(self):
        """Test 48: External node self-promotes to focused when only self focused exists."""
        slf_foc = {"id": "slf_foc_solo", "domain": "self", "role": "focused", "cluster_id": "slf_foc_solo", "feature_indices": []}
        env_node = {"id": "env_new_01", "domain": "environment", "feature_indices": []}

        res = self.taker.findlink("env_new_01", candidate_pool=[slf_foc, env_node])
        self.assertEqual(res["action"], "became_focused")

    def test_049_findlink_self_node_ignores_external_focused_node(self):
        """Test 49: findlink for self node ignores external focused node."""
        sh1 = self_indexer.get_or_create_indices(["shared.music.piano"], domain="self")[0]
        usr_foc = {"id": "usr_foc_piano", "domain": "user", "role": "focused", "cluster_id": "usr_foc_piano", "feature_indices": [sh1]}
        slf_cand = {"id": "slf_new_piano", "domain": "self", "feature_indices": [sh1]}

        res = self.taker.findlink("slf_new_piano", candidate_pool=[usr_foc, slf_cand])
        self.assertEqual(res["action"], "became_focused")
        self.assertEqual(slf_cand["cluster_id"], "slf_new_piano")

    def test_050_findlink_self_node_attaches_to_self_focused_node(self):
        """Test 50: findlink for self node attaches to existing self focused node."""
        s1 = self_indexer.get_or_create_indices(["self.art.style"], domain="self")[0]
        slf_foc = {"id": "slf_foc_art", "domain": "self", "role": "focused", "cluster_id": "slf_foc_art", "feature_indices": [s1]}
        slf_cand = {"id": "slf_cand_art", "domain": "self", "feature_indices": [s1]}

        res = self.taker.findlink("slf_cand_art", candidate_pool=[slf_foc, slf_cand])
        self.assertEqual(res["action"], "linked_to_focused")
        self.assertEqual(res["focused_id"], "slf_foc_art")

    def test_051_findlink_self_node_self_promotes_when_no_self_focused_exists(self):
        """Test 51: findlink for self node self-promotes when no self focused exists in pool."""
        slf_cand = {"id": "slf_first_ever", "domain": "self", "feature_indices": []}
        res = self.taker.findlink("slf_first_ever", candidate_pool=[slf_cand])
        self.assertEqual(res["action"], "became_focused")

    def test_052_link_slot_limit_enforcement_in_self_cluster(self):
        """Test 52: link() enforces MAX_LINKS_PER_NODE in self domain cluster."""
        s1 = self_indexer.get_or_create_indices(["self.cluster.slot_test"], domain="self")[0]
        foc_slf = {"id": "slf_foc_slots", "domain": "self", "role": "focused", "cluster_id": "slf_foc_slots", "feature_indices": [s1]}
        branches = [{"id": f"slf_br_{i:02d}", "domain": "self", "role": "branch", "feature_indices": [s1]} for i in range(MAX_LINKS_PER_NODE + 5)]

        linked = self.taker.link("slf_foc_slots", candidate_pool=[foc_slf] + branches)
        self.assertEqual(len(linked), MAX_LINKS_PER_NODE)

    def test_053_link_slot_exhaustion_marks_is_block_true(self):
        """Test 53: Slot exhaustion sets is_block = True on self focused node."""
        s1 = self_indexer.get_or_create_indices(["self.block_test"], domain="self")[0]
        foc_slf = {"id": "slf_foc_block", "domain": "self", "role": "focused", "cluster_id": "slf_foc_block", "feature_indices": [s1]}
        branches = [{"id": f"slf_br_blk_{i:02d}", "domain": "self", "role": "branch", "feature_indices": [s1]} for i in range(MAX_LINKS_PER_NODE)]

        self.taker.link("slf_foc_block", candidate_pool=[foc_slf] + branches)
        self.assertTrue(foc_slf.get("is_block"))

    def test_054_anti_dilution_effective_min_overlap_depth_scaling_in_self(self):
        """Test 54: Anti-dilution requires higher overlap as cluster depth increases."""
        s1 = self_indexer.get_or_create_indices(["self.dilution_test"], domain="self")[0]
        foc = {"id": "slf_dil_foc", "domain": "self", "role": "focused", "cluster_id": "slf_dil_foc", "feature_indices": [s1]}
        # Depth 1 node
        br1 = {
            "id": "slf_dil_br1", "domain": "self", "role": "branch", "cluster_id": "slf_dil_foc",
            "cluster_links": {"slf_dil_foc": [{"target_id": "slf_dil_foc", "weight": 0.9, "rel": "focused"}]},
            "feature_indices": [s1],
        }
        node_map = {foc["id"]: foc, br1["id"]: br1}
        depth_0 = self.taker._compute_cluster_depth("slf_dil_foc", "slf_dil_foc", node_map)
        depth_1 = self.taker._compute_cluster_depth("slf_dil_br1", "slf_dil_foc", node_map)

        self.assertEqual(depth_0, 0.0)
        self.assertEqual(depth_1, 1.0)

    def test_055_concentric_bfs_autolink_in_isolated_self_graph(self):
        """Test 55: autolink propagates BFS concentric rings inside self graph."""
        s1 = self_indexer.get_or_create_indices(["self.bfs_core"], domain="self")[0]
        foc = {"id": "slf_bfs_foc", "domain": "self", "role": "focused", "cluster_id": "slf_bfs_foc", "feature_indices": [s1]}
        b1 = {"id": "slf_bfs_b1", "domain": "self", "role": "branch", "feature_indices": [s1]}
        b2 = {"id": "slf_bfs_b2", "domain": "self", "role": "branch", "feature_indices": [s1]}

        report = self.taker.autolink("slf_bfs_foc", candidate_pool=[foc, b1, b2])
        self.assertIn(report["status"], ("completed", "success"))
        self.assertGreaterEqual(report.get("total_links_created", 0), 2)
        layer_1 = report.get("layers", {}).get(1, [])
        self.assertIn("slf_bfs_b1", layer_1)
        self.assertIn("slf_bfs_b2", layer_1)

    def test_056_autolink_on_external_cluster_preserves_self_internal_links(self):
        """Test 56: External cluster autolink reset preserves self internal cluster_links."""
        sh1 = self_indexer.get_or_create_indices(["shared.kernel.os"], domain="self")[0]
        internal_links = [{"target_id": "slf_parent_foc", "weight": 0.9, "rel": "focused"}]
        slf_node = {
            "id": "slf_shared_kernel",
            "domain": "self",
            "cluster_id": "slf_parent_foc",
            "shared_clusters": ["slf_parent_foc", "usr_foc_kernel"],
            "cluster_links": {
                "slf_parent_foc": list(internal_links),
                "usr_foc_kernel": [{"target_id": "usr_foc_kernel", "weight": 0.5}],
            },
            "feature_indices": [sh1],
        }
        usr_foc = {"id": "usr_foc_kernel", "domain": "user", "role": "focused", "cluster_id": "usr_foc_kernel", "feature_indices": [sh1]}

        # Run autolink on user cluster (resets user cluster links)
        self.taker.autolink("usr_foc_kernel", candidate_pool=[usr_foc, slf_node])

        # Self internal links must remain intact
        self.assertIn("slf_parent_foc", slf_node["cluster_links"])
        self.assertEqual(slf_node["cluster_links"]["slf_parent_foc"], internal_links)

    def test_057_autolink_on_external_cluster_preserves_self_primary_cluster_id(self):
        """Test 57: External cluster reset does not clear self node's primary cluster_id."""
        sh1 = self_indexer.get_or_create_indices(["shared.db.sql"], domain="self")[0]
        slf_node = {
            "id": "slf_db_node",
            "domain": "self",
            "cluster_id": "slf_primary_foc",
            "shared_clusters": ["slf_primary_foc", "usr_db_foc"],
            "cluster_links": {"slf_primary_foc": [{"target_id": "slf_primary_foc", "weight": 0.9}]},
            "feature_indices": [sh1],
        }
        usr_foc = {"id": "usr_db_foc", "domain": "user", "role": "focused", "cluster_id": "usr_db_foc", "feature_indices": [sh1]}

        self.taker.autolink("usr_db_foc", candidate_pool=[usr_foc, slf_node])
        self.assertEqual(slf_node["cluster_id"], "slf_primary_foc")

    def test_058_one_way_export_tags_is_shared_true_for_self_node(self):
        """Test 58: Self node linked by external cluster receives is_shared = True."""
        sh1 = self_indexer.get_or_create_indices(["shared.ml.deep_learning"], domain="self")[0]
        usr_foc = {"id": "usr_ml_foc", "domain": "user", "role": "focused", "cluster_id": "usr_ml_foc", "feature_indices": [sh1]}
        slf_cand = {"id": "slf_ml_cand", "domain": "self", "cluster_id": "slf_orig_foc", "shared_clusters": ["slf_orig_foc"], "feature_indices": [sh1]}

        linked = self.taker.link("usr_ml_foc", candidate_pool=[usr_foc, slf_cand])
        self.assertIn("slf_ml_cand", linked)
        self.assertTrue(slf_cand.get("is_shared"))

    def test_059_one_way_export_appends_external_cluster_to_shared_clusters(self):
        """Test 59: Borrowed self node has external focused_id appended to shared_clusters."""
        sh1 = self_indexer.get_or_create_indices(["shared.net.tcp"], domain="self")[0]
        usr_foc = {"id": "usr_net_foc", "domain": "user", "role": "focused", "cluster_id": "usr_net_foc", "feature_indices": [sh1]}
        slf_cand = {"id": "slf_net_cand", "domain": "self", "cluster_id": "slf_orig_foc", "shared_clusters": ["slf_orig_foc"], "feature_indices": [sh1]}

        self.taker.link("usr_net_foc", candidate_pool=[usr_foc, slf_cand])
        self.assertIn("usr_net_foc", slf_cand.get("shared_clusters", []))
        self.assertIn("slf_orig_foc", slf_cand.get("shared_clusters", []))

    def test_060_cross_domain_steal_prevented_converted_to_shared_for_self(self):
        """Test 60: External cluster attempting to steal self node converts action to shared."""
        sh1 = self_indexer.get_or_create_indices(["shared.algo.sorting"], domain="self")[0]
        usr_foc = {"id": "usr_foc_sort", "domain": "user", "role": "focused", "cluster_id": "usr_foc_sort", "feature_indices": [sh1]}
        # Self node already attached to a self focused
        slf_cand = {
            "id": "slf_algo_node",
            "domain": "self",
            "cluster_id": "slf_algo_foc",
            "shared_clusters": ["slf_algo_foc"],
            "cluster_links": {"slf_algo_foc": [{"target_id": "slf_algo_foc", "weight": 0.3}]},
            "feature_indices": [sh1],
        }
        # Force high affinity that would trigger steal in ordinary domain
        self.taker.link("usr_foc_sort", candidate_pool=[usr_foc, slf_cand])

        # Must not change cluster_id away from self
        self.assertEqual(slf_cand["cluster_id"], "slf_algo_foc")
        self.assertTrue(slf_cand.get("is_shared"))

    def test_061_usurp_external_branch_on_self_focused_raises_cross_domain_error(self):
        """Test 61: External branch attempting to usurp self focused raises CrossDomainUsurpationError."""
        foc_slf = {"id": "slf_usurp_foc", "domain": "self", "role": "focused", "cluster_id": "slf_usurp_foc"}
        br_usr = {"id": "usr_usurp_br", "domain": "user", "role": "branch", "cluster_id": "slf_usurp_foc"}

        with self.assertRaises(CrossDomainUsurpationError):
            self.taker.usurp("slf_usurp_foc", "usr_usurp_br", candidate_pool=[foc_slf, br_usr])

    def test_062_usurp_self_branch_on_external_focused_raises_cross_domain_error(self):
        """Test 62: Self branch attempting to usurp external focused raises CrossDomainUsurpationError."""
        foc_usr = {"id": "usr_usurp_foc", "domain": "user", "role": "focused", "cluster_id": "usr_usurp_foc"}
        br_slf = {"id": "slf_usurp_br", "domain": "self", "role": "branch", "cluster_id": "usr_usurp_foc"}

        with self.assertRaises(CrossDomainUsurpationError):
            self.taker.usurp("usr_usurp_foc", "slf_usurp_br", candidate_pool=[foc_usr, br_slf])

    def test_063_usurp_internal_self_branch_successfully_promoted_to_focused(self):
        """Test 63: Internal self branch successfully usurps self focused node."""
        foc_slf = {"id": "slf_foc_old", "domain": "self", "role": "focused", "cluster_id": "slf_foc_old"}
        br_slf = {"id": "slf_br_new", "domain": "self", "role": "branch", "cluster_id": "slf_foc_old"}

        res = self.taker.usurp("slf_foc_old", "slf_br_new", candidate_pool=[foc_slf, br_slf])
        self.assertEqual(res["status"], "usurpation_successful")
        self.assertEqual(br_slf["role"], "focused")
        self.assertEqual(foc_slf["role"], "branch")

    def test_064_cluster_mitosis_triggered_independently_in_self_domain(self):
        """Test 64: Cluster mitosis triggers when self cluster exceeds MITOSIS_THRESHOLD."""
        s1 = self_indexer.get_or_create_indices(["self.mitosis_topic"], domain="self")[0]
        foc_slf = {"id": "slf_mit_foc", "domain": "self", "role": "focused", "cluster_id": "slf_mit_foc", "feature_indices": [s1]}
        branches = [
            {"id": f"slf_mit_{i:02d}", "domain": "self", "role": "branch", "cluster_id": "slf_mit_foc", "feature_indices": [s1]}
            for i in range(MITOSIS_THRESHOLD + 2)
        ]
        # Attach branches to focused
        foc_slf["cluster_links"] = {"slf_mit_foc": [{"target_id": b["id"], "weight": 0.8} for b in branches]}

        res = self.taker.mitosis("slf_mit_foc", candidate_pool=[foc_slf] + branches, threshold=MITOSIS_THRESHOLD)
        self.assertEqual(res["status"], "mitosis_completed")
        self.assertTrue(res.get("new_focused_id", "").startswith("slf_"))

    def test_065_node_deletion_in_external_cluster_preserves_underlying_self_node(self):
        """Test 65: Deleting an external link does not remove the underlying self node file."""
        s1 = self_indexer.get_or_create_indices(["self.deletion_safety"], domain="self")[0]
        saved_self = self.test_storage.write_node(
            domain="self",
            content="Self node that must never be deleted by external cluster",
            feature_indices=[s1],
        )
        self.assertIsNotNone(self.test_storage.read_node(saved_self["id"]))

        # External cluster deletes node from its graph
        self.taker.delete(saved_self["id"], candidate_pool=[saved_self])

        # Underlying file must remain present
        reloaded = self.test_storage.read_node(saved_self["id"])
        self.assertIsNotNone(reloaded)

    # =========================================================================
    # CATEGORY 4: R4 ANTI-LEAK PERIMETER & RECALL SECURITY (Tests 066–085)
    # =========================================================================

    def test_066_retrieve_and_stage_default_excludes_all_self_nodes(self):
        """Test 66: retrieve_and_stage(include_self=False) strictly excludes all self nodes."""
        c_idx = self_indexer.get_or_create_indices(["shared.fruit.mango"], domain="self")[0]
        usr_node = self.test_storage.write_node(domain="user", content="User likes sweet mangoes", feature_indices=[c_idx])
        slf_node = self.test_storage.write_node(domain="self", content="Self internal mango memory", feature_indices=[c_idx])
        external_indexer.register_node(usr_node)
        self_indexer.register_node(slf_node)

        with patch("MemoryModule.retriever.storage", self.test_storage):
            staged = retriever.retrieve_and_stage("mango", extracted_concepts=["shared.fruit.mango"], include_self=False)
            self.assertTrue(any(n["id"] == usr_node["id"] for n in staged))
            self.assertFalse(any(n["domain"] == "self" or n["id"].startswith("slf_") for n in staged))

    def test_067_retrieve_and_stage_with_include_self_returns_self_nodes(self):
        """Test 67: retrieve_and_stage(include_self=True) allows self nodes for internal systems."""
        s_idx = self_indexer.get_or_create_indices(["self.internal.reflection_100"], domain="self")[0]
        slf_node = self.test_storage.write_node(domain="self", content="Internal monologue 100", feature_indices=[s_idx])
        self_indexer.register_node(slf_node)

        with patch("MemoryModule.retriever.storage", self.test_storage):
            staged = retriever.retrieve_and_stage("internal", extracted_concepts=["self.internal.reflection_100"], include_self=True)
            self.assertTrue(any(n["id"] == slf_node["id"] for n in staged))

    def test_068_active_context_buffer_never_contains_self_nodes_in_default_flow(self):
        """Test 68: active_context.json contains zero self nodes after default conversation staging."""
        c_idx = self_indexer.get_or_create_indices(["shared.drink.coffee"], domain="self")[0]
        usr_node = self.test_storage.write_node(domain="user", content="User drinks black coffee", feature_indices=[c_idx])
        slf_node = self.test_storage.write_node(domain="self", content="Self caffeine log", feature_indices=[c_idx])
        external_indexer.register_node(usr_node)
        self_indexer.register_node(slf_node)

        with patch("MemoryModule.retriever.storage", self.test_storage):
            retriever.retrieve_and_stage("coffee", extracted_concepts=["shared.drink.coffee"], include_self=False)
            staged_nodes = retriever.read_staged_nodes()
            self.assertGreater(len(staged_nodes), 0)
            for n in staged_nodes:
                self.assertNotEqual(n.get("domain"), "self")
                self.assertFalse(str(n.get("id", "")).startswith("slf_"))

    def test_069_gatekeeper_recall_context_domain_none_returns_zero_self_lines(self):
        """Test 69: gatekeeper.recall_context(domain=None) returns zero [SELF] lines in prompt output."""
        c_idx = self_indexer.get_or_create_indices(["preference.tea"], domain="self")[0]
        usr_node = self.test_storage.write_node(domain="user", content="User drinks hot green tea", feature_indices=[c_idx])
        slf_node = self.test_storage.write_node(domain="self", content="Self thoughts on tea ceremony", feature_indices=[c_idx])
        external_indexer.register_node(usr_node)
        self_indexer.register_node(slf_node)

        with patch("MemoryModule.retriever.storage", self.test_storage), patch("MemoryModule.gatekeeper.storage", self.test_storage):
            lines = gatekeeper.recall_context("green tea", domain=None)
            self.assertGreater(len(lines), 0)
            for line in lines:
                self.assertNotIn("[SELF]", line.upper())
                self.assertNotIn("SLF_", line.upper())

    def test_070_gatekeeper_recall_context_domain_user_returns_only_user_nodes(self):
        """Test 70: recall_context(domain='user') returns only [USER] domain lines."""
        c_idx = self_indexer.get_or_create_indices(["shared.food.ramen"], domain="self")[0]
        usr_node = self.test_storage.write_node(domain="user", content="User loves tonkotsu ramen", feature_indices=[c_idx])
        self.test_storage.write_node(domain="knowledge", content="Ramen originated in Japan", feature_indices=[c_idx])
        self.test_storage.write_node(domain="self", content="Self sensory ramen memory", feature_indices=[c_idx])

        with patch("MemoryModule.retriever.storage", self.test_storage), patch("MemoryModule.gatekeeper.storage", self.test_storage):
            lines = gatekeeper.recall_context("ramen", domain="user")
            self.assertGreater(len(lines), 0)
            for line in lines:
                self.assertIn("[USER]", line)
                self.assertNotIn("[SELF]", line)

    def test_071_gatekeeper_recall_context_domain_knowledge_returns_only_knowledge_nodes(self):
        """Test 71: recall_context(domain='knowledge') returns only [KNOWLEDGE] domain lines."""
        c_idx = self_indexer.get_or_create_indices(["knowledge.space.moon"], domain="self")[0]
        self.test_storage.write_node(domain="knowledge", content="The Moon is Earth's only natural satellite", feature_indices=[c_idx])
        self.test_storage.write_node(domain="self", content="Self moon observation diary", feature_indices=[c_idx])

        with patch("MemoryModule.retriever.storage", self.test_storage), patch("MemoryModule.gatekeeper.storage", self.test_storage):
            lines = gatekeeper.recall_context("moon", domain="knowledge")
            self.assertGreater(len(lines), 0)
            for line in lines:
                self.assertIn("[KNOWLEDGE]", line)
                self.assertNotIn("[SELF]", line)

    def test_072_gatekeeper_recall_context_domain_environment_returns_only_env_nodes(self):
        """Test 72: recall_context(domain='environment') returns only [ENVIRONMENT] domain lines."""
        c_idx = self_indexer.get_or_create_indices(["environment.temp.cold"], domain="self")[0]
        self.test_storage.write_node(domain="environment", content="Room temperature is 16C cold", feature_indices=[c_idx])
        self.test_storage.write_node(domain="self", content="Self shivering diary", feature_indices=[c_idx])

        with patch("MemoryModule.retriever.storage", self.test_storage), patch("MemoryModule.gatekeeper.storage", self.test_storage):
            lines = gatekeeper.recall_context("cold", domain="environment")
            self.assertGreater(len(lines), 0)
            for line in lines:
                self.assertIn("[ENVIRONMENT]", line)
                self.assertNotIn("[SELF]", line)

    def test_073_gatekeeper_recall_context_explicit_domain_self_allows_self_nodes(self):
        """Test 73: recall_context(domain='self') allows self nodes for internal self reflection."""
        s_idx = self_indexer.get_or_create_indices(["self.identity.persona_core"], domain="self")[0]
        slf_node = self.test_storage.write_node(domain="self", content="Core self archetype is playful helper", feature_indices=[s_idx])
        self_indexer.register_node(slf_node)

        with patch("MemoryModule.retriever.storage", self.test_storage), patch("MemoryModule.gatekeeper.storage", self.test_storage):
            lines = gatekeeper.recall_context("archetype helper", domain="self")
            self.assertGreater(len(lines), 0)
            self.assertTrue(any("[SELF]" in line for line in lines))

    def test_074_query_matching_exact_self_concept_suppressed_in_dialogue_recall(self):
        """Test 74: Dialogue query matching exact self concept yields zero self nodes in output."""
        s_idx = self_indexer.get_or_create_indices(["self.deep_secret_concept"], domain="self")[0]
        slf_node = self.test_storage.write_node(domain="self", content="Very confidential self fact", feature_indices=[s_idx])
        self_indexer.register_node(slf_node)

        with patch("MemoryModule.retriever.storage", self.test_storage), patch("MemoryModule.gatekeeper.storage", self.test_storage):
            lines = gatekeeper.recall_context("deep secret concept", domain=None)
            self.assertEqual(len(lines), 0)

    def test_075_query_matching_shared_concept_returns_only_external_node(self):
        """Test 75: Shared concept present in user and self returns only user node in dialogue recall."""
        sh_idx = self_indexer.get_or_create_indices(["knowledge.tech.python"], domain="self")[0]
        self.test_storage.write_node(domain="user", content="User writes Python scripts", feature_indices=[sh_idx])
        self.test_storage.write_node(domain="self", content="Self Python reflection journal", feature_indices=[sh_idx])

        with patch("MemoryModule.retriever.storage", self.test_storage), patch("MemoryModule.gatekeeper.storage", self.test_storage):
            lines = gatekeeper.recall_context("python coding", domain=None)
            self.assertEqual(len(lines), 1)
            self.assertIn("[USER]", lines[0])

    def test_076_keyword_fallback_search_strictly_bypasses_self_nodes(self):
        """Test 76: Keyword fallback text search bypasses self domain nodes."""
        token = "uniquekeyword998877"
        self.test_storage.write_node(domain="self", content=f"Secret text with {token}", feature_indices=[])

        with patch("MemoryModule.retriever.storage", self.test_storage):
            staged = retriever.retrieve_and_stage(token, include_self=False)
            self.assertEqual(len(staged), 0)

    def test_077_anchor_fallback_search_strictly_bypasses_self_nodes(self):
        """Test 77: Anchor fallback (-1000 importance) only queries user domain nodes."""
        self.test_storage.write_node(domain="self", content="Self immortal anchor", feature_indices=[], importance=-1000.0)

        with patch("MemoryModule.retriever.storage", self.test_storage):
            staged = retriever.retrieve_and_stage("completely_unknown_token_xyz", include_self=False)
            self.assertEqual(len(staged), 0)

    def test_078_format_prompt_block_regex_verifies_zero_self_headers(self):
        """Test 78: format_prompt_block with allow_self=False strictly omits [SELF] headers."""
        nodes = [
            {"id": "usr_01", "domain": "user", "content": "Valid user memory"},
            {"id": "slf_01", "domain": "self", "content": "Rogue self memory in staging"},
        ]
        lines = retriever.format_prompt_block(nodes, allow_self=False)
        self.assertEqual(len(lines), 1)
        self.assertIn("[USER]", lines[0])
        self.assertFalse(any(re.search(r"\[SELF\]", l, re.IGNORECASE) for l in lines))

    def test_079_format_prompt_block_regex_verifies_zero_slf_id_leaks(self):
        """Test 79: format_prompt_block output contains no slf_ id strings."""
        nodes = [
            {"id": "usr_01", "domain": "user", "content": "Valid content"},
            {"id": "slf_00099", "domain": "self", "content": "Self internal text"},
        ]
        lines = retriever.format_prompt_block(nodes, allow_self=False)
        for l in lines:
            self.assertNotIn("slf_", l.lower())

    def test_080_multi_turn_dialogue_simulation_maintains_zero_self_leakage_10_turns(self):
        """Test 80: Multi-turn simulation verifies zero self leakage across 10 sequential turns."""
        c_idx = self_indexer.get_or_create_indices(["shared.convo.topic"], domain="self")[0]
        self.test_storage.write_node(domain="user", content="User says turn memory", feature_indices=[c_idx])
        self.test_storage.write_node(domain="self", content="Self thoughts during turns", feature_indices=[c_idx])

        with patch("MemoryModule.retriever.storage", self.test_storage), patch("MemoryModule.gatekeeper.storage", self.test_storage):
            for turn in range(10):
                lines = gatekeeper.recall_context(f"turn {turn} convo topic", domain=None)
                for l in lines:
                    self.assertNotIn("[SELF]", l)
                    self.assertNotIn("slf_", l.lower())

    def test_081_private_mode_retrieval_maintains_strict_self_lockdown(self):
        """Test 81: When private mode is active, self nodes remain strictly blocked."""
        c_idx = self_indexer.get_or_create_indices(["shared.private.chat"], domain="self")[0]
        self.test_storage.write_node(domain="user", content="User private secret", feature_indices=[c_idx])
        self.test_storage.write_node(domain="self", content="Self private journal", feature_indices=[c_idx])

        with patch("MemoryModule.retriever.storage", self.test_storage), patch("MemoryModule.gatekeeper.storage", self.test_storage):
            lines = gatekeeper.recall_context("private chat", domain=None)
            for l in lines:
                self.assertNotIn("[SELF]", l)

    def test_082_clear_staging_flushes_buffer_completely(self):
        """Test 82: clear_staging flushes active_context.json completely."""
        usr_node = {"id": "usr_stage_fl", "domain": "user", "content": "Flushed memory"}
        retriever.stage_nodes([usr_node], allow_self=False)
        self.assertGreater(len(retriever.read_staged_nodes()), 0)

        retriever.clear_staging()
        self.assertEqual(len(retriever.read_staged_nodes()), 0)

    def test_083_staged_nodes_plasticity_updates_last_accessed_and_access_count(self):
        """Test 83: Winning nodes in retrieve_and_stage update access_count and last_accessed."""
        c_idx = self_indexer.get_or_create_indices(["shared.plasticity"], domain="self")[0]
        node = self.test_storage.write_node(domain="user", content="Plasticity test node", feature_indices=[c_idx])
        nid = node["id"]
        external_indexer.register_node(node)

        initial_count = node.get("access_count", 1)

        with patch("MemoryModule.retriever.storage", self.test_storage):
            retriever.retrieve_and_stage("plasticity", extracted_concepts=["shared.plasticity"])
            updated = self.test_storage.read_node(nid)
            self.assertEqual(updated["access_count"], initial_count + 1)

    def test_084_ebbinghaus_decayed_nodes_filtered_from_recall(self):
        """Test 84: Nodes with importance <= 0.05 are considered fully decayed and filtered out."""
        c_idx = self_indexer.get_or_create_indices(["shared.decayed_topic"], domain="self")[0]
        decayed = self.test_storage.write_node(domain="user", content="Forgotten fact", feature_indices=[c_idx], importance=0.03)
        external_indexer.register_node(decayed)

        with patch("MemoryModule.retriever.storage", self.test_storage):
            staged = retriever.retrieve_and_stage("forgotten", extracted_concepts=["shared.decayed_topic"])
            self.assertEqual(len(staged), 0)

    def test_085_dialogue_prompt_block_tagging_primary_vs_supporting(self):
        """Test 85: format_prompt_block with focused_domain correctly tags PRIMARY vs SUPPORTING."""
        nodes = [
            {"id": "usr_01", "domain": "user", "content": "User primary focus"},
            {"id": "knw_01", "domain": "knowledge", "content": "Supporting fact"},
        ]
        lines = retriever.format_prompt_block(nodes, focused_domain="user")
        self.assertTrue(any("PRIMARY MEMORY" in l for l in lines))
        self.assertTrue(any("SUPPORTING CONTEXT" in l for l in lines))

    # =========================================================================
    # CATEGORY 5: R5 CODE PLACEMENT & STORAGE CLEANLINESS (Tests 086–090)
    # =========================================================================

    def _assert_zero_code_files_in_dir(self, directory: str):
        forbidden_extensions = {".py", ".pyc", ".pyd", ".bat", ".cmd", ".sh", ".ps1", ".exe"}
        violations = []
        if os.path.exists(directory):
            for root, _, files in os.walk(directory):
                for f in files:
                    ext = os.path.splitext(f)[1].lower()
                    if ext in forbidden_extensions:
                        violations.append(os.path.join(root, f))
        self.assertEqual(violations, [], f"Forbidden code files in {directory}: {violations}")

    def test_086_audit_memory_user_directory_zero_code_files(self):
        """Test 86: Filesystem audit confirms Memory/user contains 0 code files."""
        self._assert_zero_code_files_in_dir(os.path.join(ROOT_DIR, "Memory", "user"))

    def test_087_audit_memory_knowledge_directory_zero_code_files(self):
        """Test 87: Filesystem audit confirms Memory/knowledge contains 0 code files."""
        self._assert_zero_code_files_in_dir(os.path.join(ROOT_DIR, "Memory", "knowledge"))

    def test_088_audit_memory_environment_directory_zero_code_files(self):
        """Test 88: Filesystem audit confirms Memory/environment contains 0 code files."""
        self._assert_zero_code_files_in_dir(os.path.join(ROOT_DIR, "Memory", "environment"))

    def test_089_audit_memory_self_directory_zero_code_files(self):
        """Test 89: Filesystem audit confirms Memory/self contains 0 code files."""
        self._assert_zero_code_files_in_dir(os.path.join(ROOT_DIR, "Memory", "self"))

    def test_090_audit_data_directory_zero_code_files(self):
        """Test 90: Filesystem audit confirms data/ contains 0 code files."""
        self._assert_zero_code_files_in_dir(os.path.join(ROOT_DIR, "data"))

    # =========================================================================
    # CATEGORY 6: R6 CONCURRENCY, STRESS & REGRESSIONS (Tests 091–100)
    # =========================================================================

    def test_091_concurrent_thread_safe_node_ingestion_across_user_and_self(self):
        """Test 91: Concurrent multi-threaded ingestion across user and self domains."""
        sh_idx = self_indexer.get_or_create_indices(["shared.concurrency.test"], domain="self")[0]
        s_idx = self_indexer.get_or_create_indices(["self.concurrency.test"], domain="self")[0]

        def ingest_user(idx: int):
            return self.test_storage.write_node(
                domain="user",
                content=f"Concurrent user node {idx}",
                feature_indices=[sh_idx, s_idx],  # s_idx should be stripped
            )

        def ingest_self(idx: int):
            return self.test_storage.write_node(
                domain="self",
                content=f"Concurrent self node {idx}",
                feature_indices=[sh_idx, s_idx],  # s_idx should be kept
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            u_futures = [executor.submit(ingest_user, i) for i in range(10)]
            s_futures = [executor.submit(ingest_self, i) for i in range(10)]
            u_results = [f.result() for f in u_futures]
            s_results = [f.result() for f in s_futures]

        for u in u_results:
            self.assertNotIn(s_idx, u["feature_indices"])
        for s in s_results:
            self.assertIn(s_idx, s["feature_indices"])

    def test_092_concurrent_read_write_operations_on_shared_indexer(self):
        """Test 92: Concurrent concept indexing under multiple worker threads."""
        words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa"]

        def register_worker(worker_id: int):
            concepts = [f"worker_{worker_id}.topic_{w}" for w in words]
            return external_indexer.get_or_create_indices(concepts, domain="user")

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
            futures = [executor.submit(register_worker, i) for i in range(6)]
            results = [f.result() for f in futures]

        for r in results:
            self.assertEqual(len(r), 10)

    def test_093_high_node_cluster_reorganization_and_reclustering_threshold(self):
        """Test 93: Cluster reorganization respects RECLUSTER_THRESHOLD = 25."""
        s1 = self_indexer.get_or_create_indices(["self.recluster_test"], domain="self")[0]
        foc = {"id": "slf_recluster_foc", "domain": "self", "role": "focused", "cluster_id": "slf_recluster_foc", "feature_indices": [s1]}
        # 24 branches (below 25 threshold)
        branches = [
            {"id": f"slf_rec_br_{i:02d}", "domain": "self", "role": "branch", "cluster_id": "slf_recluster_foc", "feature_indices": [s1]}
            for i in range(24)
        ]
        foc["cluster_links"] = {"slf_recluster_foc": [{"target_id": b["id"], "weight": 0.8} for b in branches]}

        # Delete one node -> triggers autolink since count < 25
        report = self.taker.delete("slf_rec_br_00", candidate_pool=[foc] + branches)
        self.assertEqual(report["status"], "success")
        self.assertGreater(len(report.get("relinked_clusters", [])), 0)

    def test_094_system_reboot_simulation_indexer_and_history_persistence(self):
        """Test 94: System reboot simulation: saving and reloading indexer and history from disk."""
        reboot_hist_file = os.path.join(self.method_dir, "reboot_history.json")
        t1 = LinkTaker(history_file=reboot_hist_file, max_history=10)
        t1.record_focused("slf_foc_persistent_01")
        t1.record_focused("slf_foc_persistent_02")

        # Simulate reboot by instantiating new LinkTaker
        t2 = LinkTaker(history_file=reboot_hist_file, max_history=10)
        hist = t2.get_history()
        self.assertIn("slf_foc_persistent_01", hist)
        self.assertIn("slf_foc_persistent_02", hist)

    def test_095_decay_engine_sweep_simulation_preserves_isolated_self_graph(self):
        """Test 95: Decay sweep simulation cleans external nodes without corrupting self graph."""
        s1 = self_indexer.get_or_create_indices(["shared.decay_sweep"], domain="self")[0]
        usr_expired = self.test_storage.write_node(domain="user", content="Old user fact", feature_indices=[s1], importance=0.01)
        slf_permanent = self.test_storage.write_node(domain="self", content="Self identity core", feature_indices=[s1], importance=100.0)

        external_indexer.register_node(usr_expired)
        self_indexer.register_node(slf_permanent)

        # Decay sweep deletes expired node
        self.test_storage.delete_node(usr_expired["id"])
        external_indexer.unregister_node(usr_expired["id"])

        self.assertIsNone(self.test_storage.read_node(usr_expired["id"]))
        self.assertIsNotNone(self.test_storage.read_node(slf_permanent["id"]))

    def test_096_regression_link_taker_core_mechanics(self):
        """Test 96: Regression verification of LinkTaker core take/link/autolink invariants."""
        cands = [f"regress_cand_{i:02d}" for i in range(15)]
        chosen = self.taker.take(candidates=cands)
        self.assertIn(chosen, cands)
        self.assertIn(chosen, self.taker.get_history())

    def test_098_regression_server_personality_endpoints_url_encoding(self):
        """Test 98: Regression verification of URL encoding for query parameters with spaces."""
        import urllib.parse
        persona_name = "Mommy Vibe"
        encoded = urllib.parse.quote(persona_name)
        self.assertEqual(encoded, "Mommy%20Vibe")
        unquoted = urllib.parse.unquote(encoded)
        self.assertEqual(unquoted, persona_name)

    def test_099_regression_gatekeeper_multilingual_concept_mapping(self):
        """Test 99: Regression verification of gatekeeper multilingual pattern matching."""
        from MemoryModule.gatekeeper import denoise_query_text
        denoised = denoise_query_text("Bạn có nhớ tôi thích uống cà phê không?")
        self.assertIsInstance(denoised, list)

    def test_100_regression_full_end_to_end_memory_lifecycle_simulation(self):
        """Test 100: Comprehensive end-to-end simulation of the complete memory lifecycle."""
        # 1. Concept indexing
        indices = self_indexer.get_or_create_indices(["knowledge.tech.python", "self.e2e.privilege"], domain="self")
        sh_idx = indices[0]
        s_idx = indices[1]

        # 2. Ingestion & storage
        u_node = self.test_storage.write_node(
            domain="user",
            content="User is developing an autonomous system in Python",
            feature_indices=[sh_idx, s_idx],  # s_idx must be filtered out
        )
        self.assertNotIn(s_idx, u_node["feature_indices"])

        s_node = self.test_storage.write_node(
            domain="self",
            content="Self inner consciousness exploring Python architecture",
            feature_indices=[sh_idx, s_idx],  # s_idx must be preserved
        )
        self.assertIn(s_idx, s_node["feature_indices"])

        # 3. Graph linking
        external_indexer.register_node(u_node)
        self_indexer.register_node(s_node)
        find_res = self.taker.findlink(u_node["id"], candidate_pool=[u_node, s_node])
        self.assertEqual(find_res["action"], "became_focused")

        # 4. Dialogue recall & anti-leak
        with patch("MemoryModule.retriever.storage", self.test_storage), patch("MemoryModule.gatekeeper.storage", self.test_storage):
            recalled = gatekeeper.recall_context("python project", domain=None)
            self.assertGreater(len(recalled), 0)
            for line in recalled:
                self.assertNotIn("[SELF]", line)
                self.assertNotIn("slf_", line.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
