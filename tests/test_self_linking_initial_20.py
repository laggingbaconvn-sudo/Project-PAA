# -*- coding: utf-8 -*-
"""
tests/test_self_linking_initial_20.py — Initial 20 Automated Tests for Self Domain Linking & Isolation Engine

Covers requirements R1 to R6 as detailed in:
- ORIGINAL_REQUEST.md
- PROJECT.md
- spec_miner_survey_3/analysis.md (Section 7.1)

Test Inventory:
 1. test_r1_shared_dictionary_vocab_registration: Verify both external and self concepts register in shared dictionary (R1).
 2. test_r1_5char_self_prefix_validation: Verify exact 5-character 'self.' prefix detection (R1).
 3. test_r1_external_domain_rejects_or_filters_self_features_on_write: Writing external node with self.* features strips them (R1).
 4. test_r1_external_domain_rejects_self_features_on_update: Updating external node with self.* features strips them before persistence (R1).
 5. test_r2_internal_self_affinity_uses_full_features: Two self nodes calculate affinity using all features (self.* + external) (R2).
 6. test_r2_cross_domain_masks_out_self_features_on_overlap: External node evaluating self node excludes self.* from overlap (R2).
 7. test_r2_cross_domain_masks_out_self_features_on_affinity: External node evaluating self node excludes self.* from affinity (R2).
 8. test_r2_pure_self_node_yields_zero_cross_domain_overlap: Self node with 100% self.* features yields 0.0 overlap for external (R2).
 9. test_r3_take_excludes_self_nodes_for_external_domains: LinkTaker.take(domain='user') never selects a self node as Focused (R3).
10. test_r3_findlink_external_cannot_adopt_self_as_focused: External node calling findlink() never attaches to self Focused node (R3).
11. test_r3_findlink_self_node_isolated_to_self_clusters: Self node calling findlink() only attaches to self Focused or self-promotes (R3).
12. test_r3_cross_domain_usurpation_prohibited_for_self: usurp() raises CrossDomainUsurpationError when crossing self boundary (R3).
13. test_r3_one_way_export_tags_is_shared_true: Self node borrowed by external cluster has is_shared = True (R3).
14. test_r3_one_way_export_preserves_internal_self_links: External linking does not overwrite or sever self's internal cluster_links (R3).
15. test_r4_retrieve_and_stage_excludes_self_nodes: retrieve_and_stage() returns zero self nodes during normal conversation (R4).
16. test_r4_active_context_buffer_has_no_self_nodes: active_context.json contains zero self nodes after recall (R4).
17. test_r4_recall_context_prompt_block_has_no_self_lines: gatekeeper.recall_context() returns zero [SELF] lines in prompt output (R4).
18. test_r4_keyword_fallback_search_bypasses_self_nodes: Fallback text search ignores slf_*.json nodes (R4).
19. test_r5_code_placement_domain_directories_remain_clean: Filesystem audit confirms 0 .py files in Memory domain directories (R5).
20. test_r6_existing_suite_regression_guard: Core LinkTaker regression invariants pass without regression (R6).
"""

import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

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
from LinkingEngine.link_taker import LinkTaker, MAX_LINKS_PER_NODE, MIN_OVERLAP_RATIO
from LinkingEngine.exceptions import (
    LinkingError,
    CrossDomainUsurpationError,
    RequiredFocusedNodeError,
)
from MemoryModule.retriever import retriever, MemoryRetriever
from MemoryModule.gatekeeper import gatekeeper, Gatekeeper


class TestSelfLinkingInitial20(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Sao lưu cấu hình indexer và retriever live để bảo toàn tuyệt đối dữ liệu người dùng."""
        cls.test_dir = tempfile.mkdtemp()

        # Backup indexer paths and in-memory caches
        cls.orig_vocab = list(external_indexer._direct_vocab)
        cls.orig_c2i = dict(external_indexer._direct_concept_to_idx)
        cls.orig_aliases = dict(external_indexer._direct_aliases)
        cls.orig_inv = {k: list(v) for k, v in external_indexer._direct_inverted_index.items()}
        cls.orig_fpath = external_indexer.features_path
        cls.orig_ipath = external_indexer.index_path
        cls.orig_apath = external_indexer.aliases_path
        cls.orig_active_context_path = retriever.active_context_path

        # Configure indexer sandbox in temp_dir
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
        """Khôi phục lại đường dẫn và trạng thái ban đầu của indexer và retriever."""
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
        """Khởi tạo môi trường sandbox sạch sẽ cho từng test case."""
        self.method_dir = os.path.join(self.test_dir, self._testMethodName)
        os.makedirs(self.method_dir, exist_ok=True)

        # Isolated storage engine for this test
        self.test_storage = FlatStorageEngine(
            memory_dir=os.path.join(self.method_dir, "mem"),
            backup_dir=os.path.join(self.method_dir, "bak"),
        )

        # Isolated LinkTaker with isolated history
        self.history_file = os.path.join(self.method_dir, "recent_focused.json")
        self.taker = LinkTaker(history_file=self.history_file, max_history=20)

        # Clear staging buffer
        retriever.clear_staging()

    # =========================================================================
    # R1: SHARED FEATURE DICTIONARY WITH 'self.' PREFIX PRIVILEGE
    # =========================================================================

    def test_r1_shared_dictionary_vocab_registration(self):
        """Test 1: Verify both external and self concepts register in shared dictionary (R1)."""
        self_indices = self_indexer.get_or_create_indices(
            ["self.personality.introvert", "shared.topic.science"],
            domain="self",
        )
        ext_indices = external_indexer.get_or_create_indices(
            ["user.preference.tea", "knowledge.math.calculus"],
            domain="user",
        )

        # 1. Both must exist in the shared master vocabulary
        shared_vocab = external_indexer.vocab
        self.assertIn("self.personality.introvert", shared_vocab)
        self.assertIn("shared.topic.science", shared_vocab)
        self.assertIn("user.preference.tea", shared_vocab)
        self.assertIn("knowledge.math.calculus", shared_vocab)

        # 2. Both indexers observe the same unified coordinate space
        self.assertEqual(len(external_indexer.vocab), len(self_indexer.vocab))

        # 3. Indices are distinct positive integers
        all_indices = self_indices + ext_indices
        self.assertEqual(len(all_indices), len(set(all_indices)))

        # 4. Prefix classification is consistent across the dictionary
        self.assertTrue(is_self_concept("self.personality.introvert"))
        self.assertFalse(is_self_concept("shared.topic.science"))
        self.assertFalse(is_self_concept("user.preference.tea"))

    def test_r1_5char_self_prefix_validation(self):
        """Test 2: Verify exact 5-character 'self.' prefix detection (R1)."""
        # Positive cases: must start with exact 'self.'
        positive_cases = [
            "self.mood",
            "self.personality.core",
            "self.reflection.journal",
            "SELF.UPPERCASE_TEST",
            "  self.whitespace_padded  ",
            "self.identity.v1.sub",
        ]
        for c in positive_cases:
            self.assertTrue(
                is_self_concept(c),
                f"Expected '{c}' to be recognized as a privileged self concept",
            )

        # Negative cases: 4-char 'self', underscore, hyphen, or non-prefix
        negative_cases = [
            "self",
            "self_defense",
            "self_reflection",
            "self-confidence",
            "myself.thought",
            "inner_self.voice",
            "user.self.attribute",
            "self:mood",
            "self/journal",
            "",
            "   ",
        ]
        for c in negative_cases:
            self.assertFalse(
                is_self_concept(c),
                f"Expected '{c}' to NOT be recognized as a privileged self concept",
            )

        # Registered feature index check
        s_idx = self_indexer.get_or_create_indices(["self.prefix_check_true"], domain="self")[0]
        u_idx = external_indexer.get_or_create_indices(["user.prefix_check_false"], domain="user")[0]
        self.assertTrue(is_self_feature(s_idx))
        self.assertFalse(is_self_feature(u_idx))

    def test_r1_external_domain_rejects_or_filters_self_features_on_write(self):
        """Test 3: Writing external node with self.* features strips them (R1)."""
        s_idx = self_indexer.get_or_create_indices(["self.intruder_on_write"], domain="self")[0]
        u_idx = external_indexer.get_or_create_indices(["user.valid_interest"], domain="user")[0]

        # External node attempting to ingest self.* feature
        written = self.test_storage.write_node(
            domain="user",
            content="User profile node",
            feature_indices=[s_idx, u_idx],
            feature_vector={
                "indices": [s_idx, u_idx],
                "concepts": ["self.intruder_on_write", "user.valid_interest"],
                "weights": [1.0, 1.0],
            },
        )

        # 1. Self feature stripped from concepts and indices
        concepts = written["feature_vector"]["concepts"]
        indices = written["feature_indices"]
        self.assertNotIn("self.intruder_on_write", concepts)
        self.assertIn("user.valid_interest", concepts)
        self.assertNotIn(s_idx, indices)
        self.assertIn(u_idx, indices)

        # 2. Indexer rejection on external domain get_or_create_indices
        req_indices = external_indexer.get_or_create_indices(
            ["self.unauthorized_registration", "user.legitimate_topic"],
            domain="user",
        )
        concept_names = [external_indexer.get_concept_name(i) for i in req_indices]
        self.assertNotIn("self.unauthorized_registration", concept_names)
        self.assertIn("user.legitimate_topic", concept_names)

    def test_r1_external_domain_rejects_self_features_on_update(self):
        """Test 4: Updating external node with self.* features strips them before persistence (R1)."""
        u_idx = external_indexer.get_or_create_indices(["user.original_hobby"], domain="user")[0]
        s_idx = self_indexer.get_or_create_indices(["self.injected_afterwards"], domain="self")[0]

        # 1. Create clean user node
        node = self.test_storage.write_node(
            domain="user",
            content="User loves photography",
            feature_indices=[u_idx],
            feature_vector={
                "indices": [u_idx],
                "concepts": ["user.original_hobby"],
                "weights": [1.0],
            },
        )
        node_id = node["id"]

        # 2. Mutate node attempting to inject self.* concepts & indices
        node["feature_vector"] = {
            "indices": [s_idx, u_idx],
            "concepts": ["self.injected_afterwards", "user.original_hobby"],
            "weights": [1.0, 1.0],
        }
        node["feature_indices"] = [s_idx, u_idx]
        node["features"] = ["self.injected_afterwards", "user.original_hobby"]

        # 3. Update storage
        updated = self.test_storage.update_node(node)
        self.assertTrue(updated)

        # 4. Reload from disk and assert self features purged
        reloaded = self.test_storage.read_node(node_id)
        self.assertIsNotNone(reloaded)
        self.assertNotIn("self.injected_afterwards", reloaded["feature_vector"]["concepts"])
        self.assertNotIn(s_idx, reloaded["feature_indices"])
        self.assertNotIn("self.injected_afterwards", reloaded.get("features", []))
        self.assertIn("user.original_hobby", reloaded["feature_vector"]["concepts"])

    # =========================================================================
    # R2: DUAL-SPACE AFFINITY & OVERLAP CALCULATION
    # =========================================================================

    def test_r2_internal_self_affinity_uses_full_features(self):
        """Test 5: Two self nodes calculate affinity using all features (self.* + external) (R2)."""
        s_idx1 = self_indexer.get_or_create_indices(["self.persona.trait_a"], domain="self")[0]
        s_idx2 = self_indexer.get_or_create_indices(["self.mood.calm_state"], domain="self")[0]
        sh_idx = self_indexer.get_or_create_indices(["knowledge.tech.python"], domain="self")[0]

        node_slf1 = {
            "id": "slf_00001",
            "domain": "self",
            "feature_indices": [s_idx1, s_idx2, sh_idx],
            "feature_vector": {
                "indices": [s_idx1, s_idx2, sh_idx],
                "concepts": ["self.persona.trait_a", "self.mood.calm_state", "knowledge.tech.python"],
            },
        }
        node_slf2 = {
            "id": "slf_00002",
            "domain": "self",
            "feature_indices": [s_idx1, s_idx2, sh_idx],
            "feature_vector": {
                "indices": [s_idx1, s_idx2, sh_idx],
                "concepts": ["self.persona.trait_a", "self.mood.calm_state", "knowledge.tech.python"],
            },
        }

        # Full match across 3 features (including 2 self.* features)
        overlap = self.taker._compute_overlap_ratio(node_slf1, node_slf2)
        aff = self.taker._compute_affinity(node_slf1, node_slf2)
        self.assertAlmostEqual(overlap, 1.0)
        self.assertAlmostEqual(aff, 1.0)

        # Partial match test: candidate has 2 self.* features, focused has 3
        node_slf3 = {
            "id": "slf_00003",
            "domain": "self",
            "feature_indices": [s_idx1, s_idx2],
            "feature_vector": {
                "indices": [s_idx1, s_idx2],
                "concepts": ["self.persona.trait_a", "self.mood.calm_state"],
            },
        }
        # Candidate 3 is 100% contained in Focused 1 (both self.* features count)
        overlap_3_to_1 = self.taker._compute_overlap_ratio(node_slf3, node_slf1)
        self.assertAlmostEqual(overlap_3_to_1, 1.0)

        # Reverse: Focused 3 contains 2 of 3 features of Candidate 1 -> 2/3
        overlap_1_to_3 = self.taker._compute_overlap_ratio(node_slf1, node_slf3)
        self.assertAlmostEqual(overlap_1_to_3, 2.0 / 3.0)

    def test_r2_cross_domain_masks_out_self_features_on_overlap(self):
        """Test 6: External node evaluating self node excludes self.* from overlap calculation (R2)."""
        s_idx1 = self_indexer.get_or_create_indices(["self.persona.secret"], domain="self")[0]
        s_idx2 = self_indexer.get_or_create_indices(["self.mood.hidden"], domain="self")[0]
        sh_idx = self_indexer.get_or_create_indices(["shared.tech.database"], domain="self")[0]

        node_slf = {
            "id": "slf_00010",
            "domain": "self",
            "feature_indices": [s_idx1, s_idx2, sh_idx],
            "feature_vector": {
                "indices": [s_idx1, s_idx2, sh_idx],
                "concepts": ["self.persona.secret", "self.mood.hidden", "shared.tech.database"],
            },
        }
        node_usr = {
            "id": "usr_00010",
            "domain": "user",
            "feature_indices": [sh_idx],
            "feature_vector": {
                "indices": [sh_idx],
                "concepts": ["shared.tech.database"],
            },
        }

        # Case 1: Candidate is Self, Focused is User
        # Masking removes self.* features from candidate -> effective features: {sh_idx}
        # Overlap = |{sh_idx} ∩ {sh_idx}| / |{sh_idx}| = 1 / 1 = 1.0
        overlap_cand_self = self.taker._compute_overlap_ratio(node_slf, node_usr)
        self.assertAlmostEqual(overlap_cand_self, 1.0)

        # Case 2: Candidate is User, Focused is Self
        # Masking removes self.* features from focused -> effective features: {sh_idx}
        # Overlap = |{sh_idx} ∩ {sh_idx}| / |{sh_idx}| = 1 / 1 = 1.0
        overlap_cand_usr = self.taker._compute_overlap_ratio(node_usr, node_slf)
        self.assertAlmostEqual(overlap_cand_usr, 1.0)

    def test_r2_cross_domain_masks_out_self_features_on_affinity(self):
        """Test 7: External node evaluating self node excludes self.* from affinity calculation (R2)."""
        s_idx1 = self_indexer.get_or_create_indices(["self.trait.introspection"], domain="self")[0]
        s_idx2 = self_indexer.get_or_create_indices(["self.feeling.calm"], domain="self")[0]
        sh_idx = self_indexer.get_or_create_indices(["shared.hobby.reading"], domain="self")[0]

        node_slf = {
            "id": "slf_00020",
            "domain": "self",
            "feature_indices": [s_idx1, s_idx2, sh_idx],
            "feature_vector": {
                "indices": [s_idx1, s_idx2, sh_idx],
                "concepts": ["self.trait.introspection", "self.feeling.calm", "shared.hobby.reading"],
            },
        }
        node_usr = {
            "id": "usr_00020",
            "domain": "user",
            "feature_indices": [sh_idx],
            "feature_vector": {
                "indices": [sh_idx],
                "concepts": ["shared.hobby.reading"],
            },
        }

        # Masked self node has {sh_idx}, user has {sh_idx}
        # Overlap = 1.0, Jaccard = 1.0 -> base affinity = 0.6(1.0) + 0.4(1.0) = 1.0
        aff = self.taker._compute_affinity(node_usr, node_slf)
        self.assertAlmostEqual(aff, 1.0)

    def test_r2_pure_self_node_yields_zero_cross_domain_overlap(self):
        """Test 8: Self node with 100% self.* features yields 0.0 overlap for external node (R2)."""
        s_idx1 = self_indexer.get_or_create_indices(["self.pure.mind_state"], domain="self")[0]
        s_idx2 = self_indexer.get_or_create_indices(["self.pure.reflection"], domain="self")[0]
        u_idx = external_indexer.get_or_create_indices(["user.external.topic"], domain="user")[0]

        pure_self = {
            "id": "slf_00099",
            "domain": "self",
            "feature_indices": [s_idx1, s_idx2],
            "feature_vector": {
                "indices": [s_idx1, s_idx2],
                "concepts": ["self.pure.mind_state", "self.pure.reflection"],
            },
        }
        ext_user = {
            "id": "usr_00099",
            "domain": "user",
            "feature_indices": [u_idx],
            "feature_vector": {
                "indices": [u_idx],
                "concepts": ["user.external.topic"],
            },
        }

        # 1. Overlap when candidate is pure self -> 0.0
        self.assertEqual(self.taker._compute_overlap_ratio(pure_self, ext_user), 0.0)

        # 2. Overlap when candidate is user -> 0.0
        self.assertEqual(self.taker._compute_overlap_ratio(ext_user, pure_self), 0.0)

        # 3. Affinity -> 0.0
        self.assertEqual(self.taker._compute_affinity(ext_user, pure_self), 0.0)

    # =========================================================================
    # R3: ISOLATED SELF GRAPH & ONE-WAY SHARED NODE EXPORT
    # =========================================================================

    def test_r3_take_excludes_self_nodes_for_external_domains(self):
        """Test 9: LinkTaker.take(domain='user') never selects a self node as Focused (R3)."""
        cand_usr = {"id": "usr_00001", "domain": "user"}
        cand_slf = {"id": "slf_00001", "domain": "self"}

        # Mixed candidate pool for external domain: must choose user node
        chosen = self.taker.take(domain="user", candidates=[cand_usr, cand_slf])
        self.assertEqual(chosen, "usr_00001")

        # Pool containing only self nodes for external domain: must return None
        self.assertIsNone(self.taker.take(domain="user", candidates=[cand_slf]))
        self.assertIsNone(self.taker.take(domain="knowledge", candidates=[cand_slf]))
        self.assertIsNone(self.taker.take(domain="environment", candidates=[cand_slf]))

    def test_r3_findlink_external_cannot_adopt_self_as_focused(self):
        """Test 10: External node calling findlink() never attaches to self Focused node (R3)."""
        sh_idx = self_indexer.get_or_create_indices(["shared.tech.ai"], domain="self")[0]
        slf_foc = {
            "id": "slf_00001",
            "domain": "self",
            "role": "focused",
            "cluster_id": "slf_00001",
            "feature_indices": [sh_idx],
        }
        usr_new = {
            "id": "usr_00001",
            "domain": "user",
            "role": "branch",
            "feature_indices": [sh_idx],
        }

        # External node must NOT link into slf_00001 cluster
        res = self.taker.findlink("usr_00001", candidate_pool=[slf_foc, usr_new])
        self.assertEqual(res["action"], "became_focused")
        self.assertEqual(usr_new.get("cluster_id"), "usr_00001")
        self.assertNotEqual(usr_new.get("cluster_id"), "slf_00001")

    def test_r3_findlink_self_node_isolated_to_self_clusters(self):
        """Test 11: Self node calling findlink() only attaches to self Focused node or self-promotes (R3)."""
        sh_idx = self_indexer.get_or_create_indices(["shared.interest.gaming"], domain="self")[0]
        s_idx = self_indexer.get_or_create_indices(["self.mood.playful"], domain="self")[0]

        # Scenario A: Only user Focused exists -> Self node self-promotes to Focused
        usr_foc = {
            "id": "usr_00001",
            "domain": "user",
            "role": "focused",
            "cluster_id": "usr_00001",
            "feature_indices": [sh_idx],
        }
        slf_new1 = {
            "id": "slf_00001",
            "domain": "self",
            "feature_indices": [sh_idx],
        }
        res1 = self.taker.findlink("slf_00001", candidate_pool=[usr_foc, slf_new1])
        self.assertEqual(res1["action"], "became_focused")
        self.assertEqual(slf_new1.get("cluster_id"), "slf_00001")

        # Scenario B: Self Focused exists -> Self node links into Self cluster
        slf_foc = {
            "id": "slf_00001",
            "domain": "self",
            "role": "focused",
            "cluster_id": "slf_00001",
            "feature_indices": [s_idx, sh_idx],
        }
        slf_new2 = {
            "id": "slf_00002",
            "domain": "self",
            "feature_indices": [s_idx, sh_idx],
        }
        res2 = self.taker.findlink("slf_00002", candidate_pool=[slf_foc, usr_foc, slf_new2])
        self.assertEqual(res2["action"], "linked_to_focused")
        self.assertEqual(res2["focused_id"], "slf_00001")

    def test_r3_cross_domain_usurpation_prohibited_for_self(self):
        """Test 12: usurp() raises CrossDomainUsurpationError when crossing self boundary (R3)."""
        foc_slf = {"id": "slf_00001", "domain": "self", "role": "focused", "cluster_id": "slf_00001"}
        br_usr = {"id": "usr_00002", "domain": "user", "role": "branch", "cluster_id": "slf_00001"}

        # 1. External branch attempting to usurp Self focused node
        with self.assertRaises(CrossDomainUsurpationError):
            self.taker.usurp("slf_00001", "usr_00002", candidate_pool=[foc_slf, br_usr])

        # 2. Self branch attempting to usurp External focused node
        foc_usr = {"id": "usr_00001", "domain": "user", "role": "focused", "cluster_id": "usr_00001"}
        br_slf = {"id": "slf_00002", "domain": "self", "role": "branch", "cluster_id": "usr_00001"}
        with self.assertRaises(CrossDomainUsurpationError):
            self.taker.usurp("usr_00001", "slf_00002", candidate_pool=[foc_usr, br_slf])

    def test_r3_one_way_export_tags_is_shared_true(self):
        """Test 13: Self node borrowed by external cluster has is_shared = True (R3)."""
        sh_idx = self_indexer.get_or_create_indices(["shared.knowledge.robotics"], domain="self")[0]
        s_idx = self_indexer.get_or_create_indices(["self.robotics.reflection"], domain="self")[0]

        usr_foc = {
            "id": "usr_00001",
            "domain": "user",
            "role": "focused",
            "cluster_id": "usr_00001",
            "feature_indices": [sh_idx],
        }
        slf_cand = {
            "id": "slf_00001",
            "domain": "self",
            "role": "branch",
            "cluster_id": "slf_foc_original",
            "shared_clusters": ["slf_foc_original"],
            "feature_indices": [s_idx, sh_idx],
        }

        # User cluster links candidate pool
        linked = self.taker.link("usr_00001", candidate_pool=[usr_foc, slf_cand])
        self.assertIn("slf_00001", linked)
        self.assertTrue(slf_cand.get("is_shared"))
        self.assertIn("usr_00001", slf_cand.get("shared_clusters", []))

    def test_r3_one_way_export_preserves_internal_self_links(self):
        """Test 14: External linking does not overwrite or sever self's internal cluster_links (R3)."""
        sh_idx = self_indexer.get_or_create_indices(["shared.art.music"], domain="self")[0]
        s_idx = self_indexer.get_or_create_indices(["self.art.inspiration"], domain="self")[0]

        internal_links = [
            {"target_id": "slf_foc_alpha", "weight": 0.95, "rel": "focused", "direction": "inward_to_focus"}
        ]
        slf_node = {
            "id": "slf_00001",
            "domain": "self",
            "cluster_id": "slf_foc_alpha",
            "shared_clusters": ["slf_foc_alpha"],
            "cluster_links": {"slf_foc_alpha": list(internal_links)},
            "feature_indices": [s_idx, sh_idx],
        }
        usr_foc = {
            "id": "usr_00001",
            "domain": "user",
            "role": "focused",
            "cluster_id": "usr_00001",
            "feature_indices": [sh_idx],
        }

        # User cluster links self node as satellite
        self.taker.link("usr_00001", candidate_pool=[usr_foc, slf_node])

        # 1. Primary cluster_id preserved
        self.assertEqual(slf_node.get("cluster_id"), "slf_foc_alpha")

        # 2. Internal cluster_links[slf_foc_alpha] intact
        self.assertIn("slf_foc_alpha", slf_node.get("cluster_links", {}))
        self.assertEqual(slf_node["cluster_links"]["slf_foc_alpha"], internal_links)

        # 3. External cluster_links appended
        self.assertIn("usr_00001", slf_node["cluster_links"])

    # =========================================================================
    # R4: ANTI-LEAK PERIMETER
    # =========================================================================

    def test_r4_retrieve_and_stage_excludes_self_nodes(self):
        """Test 15: retrieve_and_stage() returns zero self nodes during normal conversation (R4)."""
        c_idx = self_indexer.get_or_create_indices(["preference.tea"], domain="self")[0]
        node_usr = self.test_storage.write_node(
            domain="user",
            content="User enjoys Earl Grey tea",
            feature_indices=[c_idx],
        )
        node_slf = self.test_storage.write_node(
            domain="self",
            content="Self meditation on tea leaves",
            feature_indices=[c_idx],
        )
        external_indexer.register_node(node_usr)
        self_indexer.register_node(node_slf)

        with patch("MemoryModule.retriever.storage", self.test_storage):
            staged = retriever.retrieve_and_stage("tea", extracted_concepts=["preference.tea"], include_self=False)
            self.assertTrue(any(n.get("id") == node_usr["id"] for n in staged))
            self.assertFalse(any(n.get("domain") == "self" or str(n.get("id", "")).startswith("slf_") for n in staged))

    def test_r4_active_context_buffer_has_no_self_nodes(self):
        """Test 16: active_context.json contains zero self nodes after recall (R4)."""
        c_idx = self_indexer.get_or_create_indices(["preference.tea"], domain="self")[0]
        node_usr = self.test_storage.write_node(domain="user", content="User drinks tea", feature_indices=[c_idx])
        node_slf = self.test_storage.write_node(domain="self", content="Self internal tea diary", feature_indices=[c_idx])
        external_indexer.register_node(node_usr)
        self_indexer.register_node(node_slf)

        with patch("MemoryModule.retriever.storage", self.test_storage):
            retriever.retrieve_and_stage("tea", extracted_concepts=["preference.tea"], include_self=False)
            staged_nodes = retriever.read_staged_nodes()
            self.assertGreater(len(staged_nodes), 0)
            for n in staged_nodes:
                self.assertNotEqual(n.get("domain"), "self")
                self.assertFalse(str(n.get("id", "")).startswith("slf_"))

    def test_r4_recall_context_prompt_block_has_no_self_lines(self):
        """Test 17: gatekeeper.recall_context() returns zero [SELF] lines in prompt output (R4)."""
        c_idx = self_indexer.get_or_create_indices(["preference.tea"], domain="self")[0]
        node_usr = self.test_storage.write_node(domain="user", content="User loves iced matcha green tea", feature_indices=[c_idx])
        node_slf = self.test_storage.write_node(domain="self", content="Self internal journal reflection on tea", feature_indices=[c_idx])
        external_indexer.register_node(node_usr)
        self_indexer.register_node(node_slf)

        with patch("MemoryModule.retriever.storage", self.test_storage), patch("MemoryModule.gatekeeper.storage", self.test_storage):
            lines = gatekeeper.recall_context("trà xanh", domain=None)
            self.assertGreater(len(lines), 0)
            for line in lines:
                self.assertNotIn("[SELF]", line.upper())
                self.assertNotIn("SLF_", line.upper())
                self.assertNotIn("SELF INTERNAL JOURNAL", line.upper())

    def test_r4_keyword_fallback_search_bypasses_self_nodes(self):
        """Test 18: Fallback text search ignores slf_*.json nodes (R4)."""
        unique_kw = "quantum_self_isolated_introspection_token_999"
        node_slf = self.test_storage.write_node(
            domain="self",
            content=f"Secret inner reflection {unique_kw}",
            feature_indices=[],
        )

        with patch("MemoryModule.retriever.storage", self.test_storage):
            # Normal conversation recall (include_self=False)
            staged_normal = retriever.retrieve_and_stage(unique_kw, include_self=False)
            self.assertEqual(len(staged_normal), 0)

            # Explicit internal self recall (include_self=True)
            staged_internal = retriever.retrieve_and_stage(unique_kw, include_self=True)
            self.assertGreater(len(staged_internal), 0)
            self.assertEqual(staged_internal[0]["id"], node_slf["id"])

    # =========================================================================
    # R5: CODE PLACEMENT & SANCTITY OF DOMAIN STORAGE DIRECTORIES
    # =========================================================================

    def test_r5_code_placement_domain_directories_remain_clean(self):
        """Test 19: Filesystem audit confirms 0 .py files in Memory domain directories (R5)."""
        target_dirs = [
            os.path.join(ROOT_DIR, "Memory", d) for d in ("user", "knowledge", "environment", "self")
        ] + [os.path.join(ROOT_DIR, "data")]

        forbidden_extensions = {".py", ".pyc", ".pyd", ".bat", ".cmd", ".sh", ".ps1", ".exe"}
        violations = []

        for d in target_dirs:
            if not os.path.exists(d):
                continue
            for root, _, files in os.walk(d):
                for f in files:
                    ext = os.path.splitext(f)[1].lower()
                    if ext in forbidden_extensions:
                        violations.append(os.path.join(root, f))

        self.assertEqual(
            violations,
            [],
            f"Code or executable files found in data/domain directories: {violations}",
        )

    # =========================================================================
    # R6: REGRESSION GUARD
    # =========================================================================

    def test_r6_existing_suite_regression_guard(self):
        """Test 20: Core LinkTaker regression invariants pass without regression (R6)."""
        # 1. take() picks a candidate and adds it to history
        candidates = [f"cand_{i:02d}" for i in range(30)]
        chosen = self.taker.take(candidates=candidates[:10])
        self.assertIn(chosen, candidates[:10])
        self.assertIn(chosen, self.taker.get_history())

        # 2. take() avoids the last 20 focused nodes when more candidates are available
        self.taker.reset_history()
        first_20_chosen = []
        for _ in range(20):
            node = self.taker.take(candidates=candidates)
            self.assertIsNotNone(node)
            self.assertNotIn(node, first_20_chosen)
            first_20_chosen.append(node)

        self.assertEqual(len(self.taker.get_history()), 20)
        self.assertEqual(set(self.taker.get_history()), set(first_20_chosen))

        # Node 21 must be chosen from the remaining 10 candidates (avoiding the recent 20)
        node_21 = self.taker.take(candidates=candidates)
        self.assertNotIn(node_21, first_20_chosen)
        self.assertIn(node_21, candidates)

        # 3. autolink() raises RequiredFocusedNodeError when node is not focused
        branch_node = {"id": "br_regress", "role": "branch"}
        with self.assertRaises(RequiredFocusedNodeError):
            self.taker.autolink("br_regress", candidate_pool=[branch_node])

        # 4. link() slot limit marks is_block = True when full (MAX_LINKS_PER_NODE)
        sh_idx = self_indexer.get_or_create_indices(["regress.shared.topic"], domain="self")[0]
        foc_node = {
            "id": "usr_foc_regress",
            "domain": "user",
            "role": "focused",
            "cluster_id": "usr_foc_regress",
            "feature_indices": [sh_idx],
        }
        branches = [
            {
                "id": f"usr_br_{i:02d}",
                "domain": "user",
                "role": "branch",
                "feature_indices": [sh_idx],
            }
            for i in range(MAX_LINKS_PER_NODE)
        ]
        pool = [foc_node] + branches
        self.taker.link("usr_foc_regress", candidate_pool=pool)
        self.assertTrue(foc_node.get("is_block"))


if __name__ == "__main__":
    unittest.main()
