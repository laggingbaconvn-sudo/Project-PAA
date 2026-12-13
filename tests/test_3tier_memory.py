# -*- coding: utf-8 -*-
"""
test_3tier_memory.py — End-to-End Verification of 3-Tier Decoupled Memory Architecture:
  Tier 1: Physical Flat File Storage (storage.py)
  Tier 2: File Identification & Inverted Index Registry (indexer.py)
  Tier 3: File Retrieval & Staging Buffer (retriever.py)
  Orchestration: Gatekeeper, Decay Engine & Graph Optimizer
"""

import os
import sys
import json
import shutil
import tempfile
import unittest

# Ensure project root is in sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from MemoryModule.storage import storage, DOMAINS
from MemoryModule.indexer import external_indexer, self_indexer, get_indexer, indexer
from MemoryModule.retriever import retriever
from MemoryModule.gatekeeper import gatekeeper
from MemoryModule.decay_engine import decay_engine
from MemoryModule.graph_optimizer import graph_optimizer


class TestThreeTierMemoryArchitecture(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Sao lưu cấu hình indexer thật để không ghi đè dữ liệu người dùng."""
        cls.orig_vocab = list(external_indexer.vocab)
        cls.orig_concept_to_idx = dict(external_indexer.concept_to_idx)
        cls.orig_inverted_index = dict(external_indexer.inverted_index)
        cls.orig_feat_path = external_indexer.features_path
        cls.orig_idx_path = external_indexer.index_path

        # Trỏ sang file test tạm
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls.test_feat_path = os.path.join(cls._tmp_dir.name, "test_features.json")
        cls.test_idx_path = os.path.join(cls._tmp_dir.name, "test_feature_index.json")
        external_indexer.features_path = cls.test_feat_path
        external_indexer.index_path = cls.test_idx_path

        from MemoryModule import vgfp_engine
        cls._orig_vgfp_bank = (vgfp_engine.bank_tensors_path, vgfp_engine.bank_meta_path)
        vgfp_engine.bank_tensors_path = os.path.join(cls._tmp_dir.name, "test_vgfp_bank.safetensors")
        vgfp_engine.bank_meta_path = os.path.join(cls._tmp_dir.name, "test_vgfp_bank_meta.json")
        vgfp_engine.reset_bank(save=False)

    @classmethod
    def tearDownClass(cls):
        """Khôi phục dữ liệu gốc sau khi test hoàn tất."""
        external_indexer.features_path = cls.orig_feat_path
        external_indexer.index_path = cls.orig_idx_path
        external_indexer.vocab = cls.orig_vocab
        external_indexer.concept_to_idx = cls.orig_concept_to_idx
        external_indexer.inverted_index = cls.orig_inverted_index
        external_indexer._save()

        from MemoryModule import vgfp_engine
        vgfp_engine.bank_tensors_path, vgfp_engine.bank_meta_path = cls._orig_vgfp_bank
        vgfp_engine.unload()

        # Dọn dẹp file test
        for p in [cls.test_feat_path, cls.test_idx_path]:
            if os.path.isfile(p):
                try:
                    os.remove(p)
                except Exception:
                    pass
        cls._tmp_dir.cleanup()

    def setUp(self):
        """Dọn dẹp môi trường test sandbox trước mỗi test."""
        external_indexer.vocab = []
        external_indexer.concept_to_idx = {}
        external_indexer.inverted_index = {}
        external_indexer._save()
        retriever.clear_staging()

    def test_tier1_physical_storage(self):
        """Kiểm tra Tầng 1: Physical Flat Storage Engine."""
        print("\n--- [TEST TIER 1] Physical Storage Engine ---")
        # 1. Ghi node phẳng
        node = storage.write_node(
            domain="user",
            content="Bro rất thích uống trà sữa matcha ít đường 30%",
            feature_indices=[0, 1],
            importance=15.0,
            metadata={"source": "test_tier1"}
        )
        self.assertIsNotNone(node)
        self.assertTrue(node["id"].startswith("usr_"))
        node_id = node["id"]

        # 2. Đọc node
        loaded = storage.read_node(node_id)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["content"], "Bro rất thích uống trà sữa matcha ít đường 30%")
        self.assertEqual(loaded["importance"], 15.0)

        # 3. Kiểm tra file vật lý trên đĩa
        fpath = storage.find_file(node_id)
        self.assertIsNotNone(fpath)
        self.assertTrue(os.path.isfile(fpath))

        # Dọn dẹp node test
        storage.delete_node(node_id)
        self.assertIsNone(storage.read_node(node_id))
        print("Tier 1 PASSED!")

    def test_tier2_file_identification_indexer(self):
        """Kiểm tra Tầng 2: File Identification & Canonical Concept Registry."""
        print("\n--- [TEST TIER 2] Concept Registry & Inverted Index ---")
        # 1. Chuyển đổi concept sang chỉ số 1D
        concepts = ["food.drink.matcha", "preference.tea", "personality.habits"]
        indices = external_indexer.get_or_create_indices(concepts)
        self.assertEqual(len(indices), 3)
        self.assertEqual(indices, [0, 1, 2])

        # 2. Đăng ký node vào Inverted Index
        test_node_id = "usr_00999"
        external_indexer.register_node(test_node_id, indices)
        self.assertIn(test_node_id, external_indexer.inverted_index[0])
        self.assertIn(test_node_id, external_indexer.inverted_index[1])

        # 3. Truy vấn ứng viên qua features (O(K))
        candidates = external_indexer.get_candidates_for_features([0, 1])
        self.assertIn(test_node_id, candidates)

        # 4. Check duplicate
        mock_read = lambda nid: {"id": nid, "content": "Thích matcha", "feature_indices": indices}
        dup_id = external_indexer.check_duplicate(indices, "Thích matcha", mock_read)
        self.assertEqual(dup_id, test_node_id)

        # 5. Kiểm tra Vector Đặc Tính (Sparse, Dense, Similarity)
        sparse_vec = external_indexer.to_sparse_vector(indices)
        self.assertEqual(sparse_vec["indices"], indices)
        self.assertEqual(len(sparse_vec["concepts"]), 3)

        dense_vec = external_indexer.to_dense_vector([0, 1])
        self.assertEqual(dense_vec[0], 1.0)
        self.assertEqual(dense_vec[1], 1.0)

        sim = external_indexer.compute_vector_similarity([0, 1], [0, 1, 2])
        self.assertGreater(sim, 0.8)

        # 6. Hủy đăng ký node
        external_indexer.unregister_node(test_node_id, indices)
        self.assertNotIn(test_node_id, external_indexer.inverted_index[0])
        print("Tier 2 PASSED!")

    def test_feature_similarity_scan_before_append(self):
        """Kiểm tra cơ chế quét mảng đặc trưng để tái sử dụng idx nếu tương đồng."""
        print("\n--- [TEST FEATURE SIMILARITY SCAN] ---")
        # 1. Thêm đặc trưng ban đầu
        idx1 = external_indexer.get_or_create_indices(["preference.dislike.scallions"])[0]
        self.assertEqual(idx1, 0)
        self.assertEqual(len(external_indexer.vocab), 1)

        # 2. Thêm biến thể tương đồng "scallions_on"
        idx2 = external_indexer.get_or_create_indices(["preference.dislike.scallions_on"])[0]
        # Phải tái sử dụng idx 0 vì cùng prefix và entity tương đồng!
        self.assertEqual(idx2, 0)
        self.assertEqual(len(external_indexer.vocab), 1)

        # 3. Thêm số nhiều "vegetables" rồi số ít "vegetable"
        idx3 = external_indexer.get_or_create_indices(["preference.dislike.vegetables"])[0]
        self.assertEqual(idx3, 1)
        self.assertEqual(len(external_indexer.vocab), 2)

        idx4 = external_indexer.get_or_create_indices(["preference.dislike.vegetable"])[0]
        # Stem match phải tái sử dụng idx 1
        self.assertEqual(idx4, 1)
        self.assertEqual(len(external_indexer.vocab), 2)
        print("Feature Similarity Scan PASSED!")

    def test_dual_registries_external_vs_self(self):
        """Kiểm tra phân tách 2 Registry: External (user/knw/env) vs Self."""
        print("\n--- [TEST DUAL REGISTRIES] External vs Self ---")
        reg_user = get_indexer("user")
        reg_self = get_indexer("self")

        self.assertIsNot(reg_user, reg_self)
        self.assertEqual(reg_user, external_indexer)
        self.assertEqual(reg_self, self_indexer)
        print("Dual Registries PASSED!")

    def test_tier3_retrieval_and_staging(self):
        """Kiểm tra Tầng 3: Maximum Feature Coverage Retrieval & Staging Buffer."""
        print("\n--- [TEST TIER 3] Retrieval & Staging Buffer ---")
        f_tea = external_indexer.get_or_create_indices(["preference.tea"])[0]
        f_code = external_indexer.get_or_create_indices(["knowledge.tech.python"])[0]

        n1 = storage.write_node("user", "Uống trà xanh mỗi chiều", [f_tea], importance=12.0)
        external_indexer.register_node(n1["id"], [f_tea])

        n2 = storage.write_node("knowledge", "Python 3.12 hỗ trợ fast type parameters", [f_code], importance=20.0)
        external_indexer.register_node(n2["id"], [f_code])

        staged = retriever.retrieve_and_stage("Bro thích uống trà gì?", extracted_concepts=["preference.tea"], limit=2)
        self.assertTrue(len(staged) >= 1)
        staged_ids = [n["id"] for n in staged]
        self.assertIn(n1["id"], staged_ids)

        staged_nodes = retriever.read_staged_nodes()
        self.assertEqual(len(staged_nodes), len(staged))

        prompt_lines = retriever.format_prompt_block(staged)
        self.assertTrue(any("USER" in line and "trà xanh" in line for line in prompt_lines))

        storage.delete_node(n1["id"])
        storage.delete_node(n2["id"])
        external_indexer.unregister_node(n1["id"])
        external_indexer.unregister_node(n2["id"])
        retriever.clear_staging()
        print("Tier 3 PASSED!")

    def test_gatekeeper_and_orchestration(self):
        """Kiểm tra Đầu não Gatekeeper kết nối chặt chẽ 3 tầng & Xử lý tiếng Anh."""
        print("\n--- [TEST ORCHESTRATION] Gatekeeper & Bilingual & Front-Door ---")
        # 1. Test xử lý câu tiếng Anh mà user gặp lỗi: "Not just that, actually I hate vegetable too"
        node = gatekeeper.process_user_turn("Not just that, actually I hate vegetable too")
        self.assertIsNotNone(node)
        self.assertEqual(node["domain"], "user")
        self.assertIn("vegetable", node["content"].lower())
        node_id = node["id"]

        # 2. Test gửi lại câu tương tự -> Không tạo file mới mà hợp nhất (Reinforce & Merge)
        node_dup = gatekeeper.process_user_turn("Actually I hate vegetable")
        self.assertEqual(node_dup["id"], node_id)  # Tuyệt đối không sinh file mới!

        # 3. Test recall với câu có noise
        recalled = gatekeeper.recall_context("So yeah anyway do you remember what vegetable I hate?")
        self.assertTrue(len(recalled) >= 1)
        self.assertTrue(any("vegetable" in r.lower() for r in recalled))
        print("Recalled context:", recalled)

        # Clean up
        storage.delete_node(node["id"])
        external_indexer.unregister_node(node["id"])
        retriever.clear_staging()
        print("Gatekeeper Orchestration PASSED!")

    def test_decay_and_graph_optimizer(self):
        """Kiểm tra Decay Engine và 4-Phase Graph Optimizer."""
        print("\n--- [TEST DECAY & GRAPH OPTIMIZER] ---")
        decay_engine.set_lambda(0.5)
        self.assertEqual(decay_engine.retention_lambda, 0.5)

        opt_report = graph_optimizer.run_all_4_phases()
        self.assertEqual(len(opt_report), 4)
        print("Decay & Graph Optimizer PASSED!")

    def test_bug_fixes_verification(self):
        """Kiểm tra các bản vá lỗi: Auto-unregister khi xóa, lọc stopword, khử trùng lặp."""
        print("\n--- [TEST BUG FIXES VERIFICATION] ---")
        f_idx = external_indexer.get_or_create_indices(["test.bug.fix"])[0]
        node = storage.write_node("user", "Test deletion synchronization", [f_idx])
        external_indexer.register_node(node["id"], [f_idx])
        self.assertIn(node["id"], external_indexer.inverted_index[f_idx])

        storage.delete_node(node["id"])
        self.assertNotIn(node["id"], external_indexer.inverted_index[f_idx])

        greeting_staged = retriever.retrieve_and_stage("Chào buổi sáng, hôm nay thế nào?", limit=3)
        self.assertEqual(len(greeting_staged), 0)

        n_a = storage.write_node("user", "Node A for ID test", [f_idx])
        id_a_num = int(n_a["id"].split("_")[1])
        storage.delete_node(n_a["id"])

        n_b = storage.write_node("user", "Node B for ID test", [f_idx])
        id_b_num = int(n_b["id"].split("_")[1])
        self.assertGreater(id_b_num, id_a_num)
        storage.delete_node(n_b["id"])
        print("Bug Fixes PASSED!")


if __name__ == "__main__":
    unittest.main()
