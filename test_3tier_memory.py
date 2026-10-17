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
import unittest

# Ensure project root is in sys.path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from MemoryModule.storage import storage, DOMAINS
from MemoryModule.indexer import indexer
from MemoryModule.retriever import retriever
from MemoryModule.gatekeeper import gatekeeper
from MemoryModule.decay_engine import decay_engine
from MemoryModule.graph_optimizer import graph_optimizer


class TestThreeTierMemoryArchitecture(unittest.TestCase):

    def setUp(self):
        """Dọn dẹp môi trường trước mỗi test."""
        # Clean indexer in-memory state
        indexer.vocab = []
        indexer.concept_to_idx = {}
        indexer.inverted_index = {}
        indexer._save()

        # Clear staging buffer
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
        print(f"Verified physical file: {fpath}")

        # 4. Kiểm tra Character State cảm xúc 8 trục
        axes = {"V": 20.0, "T": 15.0, "C": 5.0, "D": 0.0, "Ts": 10.0, "P": 5.0, "En": 25.0, "G": 0.0}
        storage.update_character_state(axes)
        state = storage.read_character_state()
        self.assertEqual(state["axes"]["V"], 20.0)
        self.assertEqual(state["axes"]["En"], 25.0)
        print("Verified character state 8-axis emotion read/write.")

        # Dọn dẹp node test
        storage.delete_node(node_id)
        self.assertIsNone(storage.read_node(node_id))
        print("Tier 1 PASSED!")

    def test_tier2_file_identification_indexer(self):
        """Kiểm tra Tầng 2: File Identification & Canonical Concept Registry."""
        print("\n--- [TEST TIER 2] Concept Registry & Inverted Index ---")
        # 1. Chuyển đổi concept sang chỉ số 1D
        concepts = ["food.drink.matcha", "preference.tea", "personality.habits"]
        indices = indexer.get_or_create_indices(concepts)
        self.assertEqual(len(indices), 3)
        self.assertEqual(indices, [0, 1, 2])

        # 2. Đăng ký node vào Inverted Index
        test_node_id = "usr_00999"
        indexer.register_node(test_node_id, indices)
        self.assertIn(test_node_id, indexer.inverted_index[0])
        self.assertIn(test_node_id, indexer.inverted_index[1])

        # 3. Truy vấn ứng viên qua features (O(K))
        candidates = indexer.get_candidates_for_features([0, 1])
        self.assertIn(test_node_id, candidates)

        # 4. Check duplicate
        mock_read = lambda nid: {"id": nid, "content": "Thích matcha", "feature_indices": indices}
        dup_id = indexer.check_duplicate(indices, "Thích matcha", mock_read)
        self.assertEqual(dup_id, test_node_id)

        # 5. Kiểm tra Vector Đặc Tính (Sparse, Dense, Similarity)
        sparse_vec = indexer.to_sparse_vector(indices)
        self.assertEqual(sparse_vec["indices"], indices)
        self.assertEqual(len(sparse_vec["concepts"]), 3)

        dense_vec = indexer.to_dense_vector([0, 1])
        self.assertEqual(dense_vec[0], 1.0)
        self.assertEqual(dense_vec[1], 1.0)

        sim = indexer.compute_vector_similarity([0, 1], [0, 1, 2])
        self.assertGreater(sim, 0.8)
        print(f"Vector Similarity between [0,1] and [0,1,2]: {sim}")

        # 6. Hủy đăng ký node
        indexer.unregister_node(test_node_id, indices)
        self.assertNotIn(test_node_id, indexer.inverted_index[0])
        print("Tier 2 PASSED!")

    def test_tier3_retrieval_and_staging(self):
        """Kiểm tra Tầng 3: Maximum Feature Coverage Retrieval & Staging Buffer."""
        print("\n--- [TEST TIER 3] Retrieval & Staging Buffer ---")
        # Chuẩn bị dữ liệu mẫu qua Tier 1 & Tier 2
        f_tea = indexer.get_or_create_indices(["preference.tea"])[0]
        f_code = indexer.get_or_create_indices(["knowledge.tech.python"])[0]

        n1 = storage.write_node("user", "Uống trà xanh mỗi chiều", [f_tea], importance=12.0)
        indexer.register_node(n1["id"], [f_tea])

        n2 = storage.write_node("knowledge", "Python 3.12 hỗ trợ fast type parameters", [f_code], importance=20.0)
        indexer.register_node(n2["id"], [f_code])

        # Truy xuất qua Maximum Feature Coverage
        staged = retriever.retrieve_and_stage("Bro thích uống trà gì?", extracted_concepts=["preference.tea"], limit=2)
        self.assertTrue(len(staged) >= 1)
        staged_ids = [n["id"] for n in staged]
        self.assertIn(n1["id"], staged_ids)

        # Kiểm tra file phòng chờ active_context.json
        staged_nodes = retriever.read_staged_nodes()
        self.assertEqual(len(staged_nodes), len(staged))
        print(f"Staged {len(staged_nodes)} nodes into active_context.json")

        # Format prompt block
        prompt_lines = retriever.format_prompt_block(staged)
        self.assertTrue(any("USER" in line and "trà xanh" in line for line in prompt_lines))
        print("Prompt lines generated successfully:", prompt_lines)

        # Dọn dẹp
        storage.delete_node(n1["id"])
        storage.delete_node(n2["id"])
        indexer.unregister_node(n1["id"])
        indexer.unregister_node(n2["id"])
        retriever.clear_staging()
        print("Tier 3 PASSED!")

    def test_gatekeeper_and_orchestration(self):
        """Kiểm tra Đầu não Gatekeeper kết nối chặt chẽ 3 tầng."""
        print("\n--- [TEST ORCHESTRATION] Gatekeeper & Chronos & Softmax ---")
        chronos = gatekeeper.get_chronos_context()
        self.assertIn("circadian_state", chronos)
        self.assertIn("time", chronos)

        dist = gatekeeper.compute_behavior_distribution()
        self.assertIn("NOTHING", dist)
        print(f"Softmax (n+1) distribution: {dist}")

        # Test ingestion with fallback heuristic
        node = gatekeeper.evaluate_and_route("Tao ghét ăn hành lá và cà rốt luộc", "Đã nhớ rồi bro")
        self.assertIsNotNone(node)
        self.assertEqual(node["domain"], "user")
        self.assertIn(node["id"], indexer.inverted_index[node["feature_indices"][0]])

        # Test recall
        recalled = gatekeeper.recall_context("cà rốt luộc")
        self.assertTrue(len(recalled) >= 1)
        print("Recalled context:", recalled)

        # Clean up
        storage.delete_node(node["id"])
        indexer.unregister_node(node["id"])
        retriever.clear_staging()
        print("Gatekeeper Orchestration PASSED!")

    def test_decay_and_graph_optimizer(self):
        """Kiểm tra Decay Engine và 4-Phase Graph Optimizer."""
        print("\n--- [TEST DECAY & GRAPH OPTIMIZER] ---")
        decay_engine.set_lambda(0.5)
        self.assertEqual(decay_engine.retention_lambda, 0.5)

        opt_report = graph_optimizer.run_all_4_phases()
        self.assertEqual(len(opt_report), 4)
        for rep in opt_report:
            self.assertIn("domain", rep)
        print("Graph Optimizer 4-Phase Report:", opt_report)
        print("Decay & Graph Optimizer PASSED!")

    def test_bug_fixes_verification(self):
        """Kiểm tra các bản vá lỗi: Auto-unregister khi xóa, lọc stopword, khử trùng lặp."""
        print("\n--- [TEST BUG FIXES VERIFICATION] ---")
        # 1. Test Auto-unregister on delete
        f_idx = indexer.get_or_create_indices(["test.bug.fix"])[0]
        node = storage.write_node("user", "Test deletion synchronization", [f_idx])
        indexer.register_node(node["id"], [f_idx])
        self.assertIn(node["id"], indexer.inverted_index[f_idx])

        # Delete via storage -> on_delete_callback must unregister automatically
        storage.delete_node(node["id"])
        self.assertNotIn(node["id"], indexer.inverted_index[f_idx])
        print("Bug Fix 1 (Auto-unregister on delete): PASSED!")

        # 2. Test Stopword filtering on greeting
        n_misc = storage.write_node("user", "Hôm nay tôi đã đi làm về", [f_idx])
        indexer.register_node(n_misc["id"], [f_idx])

        # Greeting should NOT pull unrelated memories
        greeting_staged = retriever.retrieve_and_stage("Chào buổi sáng, hôm nay thế nào?", limit=3)
        self.assertEqual(len(greeting_staged), 0)
        print("Bug Fix 2 (Stopword filtering): PASSED!")

        # 3. Test Monotonic ID Generation (No dead ID reuse)
        n_a = storage.write_node("user", "Node A for ID test", [f_idx])
        id_a_num = int(n_a["id"].split("_")[1])
        storage.delete_node(n_a["id"])  # Delete node A

        n_b = storage.write_node("user", "Node B for ID test", [f_idx])
        id_b_num = int(n_b["id"].split("_")[1])
        self.assertGreater(id_b_num, id_a_num)  # Must be strictly monotonic!
        print(f"Bug Fix 3 (Monotonic ID Counter {n_a['id']} -> {n_b['id']}): PASSED!")
        storage.delete_node(n_b["id"])

        # 4. Test Concept Plasticity on Reinforcement
        f_tea = indexer.get_or_create_indices(["preference.tea"])[0]
        n_orig = storage.write_node("user", "Thích uống trà xanh", [f_tea], importance=10.0)
        indexer.register_node(n_orig["id"], [f_tea])

        # New mention with additional concept "food.matcha"
        f_matcha = indexer.get_or_create_indices(["food.matcha"])[0]
        dup_match = indexer.check_duplicate([f_tea, f_matcha], "Thích uống trà xanh", storage.read_node)
        self.assertEqual(dup_match, n_orig["id"])

        # Reinforce with merged concepts
        reinf_node = storage.read_node(dup_match)
        merged = sorted(list(set(reinf_node["feature_indices"] + [f_tea, f_matcha])))
        reinf_node["feature_indices"] = merged
        reinf_node["feature_vector"] = indexer.to_sparse_vector(merged)
        indexer.register_node(reinf_node["id"], merged)
        storage.update_node(reinf_node)

        # Check that inverted index now tracks the node under the new concept
        self.assertIn(reinf_node["id"], indexer.inverted_index[f_matcha])
        print("Bug Fix 4 (Dynamic Concept Plasticity): PASSED!")

        # Clean up
        storage.delete_node(n_misc["id"])
        storage.delete_node(n_orig["id"])
        retriever.clear_staging()


if __name__ == "__main__":
    unittest.main()
