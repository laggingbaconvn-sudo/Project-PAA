# -*- coding: utf-8 -*-
"""
test_link_taker.py — Comprehensive Unit Tests for LinkTaker Framework
Bao gồm:
1. linktaker.take(): Chọn Focused ngẫu nhiên, né 20 Focused gần nhất.
2. linktaker.link(): Tự động tìm cấp dưới thích hợp, chôm chỉa, shared link, tie-break độ dài, block.
3. linktaker.autolink(): Quét lan truyền theo tầng đồng tâm cho toàn bộ mạng lưới Focused.
"""

import os
import shutil
import sys
import tempfile
import threading
import unittest

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from LinkingEngine import LinkTaker, linktaker


class TestLinkTaker(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.history_file = os.path.join(self.test_dir, "test_recent_focused.json")
        self.taker = LinkTaker(history_file=self.history_file, max_history=20)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    # =========================================================================
    # TEST LINKTAKER.TAKE()
    # =========================================================================
    def test_basic_take_random_selection(self):
        """Test take chọn 1 node ngẫu nhiên từ danh sách ứng viên."""
        candidates = [f"node_{i:02d}" for i in range(10)]
        chosen = self.taker.take(candidates=candidates)
        self.assertIn(chosen, candidates)
        self.assertIn(chosen, self.taker.get_history())
        self.assertEqual(len(self.taker.get_history()), 1)

    def test_avoid_recent_20_focused(self):
        """Test cơ chế né tối đa 20 node đã từng làm Focused gần nhất."""
        all_candidates = [f"usr_{i:03d}" for i in range(50)]
        first_20_chosen = []
        for _ in range(20):
            node = self.taker.take(candidates=all_candidates)
            self.assertIsNotNone(node)
            self.assertNotIn(node, first_20_chosen)
            first_20_chosen.append(node)

        history = self.taker.get_history()
        self.assertEqual(len(history), 20)
        self.assertEqual(set(history), set(first_20_chosen))

        node_21 = self.taker.take(candidates=all_candidates)
        self.assertNotIn(node_21, first_20_chosen)
        self.assertIn(node_21, all_candidates)

        new_history = self.taker.get_history()
        self.assertEqual(len(new_history), 20)
        self.assertEqual(new_history[-1], node_21)
        self.assertNotIn(first_20_chosen[0], new_history)

    def test_fallback_when_all_candidates_in_recent_history(self):
        """Test fallback khi số lượng node ít hơn 20 (ví dụ 5 node) và tất cả đều đã làm focused."""
        small_pool = ["n1", "n2", "n3", "n4", "n5"]
        for _ in range(5):
            self.taker.take(candidates=small_pool)

        history_5 = self.taker.get_history()
        self.assertEqual(len(history_5), 5)
        oldest_node = history_5[0]

        chosen_6 = self.taker.take(candidates=small_pool)
        self.assertEqual(chosen_6, oldest_node)

        history_after = self.taker.get_history()
        self.assertEqual(history_after[-1], oldest_node)
        self.assertEqual(len(history_after), 5)

    def test_exclude_ids(self):
        """Test tham số exclude_ids loại trừ thêm các node tùy ý."""
        candidates = ["a", "b", "c"]
        chosen = self.taker.take(candidates=candidates, exclude_ids=["a", "b"])
        self.assertEqual(chosen, "c")

    def test_empty_candidates_returns_none(self):
        """Test khi không có ứng viên nào thì trả về None."""
        self.assertIsNone(self.taker.take(candidates=[]))

    def test_persistence_across_instances(self):
        """Test dữ liệu lịch sử được ghi ra đĩa và nạp lại chính xác ở instance mới."""
        self.taker.take(candidates=["node_x", "node_y"])
        hist1 = self.taker.get_history()

        taker2 = LinkTaker(history_file=self.history_file, max_history=20)
        self.assertEqual(taker2.get_history(), hist1)

    def test_thread_safety(self):
        """Test an toàn luồng khi nhiều thread cùng gọi take()."""
        pool = [f"thread_node_{i}" for i in range(100)]
        results = []
        lock = threading.Lock()

        def worker():
            for _ in range(10):
                n = self.taker.take(candidates=pool)
                with lock:
                    results.append(n)

        threads = [threading.Thread(target=worker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(results), 50)
        self.assertEqual(len(self.taker.get_history()), 20)

    # =========================================================================
    # TEST LINKTAKER.LINK(): TÌM VÀ GHÉP CẤP DƯỚI THÍCH HỢP
    # =========================================================================
    def test_link_subordinates_matching(self):
        """Test tìm cấp dưới có độ tương thích <= cấp trên và >= 25% overlap."""
        pool = [
            {"id": "foc_1", "feature_indices": [1, 2, 3, 4], "content": "Focused center node about Python AI dev."},
            {"id": "sub_high", "feature_indices": [1, 2, 3], "content": "Subordinate node with high match."},
            {"id": "sub_mid", "feature_indices": [1, 2], "content": "Subordinate node with medium match."},
            {"id": "sub_low_pass", "feature_indices": [1], "content": "Subordinate with 1/1 = 100% overlap ratio."},
            {"id": "sub_reject", "feature_indices": [8, 9, 10, 11, 1], "content": "Only 1 out of 5 matches = 20% < 25%."},
        ]

        linked = self.taker.link("foc_1", focused_id="foc_1", candidate_pool=pool)
        self.assertIn("sub_high", linked)
        self.assertIn("sub_mid", linked)
        self.assertIn("sub_low_pass", linked)
        self.assertNotIn("sub_reject", linked, "Node dưới 25% phải bị từ chối!")

        foc_node = [n for n in pool if n["id"] == "foc_1"][0]
        self.assertIn("sub_high", foc_node["links"])
        self.assertIn("sub_mid", foc_node["links"])
        self.assertEqual(len(foc_node["cluster_links"]["foc_1"]), 3)

    def test_link_tie_breaking_shorter_content_wins(self):
        """Test khi hai ứng viên có cùng độ tương thích đặc trưng, node ngắn hơn được ưu tiên trước."""
        pool = [
            {"id": "foc_1", "feature_indices": [1, 2], "content": "Focused root."},
            # sub_long có 14 từ
            {"id": "sub_long", "feature_indices": [1, 2], "content": "This is a very long text explaining the exact same features over and over again."},
            # sub_short có 4 từ
            {"id": "sub_short", "feature_indices": [1, 2], "content": "Short concise memory note."},
        ]

        # Giới hạn chỉ lấy 1 slot
        linked = self.taker.link("foc_1", focused_id="foc_1", candidate_pool=pool, max_links_per_node=1)
        self.assertEqual(len(linked), 1)
        self.assertEqual(linked[0], "sub_short", "Node ngắn hơn phải được ưu tiên ghép trước!")

    def test_link_steal_mechanism(self):
        """Test cơ chế 'chôm chỉa' khi node ở focused khác nhưng bên mình phù hợp hơn hẳn."""
        pool = [
            {"id": "foc_A", "feature_indices": [10, 20], "content": "Cluster A root"},
            {"id": "foc_B", "feature_indices": [1, 2, 3], "content": "Cluster B root"},
            # Node X đang ở Cluster A, nhưng thực tế có đặc trưng [1, 2, 3, 99] khớp B vượt trội
            {
                "id": "node_X",
                "feature_indices": [1, 2, 3, 99],
                "content": "Node X belongs to B much better",
                "cluster_id": "foc_A",
                "shared_clusters": ["foc_A"],
            },
        ]

        # Link từ foc_B
        linked = self.taker.link("foc_B", focused_id="foc_B", candidate_pool=pool, steal_margin=0.15)
        self.assertIn("node_X", linked)

        node_X = [n for n in pool if n["id"] == "node_X"][0]
        self.assertEqual(node_X["cluster_id"], "foc_B", "Node X phải bị foc_B chôm chỉa!")
        self.assertEqual(node_X.get("stolen_from"), "foc_A")
        self.assertFalse(node_X.get("is_shared", False))

    def test_link_shared_linking_mechanism(self):
        """Test cơ chế Shared Link khi độ lệch đặc trưng giữa 2 focused nằm trong ngưỡng."""
        pool = [
            {"id": "foc_A", "feature_indices": [1, 2, 99], "content": "Cluster A root"},
            {"id": "foc_B", "feature_indices": [1, 2, 88], "content": "Cluster B root"},
            # Node S có [1, 2], khớp với cả A và B với độ lệch cực nhỏ <= 0.15
            {
                "id": "node_S",
                "feature_indices": [1, 2],
                "content": "Shared node between A and B",
                "cluster_id": "foc_A",
                "shared_clusters": ["foc_A"],
                "cluster_links": {"foc_A": [{"target_id": "foc_A", "rel": "focused"}]},
            },
        ]

        linked = self.taker.link("foc_B", focused_id="foc_B", candidate_pool=pool, shared_margin=0.15)
        self.assertIn("node_S", linked)

        node_S = [n for n in pool if n["id"] == "node_S"][0]
        self.assertTrue(node_S.get("is_shared"), "Node S phải trở thành Shared Link!")
        self.assertIn("foc_A", node_S.get("shared_clusters", []))
        self.assertIn("foc_B", node_S.get("shared_clusters", []))
        self.assertIn("foc_B", node_S["cluster_links"], "Node S phải được cấp khoang link riêng cho foc_B!")

    def test_link_max_capacity_and_block_flag(self):
        """Test giới hạn 10 link và cờ is_block khi node đã đầy slot."""
        pool = [{"id": "foc_root", "feature_indices": [1, 2], "content": "Root node"}]
        for i in range(12):
            pool.append({"id": f"child_{i:02d}", "feature_indices": [1, 2], "content": f"Child {i}"})

        # Link với max_links_per_node = 10
        linked = self.taker.link("foc_root", focused_id="foc_root", candidate_pool=pool, max_links_per_node=10)
        self.assertEqual(len(linked), 10)

        foc_root = pool[0]
        self.assertEqual(len(foc_root["cluster_links"]["foc_root"]), 10)
        self.assertTrue(foc_root.get("is_block"), "Node đạt 10 link phải được đánh dấu is_block = True!")

        # Gọi link thêm lần nữa khi đã block -> phải trả về []
        linked_again = self.taker.link("foc_root", focused_id="foc_root", candidate_pool=pool, max_links_per_node=10)
        self.assertEqual(linked_again, [])

    # =========================================================================
    # TEST LINKTAKER.AUTOLINK()
    # =========================================================================
    def test_autolink_concentric_expansion(self):
        """Test autolink quét lan truyền theo từng tầng đồng tâm F0 -> F1 -> F2."""
        pool = [
            {"id": "F0", "feature_indices": [1, 2, 3, 4], "content": "Core Focused root"},
            # Tầng 1: khớp trực tiếp với F0
            {"id": "F1_a", "feature_indices": [1, 2, 3], "content": "Layer 1 A"},
            {"id": "F1_b", "feature_indices": [1, 2, 4], "content": "Layer 1 B"},
            # Tầng 2: khớp với F1
            {"id": "F2_a", "feature_indices": [1, 2], "content": "Layer 2 A"},
            {"id": "F2_b", "feature_indices": [1, 3], "content": "Layer 2 B"},
            # Node lạc loài: dưới 25% overlap
            {"id": "alien", "feature_indices": [99, 100, 101, 102], "content": "Completely unrelated node"},
        ]

        result = self.taker.autolink("F0", candidate_pool=pool, max_links_per_node=3)
        self.assertEqual(result["focused_id"], "F0")
        self.assertEqual(result["status"], "completed")

        # F0 phải liên kết với các node hợp lệ
        self.assertGreaterEqual(result["total_nodes_in_cluster"], 4)
        self.assertNotIn("alien", [nid for layer in result["layers"].values() for nid in layer])

        # Kiểm tra cấu trúc phân tầng
        self.assertEqual(result["layers"][0], ["F0"])
        self.assertIn("F1_a", result["layers"][1])
        self.assertIn("F1_b", result["layers"][1])


if __name__ == "__main__":
    unittest.main()
