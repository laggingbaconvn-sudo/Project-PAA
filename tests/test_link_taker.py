# -*- coding: utf-8 -*-
"""
test_link_taker.py — Comprehensive Unit Tests for LinkTaker Framework
Bao gồm:
1. linktaker.take(): Chọn Focused ngẫu nhiên, né 20 Focused gần nhất.
2. linktaker.link(): Tự động tìm cấp dưới thích hợp, chôm chỉa, shared link, tie-break độ dài, block.
3. linktaker.autolink(): Quét lan truyền theo tầng đồng tâm cho toàn bộ mạng lưới Focused.
   - Bắt buộc là Focused Node (LinkingError: Required Focused Node).
   - Reset toàn bộ link cũ trong cluster trước khi quét lại.
4. linktaker.findlink(): Tự động tìm Focused phù hợp nhất cho node mới; xử lý khi Focused đầy; tự làm Focused.
5. linktaker.delete(): Xóa node, gọt sạch link 2 chiều, kích hoạt autolink lại khi cụm dưới 25 nodes.
"""

import os
import shutil
import sys
import tempfile
import threading
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from LinkingEngine import (
    LinkTaker,
    linktaker,
    LinkingError,
    RequiredFocusedNodeError,
    CrossDomainUsurpationError,
    NodeNotFoundError,
    StorageLinkingError,
    LockedNodeError,
    LockedNodeUsurpationError,
    MITOSIS_THRESHOLD,
)


class TestLinkTaker(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.history_file = os.path.join(self.test_dir, "test_recent_focused.json")
        self.taker = LinkTaker(history_file=self.history_file, max_history=20)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    # =========================================================================
    # 1. TEST LINKTAKER.TAKE()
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
    # 2. TEST LINKTAKER.LINK(): TÌM VÀ GHÉP CẤP DƯỚI THÍCH HỢP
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
            {"id": "sub_long", "feature_indices": [1, 2], "content": "This is a very long text explaining the exact same features over and over again."},
            {"id": "sub_short", "feature_indices": [1, 2], "content": "Short concise memory note."},
        ]

        linked = self.taker.link("foc_1", focused_id="foc_1", candidate_pool=pool, max_links_per_node=1)
        self.assertEqual(len(linked), 1)
        self.assertEqual(linked[0], "sub_short", "Node ngắn hơn phải được ưu tiên ghép trước!")

    def test_link_steal_mechanism(self):
        """Test cơ chế 'chôm chỉa' khi node ở focused khác nhưng bên mình phù hợp hơn hẳn."""
        pool = [
            {"id": "foc_A", "feature_indices": [10, 20], "content": "Cluster A root"},
            {"id": "foc_B", "feature_indices": [1, 2, 3], "content": "Cluster B root"},
            {
                "id": "node_X",
                "feature_indices": [1, 2, 3, 99],
                "content": "Node X belongs to B much better",
                "cluster_id": "foc_A",
                "shared_clusters": ["foc_A"],
            },
        ]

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

        linked = self.taker.link("foc_root", focused_id="foc_root", candidate_pool=pool, max_links_per_node=10)
        self.assertEqual(len(linked), 10)

        foc_root = pool[0]
        self.assertEqual(len(foc_root["cluster_links"]["foc_root"]), 10)
        self.assertTrue(foc_root.get("is_block"), "Node đạt 10 link phải được đánh dấu is_block = True!")

        linked_again = self.taker.link("foc_root", focused_id="foc_root", candidate_pool=pool, max_links_per_node=10)
        self.assertEqual(linked_again, [])

    # =========================================================================
    # 3. TEST LINKTAKER.AUTOLINK()
    # =========================================================================
    def test_autolink_concentric_expansion(self):
        """Test autolink quét lan truyền theo từng tầng đồng tâm F0 -> F1 -> F2."""
        pool = [
            {"id": "F0", "feature_indices": [1, 2, 3, 4], "content": "Core Focused root", "role": "focused"},
            {"id": "F1_a", "feature_indices": [1, 2, 3], "content": "Layer 1 A"},
            {"id": "F1_b", "feature_indices": [1, 2, 4], "content": "Layer 1 B"},
            {"id": "F2_a", "feature_indices": [1, 2], "content": "Layer 2 A"},
            {"id": "F2_b", "feature_indices": [1, 3], "content": "Layer 2 B"},
            {"id": "alien", "feature_indices": [99, 100, 101, 102], "content": "Completely unrelated node"},
        ]

        result = self.taker.autolink("F0", candidate_pool=pool, max_links_per_node=3)
        self.assertEqual(result["focused_id"], "F0")
        self.assertEqual(result["status"], "completed")
        self.assertGreaterEqual(result["total_nodes_in_cluster"], 4)
        self.assertNotIn("alien", [nid for layer in result["layers"].values() for nid in layer])
        self.assertEqual(result["layers"][0], ["F0"])
        self.assertIn("F1_a", result["layers"][1])
        self.assertIn("F1_b", result["layers"][1])

    def test_autolink_requires_focused_node_error(self):
        """Test autolink buộc phải chạy trên một Focused Node, nếu chạy trên branch (auto=False) sẽ ném LinkingError."""
        pool = [
            {"id": "F0", "feature_indices": [1, 2], "content": "Focused node", "role": "focused"},
            {"id": "B1", "feature_indices": [1, 2], "content": "Branch node", "role": "branch", "cluster_id": "F0"},
        ]

        # 1. Chặn đứng hoàn toàn khi auto=False (mặc định) để tránh bug
        with self.assertRaises(LinkingError) as ctx:
            self.taker.autolink("B1", candidate_pool=pool, auto=False)
        self.assertIn("Linking Error: Required Focused Node", str(ctx.exception))

    def test_autolink_auto_promotion_when_auto_true(self):
        """Test autolink(node_id, auto=True) tự động thăng cấp branch thành Focused Node chính thống (Hướng A)."""
        pool = [
            {"id": "F0", "feature_indices": [1, 2], "content": "Old Focused node", "role": "focused", "links": ["B1"]},
            {"id": "B1", "feature_indices": [1, 2, 3], "content": "Branch candidate node", "role": "branch", "cluster_id": "F0"},
            {"id": "C1", "feature_indices": [1, 2, 3], "content": "Potential child node"},
        ]

        # Gọi với auto=True -> Đi thẳng vào Hướng A (Auto-Promotion)
        res = self.taker.autolink("B1", candidate_pool=pool, auto=True)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["focused_id"], "B1")
        self.assertTrue(res["promoted"])

        # Kiểm tra node B1 đã được nâng cấp chính thống làm Focused Node
        b1_node = next(n for n in pool if n["id"] == "B1")
        self.assertEqual(b1_node["role"], "focused")
        self.assertEqual(b1_node["cluster_id"], "B1")
        self.assertIn("B1", self.taker.recent_focused)
        # B1 đã mạnh mẽ tạo Focused Link chứa cả C1 và F0
        self.assertIn("C1", b1_node.get("links", []))
        self.assertIn("F0", b1_node.get("links", []))

        # Kiểm tra F0 đã được thu hút vào cluster mới của B1
        f0_node = next(n for n in pool if n["id"] == "F0")
        self.assertEqual(f0_node.get("cluster_id"), "B1")

    def test_autolink_resets_old_links_cleanly(self):
        """Test khi autolink chạy trên Focused đã có link, nó xóa sạch link cũ và reset về branch."""
        pool = [
            {
                "id": "F0",
                "feature_indices": [1, 2],
                "content": "Focused root",
                "role": "focused",
                "cluster_links": {"F0": [{"target_id": "OLD_CHILD", "rel": "branch"}]},
                "links": ["OLD_CHILD"],
            },
            {
                "id": "OLD_CHILD",
                "feature_indices": [1, 2],
                "content": "Old child node",
                "role": "branch",
                "cluster_id": "F0",
                "cluster_links": {"F0": [{"target_id": "F0", "rel": "focused"}]},
                "links": ["F0"],
            },
            {
                "id": "NEW_CHILD",
                "feature_indices": [1, 2],
                "content": "New child node",
            },
        ]

        # Chạy autolink -> F0 phải reset link cũ với OLD_CHILD và dệt lại toàn bộ
        report = self.taker.autolink("F0", candidate_pool=pool)
        self.assertEqual(report["focused_id"], "F0")

        f0 = [n for n in pool if n["id"] == "F0"][0]
        # Sau khi autolink lại, F0 phải link với cả OLD_CHILD và NEW_CHILD
        self.assertIn("OLD_CHILD", f0["links"])
        self.assertIn("NEW_CHILD", f0["links"])

    # =========================================================================
    # 4. TEST LINKTAKER.FINDLINK(): TÌM FOCUSED CHO NODE MỚI
    # =========================================================================
    def test_findlink_became_focused_when_no_focused_or_low_overlap(self):
        """Test khi chưa có Focused nào hoặc không có Focused nào đạt >= 25% overlap -> Tự làm Focused."""
        # Trường hợp 1: Chưa có Focused nào trong hệ thống
        pool1 = [{"id": "node_new", "feature_indices": [1, 2], "content": "Fresh new memory"}]
        res1 = self.taker.findlink("node_new", candidate_pool=pool1)
        self.assertEqual(res1["action"], "became_focused")
        self.assertEqual(res1["focused_id"], "node_new")
        self.assertEqual(pool1[0]["role"], "focused")

        # Trường hợp 2: Có Focused nhưng overlap < 25%
        pool2 = [
            {"id": "foc_tech", "feature_indices": [10, 20, 30, 40], "content": "Python backend", "role": "focused"},
            {"id": "node_cooking", "feature_indices": [99, 100, 101, 102], "content": "Cooking pasta"},
        ]
        res2 = self.taker.findlink("node_cooking", candidate_pool=pool2)
        self.assertEqual(res2["action"], "became_focused")
        self.assertEqual(res2["focused_id"], "node_cooking")
        self.assertEqual(pool2[1]["role"], "focused")

    def test_findlink_links_directly_when_focused_has_room(self):
        """Test khi có Focused phù hợp (overlap >= 25%) và còn slot trống -> Link thẳng vào Focused."""
        pool = [
            {"id": "foc_tea", "feature_indices": [1, 2, 3], "content": "Green tea preferences", "role": "focused"},
            {"id": "node_matcha", "feature_indices": [1, 2], "content": "Matcha latte fan"},
        ]
        res = self.taker.findlink("node_matcha", candidate_pool=pool)
        self.assertEqual(res["action"], "linked_to_focused")
        self.assertEqual(res["target_id"], "foc_tea")
        self.assertEqual(pool[1]["role"], "branch")
        self.assertIn("foc_tea", pool[1]["links"])
        self.assertIn("node_matcha", pool[0]["links"])

    def test_findlink_links_to_branch_as_shared_when_focused_is_full(self):
        """Test khi Focused phù hợp nhưng đã đầy 10 slot -> Tự link vào Branch phù hợp và biến nó thành Shared!"""
        pool = [
            {
                "id": "foc_full",
                "feature_indices": [1, 2, 3],
                "content": "Full focused root",
                "role": "focused",
                "cluster_links": {"foc_full": [{"target_id": f"dummy_{i}", "rel": "branch"} for i in range(10)]},
            },
            {
                "id": "branch_avail",
                "feature_indices": [1, 2],
                "content": "Branch node with spare slots",
                "role": "branch",
                "cluster_id": "foc_full",
                "cluster_links": {"foc_full": [{"target_id": "foc_full", "rel": "focused"}]},
            },
            {
                "id": "node_incoming",
                "feature_indices": [1, 2],
                "content": "Incoming new memory node",
            },
        ]

        res = self.taker.findlink("node_incoming", candidate_pool=pool)
        self.assertEqual(res["action"], "linked_to_branch_as_shared")
        self.assertEqual(res["target_id"], "branch_avail")

        br_node = [n for n in pool if n["id"] == "branch_avail"][0]
        self.assertTrue(br_node.get("is_shared"), "Branch được link cưỡng bức phải biến thành Shared!")
        self.assertIn("node_incoming", br_node["links"])

    # =========================================================================
    # 5. TEST LINKTAKER.DELETE(): XÓA NODE & AUTO-RECLUSTER KHI FOCUSED < 25
    # =========================================================================
    def test_delete_cleans_links_and_relinks_when_cluster_under_25(self):
        """Test xóa node dọn sạch mọi link 2 chiều và tự động chạy lại autolink khi cụm < 25 nodes."""
        pool = [
            {
                "id": "foc_target",
                "feature_indices": [1, 2],
                "content": "Focused node for cluster",
                "role": "focused",
                "cluster_id": "foc_target",
            },
            {
                "id": "del_node",
                "feature_indices": [1, 2],
                "content": "Node to be deleted",
                "role": "branch",
                "cluster_id": "foc_target",
            },
            {
                "id": "other_node",
                "feature_indices": [1, 2],
                "content": "Other member of cluster",
                "role": "branch",
                "cluster_id": "foc_target",
            },
        ]

        # Thiết lập liên kết giữa các node
        self.taker.link("foc_target", focused_id="foc_target", candidate_pool=pool)

        foc_target = pool[0]
        self.assertIn("del_node", foc_target["links"])

        # Xóa del_node -> Vì cụm foc_target có 2 nodes còn lại (< 25), nó kích hoạt autolink lại!
        del_report = self.taker.delete("del_node", candidate_pool=pool)
        self.assertEqual(del_report["status"], "success")
        self.assertEqual(del_report["deleted_node_id"], "del_node")

        # del_node phải bị xóa khỏi pool
        self.assertNotIn("del_node", [n["id"] for n in pool])

        # Link trỏ về del_node ở foc_target phải biến mất
        self.assertNotIn("del_node", foc_target["links"])

        # Cụm < 25 phải có báo cáo autolink được kích hoạt lại
        self.assertEqual(len(del_report["relinked_clusters"]), 1)
        self.assertEqual(del_report["relinked_clusters"][0]["focused_id"], "foc_target")

    # =========================================================================
    # 6. TEST CROSS-DOMAIN RULES: CHỦ QUYỀN CHÂU LỤC & TỰ ĐỘNG THÀNH SHARED NODE
    # =========================================================================
    def test_cross_domain_linking_automatically_becomes_shared_node(self):
        """
        Định luật bắt buộc: Khi một Domain lấy node của Domain khác về dùng,
        node đó MẶC ĐỊNH trở thành Shared Node, KHÔNG cắt link của Domain mẹ.
        """
        pool = [
            {
                "id": "foc_user",
                "domain": "user",
                "role": "focused",
                "feature_indices": [1, 2, 3],
                "content": "User project preferences",
            },
            {
                "id": "node_env",
                "domain": "environment",
                "role": "branch",
                "feature_indices": [1, 2],
                "content": "Workplace office setup",
                "cluster_id": "foc_env_root",
                "shared_clusters": ["foc_env_root"],
            },
        ]

        linked = self.taker.link("foc_user", focused_id="foc_user", candidate_pool=pool)
        self.assertIn("node_env", linked)

        node_env = [n for n in pool if n["id"] == "node_env"][0]
        self.assertTrue(node_env.get("is_shared"), "Node xuyên Domain buộc phải là Shared Node!")
        self.assertIn("foc_env_root", node_env.get("shared_clusters", []), "Không được cắt link Domain mẹ!")
        self.assertIn("foc_user", node_env.get("shared_clusters", []), "Phải thêm vào cluster mới!")
        self.assertEqual(node_env.get("domain"), "environment", "Vị trí domain mẹ phải được bảo toàn!")

    def test_cross_domain_usurpation_strictly_prohibited(self):
        """
        Định luật bắt buộc: Nghiêm cấm Đảo chính xuyên Domain.
        Một Branch của Domain khác không được phép lật đổ Focused Node của Domain khác.
        """
        pool = [
            {
                "id": "foc_user",
                "domain": "user",
                "role": "focused",
                "content": "User core profile",
            },
            {
                "id": "br_env",
                "domain": "environment",
                "role": "branch",
                "content": "Environment sensor data",
            },
        ]

        with self.assertRaises(LinkingError) as ctx:
            self.taker.usurp(focused_id="foc_user", branch_id="br_env", candidate_pool=pool)
        self.assertIn("Cross-Domain Usurpation Prohibited", str(ctx.exception))

    def test_usurp_intra_domain_success(self):
        """
        Test Đảo chính nội bộ cùng Domain thành công:
        - Branch được thăng cấp lên Focused, đóng băng attention decay.
        - Focused cũ bị giáng cấp xuống Branch, rã đông attention decay.
        - Di chuyển và kế thừa toàn bộ liên kết thần dân sang Focused mới.
        """
        pool = [
            {
                "id": "foc_old",
                "domain": "user",
                "role": "focused",
                "attention_frozen": True,
                "content": "Old user focus",
                "cluster_links": {
                    "foc_old": [
                        {"target_id": "br_hero", "rel": "branch"},
                        {"target_id": "follower_1", "rel": "branch"},
                    ]
                },
                "links": ["br_hero", "follower_1"],
            },
            {
                "id": "br_hero",
                "domain": "user",
                "role": "branch",
                "attention_frozen": False,
                "content": "Hero branch rescued query",
                "cluster_links": {
                    "foc_old": [{"target_id": "foc_old", "rel": "focused"}]
                },
                "links": ["foc_old"],
            },
            {
                "id": "follower_1",
                "domain": "user",
                "role": "branch",
                "attention_frozen": False,
                "cluster_id": "foc_old",
                "content": "Follower citizen node",
                "cluster_links": {
                    "foc_old": [{"target_id": "foc_old", "rel": "focused"}]
                },
                "links": ["foc_old"],
            },
        ]

        result = self.taker.usurp("foc_old", "br_hero", candidate_pool=pool)
        self.assertEqual(result["status"], "usurpation_successful")

        hero = [n for n in pool if n["id"] == "br_hero"][0]
        old = [n for n in pool if n["id"] == "foc_old"][0]
        follower = [n for n in pool if n["id"] == "follower_1"][0]

        # Kiểm tra vai trò và attention frozen
        self.assertEqual(hero["role"], "focused")
        self.assertTrue(hero["attention_frozen"])
        self.assertEqual(hero["cluster_id"], "br_hero")

        self.assertEqual(old["role"], "branch")
        self.assertFalse(old["attention_frozen"])
        self.assertEqual(old["cluster_id"], "br_hero")

        # Kiểm tra di chuyển thần dân
        self.assertEqual(follower["cluster_id"], "br_hero")
        self.assertIn("br_hero", follower["cluster_links"])
        self.assertNotIn("foc_old", follower["cluster_links"])

    # =========================================================================
    # 7. TEST ENSURE_DOMAIN_FOCUSED(): MỖI DOMAIN DUY TRÌ ÍT NHẤT 1 FOCUSED
    # =========================================================================
    def test_ensure_domain_focused(self):
        """
        Test đảm bảo mỗi Domain luôn duy trì ít nhất 1 Focused Node.
        """
        pool = [
            {"id": "kn_1", "domain": "knowledge", "content": "Python algorithms"},
            {"id": "kn_2", "domain": "knowledge", "content": "Database indexing"},
        ]

        chosen = self.taker.ensure_domain_focused(domain="knowledge", candidate_pool=pool)
        self.assertIsNotNone(chosen)
        self.assertIn(chosen, ["kn_1", "kn_2"])

        chosen_node = [n for n in pool if n["id"] == chosen][0]
        self.assertEqual(chosen_node["role"], "focused")
        self.assertTrue(chosen_node["attention_frozen"])

        # Gọi lại lần 2 -> Giữ nguyên Focused đã có
        chosen_second = self.taker.ensure_domain_focused(domain="knowledge", candidate_pool=pool)
        self.assertEqual(chosen_second, chosen)

    # =========================================================================
    # 8. TEST RETRIEVE_WITH_ESCALATION() & ACTIVE CLARIFICATION
    # =========================================================================
    def test_retrieve_with_escalation_all_levels(self):
        """
        Test toàn bộ 4 cấp độ truy hồi leo thang:
        - Cấp độ 1: Khớp điểm đơn nhất trong Focused domain (không mở link).
        - Cấp độ 2: Lan truyền nội cụm Focused domain khi cần cứu vớt.
        - Cấp độ 3: Nhảy xuyên cụm qua Shared Nodes.
        - Cấp độ 4 & Fallback: Báo Active Clarification khi cạn kiệt.
        """
        pool = [
            {
                "id": "usr_tea",
                "domain": "user",
                "role": "focused",
                "cluster_id": "usr_tea",
                "feature_indices": ["drink", "tea"],
                "content": "User loves drinking green tea",
                "links": ["usr_matcha"],
            },
            {
                "id": "usr_matcha",
                "domain": "user",
                "role": "branch",
                "cluster_id": "usr_tea",
                "feature_indices": ["tea", "matcha"],
                "content": "User especially enjoys iced matcha latte",
                "links": ["usr_tea", "shared_cafe"],
                "is_shared": True,
                "shared_clusters": ["usr_tea", "env_cafe_foc"],
            },
            {
                "id": "shared_cafe",
                "domain": "environment",
                "role": "branch",
                "cluster_id": "env_cafe_foc",
                "feature_indices": ["cafe", "place"],
                "content": "Quiet cafe near campus with wifi",
                "links": ["usr_matcha"],
                "is_shared": True,
                "shared_clusters": ["env_cafe_foc", "usr_tea"],
            },
        ]

        # Level 1: Best match đơn điểm
        r1 = self.taker.retrieve_with_escalation(
            query_text="green tea",
            extracted_concepts=["drink", "tea"],
            focused_domain="user",
            escalation_level=1,
            candidate_pool=pool,
        )
        self.assertEqual(r1["level"], 1)
        self.assertFalse(r1["needs_clarification"])
        self.assertEqual(len(r1["primary_nodes"]), 1)
        self.assertEqual(r1["primary_nodes"][0]["id"], "usr_tea")

        # Level 2: Intra-cluster rescue
        r2 = self.taker.retrieve_with_escalation(
            query_text="matcha",
            extracted_concepts=["matcha"],
            focused_domain="user",
            escalation_level=2,
            candidate_pool=pool,
        )
        self.assertEqual(r2["level"], 2)
        primary_ids = [n["id"] for n in r2["primary_nodes"]]
        self.assertIn("usr_matcha", primary_ids)

        # Level 3: Cross-cluster jump qua Shared node
        r3 = self.taker.retrieve_with_escalation(
            query_text="cafe campus wifi",
            extracted_concepts=["cafe"],
            focused_domain="user",
            escalation_level=3,
            candidate_pool=pool,
        )
        self.assertEqual(r3["level"], 3)
        self.assertFalse(r3["needs_clarification"])
        supp_ids = [n["id"] for n in r3["supporting_nodes"]]
        self.assertIn("shared_cafe", supp_ids)

        # Level 4 Fallback: Active Clarification khi không tìm thấy gì
        r4 = self.taker.retrieve_with_escalation(
            query_text="quantum physics astronaut spaceship",
            extracted_concepts=["space"],
            focused_domain="user",
            escalation_level=4,
            candidate_pool=pool,
        )
        self.assertTrue(r4["needs_clarification"])
        prompt_lines = self.taker.format_prompt_block(
            r4["primary_nodes"], r4["supporting_nodes"], needs_clarification=r4["needs_clarification"]
        )
        self.assertTrue(any("[MEMORY STATUS]" in line for line in prompt_lines))

    # =========================================================================
    # 9. TEST EXCEPTIONS SEPARATION & ANTI-CLIQUE / SIBLING ISOLATION
    # =========================================================================
    def test_exceptions_hierarchy(self):
        """Test toàn bộ Exception mới tách file kế thừa chuẩn từ LinkingError."""
        self.assertTrue(issubclass(RequiredFocusedNodeError, LinkingError))
        self.assertTrue(issubclass(CrossDomainUsurpationError, LinkingError))
        self.assertTrue(issubclass(NodeNotFoundError, LinkingError))
        self.assertTrue(issubclass(StorageLinkingError, LinkingError))

        # Đảm bảo ném đúng specialized error và vẫn bắt được bằng LinkingError
        with self.assertRaises(RequiredFocusedNodeError):
            raise RequiredFocusedNodeError("Test required focused")

        with self.assertRaises(LinkingError):
            raise CrossDomainUsurpationError("Test coup attempt")

    def test_no_sibling_cross_linking_clique_in_f1(self):
        """
        FIX BUG: Kiểm tra không bao giờ xảy ra lỗi 'Anh em cùng tầng F1 tự link lẫn nhau'.
        Focused Node (F0) liên kết với 10 node Branch F1 (A, B, C, D, E, F, G, H, I, J).
        Khi quét xuống dưới:
        - A KHÔNG ĐƯỢC tự link với B, C, D... J.
        - Mỗi node F1 chỉ có đúng 1 link duy nhất (hướng về F0).
        - Toàn bộ 10 node F1 đều còn nguyên 9 slot trống, KHÔNG BỊ BIẾN THÀNH BLOCK NODE!
        """
        # Tạo F0 và 10 ứng viên F1 có điểm tương đồng giảm dần nhẹ
        pool = [
            {
                "id": "F0",
                "feature_indices": [1, 2, 3, 4, 5],
                "content": "Core Focused Node root",
                "role": "focused",
            }
        ]
        sibling_names = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
        for name in sibling_names:
            pool.append({
                "id": name,
                "feature_indices": [1, 2, 3],
                "content": f"Branch node {name} at layer F1",
            })

        # Chạy autolink trên F0
        report = self.taker.autolink("F0", candidate_pool=pool, max_links_per_node=10)
        self.assertEqual(report["focused_id"], "F0")
        self.assertEqual(report["status"], "completed")

        f0 = [n for n in pool if n["id"] == "F0"][0]
        self.assertEqual(len(f0["links"]), 10)
        self.assertEqual(set(f0["links"]), set(sibling_names))

        # Kiểm tra từng node F1: TUYỆT ĐỐI không link với bất kỳ anh em nào
        for name in sibling_names:
            node = [n for n in pool if n["id"] == name][0]
            # Link của node F1 chỉ được chứa F0
            self.assertEqual(node["links"], ["F0"], f"Node {name} chỉ được phép link với F0, không được link với anh em!")
            # Node F1 không được bị cạn slot hay bị đánh dấu is_block
            self.assertFalse(node.get("is_block", False), f"Node {name} phải còn 9 slot trống, không được biến thành Block Node!")

    def test_downward_multi_branch_converging_to_lower_block(self):
        """
        Test đúng định nghĩa Block Node:
        Nhiều node F1 ở trên cùng link xuống MỘT node F2 ở dưới.
        Node F2 nhận các link từ các node gần Focus hơn, và khi đầy slot thì biến thành Block Node!
        """
        pool = [
            {
                "id": "F0",
                "feature_indices": [1, 2, 3, 4],
                "content": "Core root",
                "role": "focused",
            },
            {"id": "F1_1", "feature_indices": [1, 2, 3], "content": "Branch F1 1"},
            {"id": "F1_2", "feature_indices": [1, 2, 3], "content": "Branch F1 2"},
            {"id": "F2_target", "feature_indices": [1, 2], "content": "Subordinate at F2"},
        ]

        # autolink với max_links_per_node=2 để F2_target nhanh chóng thành block
        report = self.taker.autolink("F0", candidate_pool=pool, max_links_per_node=2)

        f1_1 = [n for n in pool if n["id"] == "F1_1"][0]
        f1_2 = [n for n in pool if n["id"] == "F1_2"][0]
        f2 = [n for n in pool if n["id"] == "F2_target"][0]

        # F1_1 và F1_2 không link với nhau
        self.assertNotIn("F1_2", f1_1["links"])
        self.assertNotIn("F1_1", f1_2["links"])

        # Nhưng cả F1_1 và F1_2 đều link xuống F2_target
        self.assertIn("F2_target", f1_1["links"])
        self.assertIn("F2_target", f1_2["links"])

        # F2_target nhận 2 link từ cấp trên (F1_1 và F1_2) -> đạt limit 2 -> trở thành Block Node!
        self.assertTrue(f2.get("is_block"))
        self.assertEqual(set(f2["links"]), {"F1_1", "F1_2"})

    # =========================================================================
    # 9. TEST LINKTAKER.AUTOFORM(): TỰ ĐỘNG LINK TOÀN BỘ, TỰ THÊM FOCUSED & TỰ CÂN BẰNG
    # =========================================================================
    def test_autoform_empty_pool(self):
        """Test autoform trên tập rỗng trả về status empty an toàn."""
        res = self.taker.autoform(candidate_pool=[])
        self.assertEqual(res["status"], "empty")
        self.assertEqual(res["total_nodes"], 0)

    def test_autoform_multicluster_adaptive_formation(self):
        """
        Test autoform tự động phân cụm cho dữ liệu chưa hề có Focused Node nào:
        - 4 node về chủ đề Trà / Đồ uống (features 1, 2)
        - 4 node về chủ đề Lập trình / Rust (features 10, 20)
        - 1 node Shared lai giữa cả 2 chủ đề (features 1, 10)
        -> autoform phải tự bầu Focused Node, tự tạo cụm thứ 2 cho orphans, và tự gắn cờ is_shared!
        """
        pool = [
            # Cụm 1: Trà
            {"id": "tea_1", "domain": "user", "feature_indices": [1, 2], "content": "Iced matcha latte", "importance": 15.0},
            {"id": "tea_2", "domain": "user", "feature_indices": [1, 2], "content": "Green tea ceremony"},
            {"id": "tea_3", "domain": "user", "feature_indices": [1, 2], "content": "Oolong tea preferences"},
            {"id": "tea_4", "domain": "user", "feature_indices": [1, 2], "content": "Jasmine tea brewing"},

            # Cụm 2: Rust / Coding
            {"id": "rust_1", "domain": "user", "feature_indices": [10, 20], "content": "Project PAA Rust backend", "importance": 14.0},
            {"id": "rust_2", "domain": "user", "feature_indices": [10, 20], "content": "Memory safety in Rust"},
            {"id": "rust_3", "domain": "user", "feature_indices": [10, 20], "content": "Async tokio runtime"},
            {"id": "rust_4", "domain": "user", "feature_indices": [10, 20], "content": "Cargo package manager"},

            # Node lai (Hybrid)
            {"id": "hybrid_1", "domain": "user", "feature_indices": [1, 10], "content": "Drinking tea while coding Rust"},
        ]

        report = self.taker.autoform(candidate_pool=pool)
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["total_nodes"], 9)
        # Hệ thống phải tự động tạo ít nhất 2 cụm Focused (1 cho Trà, 1 cho Rust)
        self.assertGreaterEqual(report["total_clusters"], 2)
        self.assertIn("tea_1", report["focused_nodes"])
        self.assertIn("rust_1", report["focused_nodes"])

        # Toàn bộ 9 node đều phải được liên kết (không có node nào bị bỏ rơi)
        for n in pool:
            self.assertTrue(len(n.get("links", [])) > 0 or self.taker.is_focused_node(n), f"Node {n['id']} phải được liên kết!")

    def test_autoform_cross_domain_sovereignty_and_shared_enforcement(self):
        """
        Test autoform bảo đảm Chủ quyền Châu lục:
        - Domain 'user' và domain 'environment' mỗi domain có ít nhất 1 Focused Node.
        - Node môi trường khi liên kết vào cụm của user phải tự động trở thành Shared Node!
        """
        pool = [
            {"id": "u1", "domain": "user", "feature_indices": [1, 2], "content": "User habits", "importance": 20.0},
            {"id": "u2", "domain": "user", "feature_indices": [1, 2], "content": "User preferences"},
            {"id": "e1", "domain": "environment", "feature_indices": [1, 2], "content": "Cat Pixel sleeping spot", "importance": 15.0},
            {"id": "e2", "domain": "environment", "feature_indices": [1, 2], "content": "Room workstation desk"},
        ]

        report = self.taker.autoform(candidate_pool=pool)
        self.assertEqual(report["status"], "completed")

        # Cả 2 domain đều phải có Focused riêng
        focused_domains = set()
        for fid in report["focused_nodes"]:
            node = next(n for n in pool if n["id"] == fid)
            focused_domains.add(node["domain"])

        self.assertIn("user", focused_domains)
        self.assertIn("environment", focused_domains)

    def test_autoform_max_capacity_blocking(self):
        """Test autoform tự điều chỉnh giới hạn max 10 links và gắn is_block = True."""
        pool = [{"id": "hub", "domain": "user", "feature_indices": [1, 2], "content": "Central Hub", "importance": 30.0}]
        for i in range(12):
            pool.append({"id": f"spoke_{i:02d}", "domain": "user", "feature_indices": [1, 2], "content": f"Spoke {i}"})

        report = self.taker.autoform(candidate_pool=pool, max_links_per_node=5)
        self.assertEqual(report["status"], "completed")

        hub = next(n for n in pool if n["id"] == "hub")
        self.assertEqual(len(hub["links"]), 5)
        self.assertTrue(hub.get("is_block"))
        self.assertIn("hub", report["blocked_nodes"])

    # =========================================================================
    # 10. TEST KNOWLEDGE SEPARATION & LOCKED NODES (ISOLATION, NO RESET, NO USURP)
    # =========================================================================
    def test_knowledge_locked_node_no_reset_and_strict_domain_isolation(self):
        """
        Test quy tắc Knowledge & Locked Node:
        - Knowledge Focused Node tự động là Locked Node (is_locked = True).
        - Không lan ra ngoài sang domain 'user' hay 'environment'.
        - Không reset link cũ khi chạy autolink lần tiếp theo, chỉ bồi đắp thêm node mới.
        """
        pool = [
            {
                "id": "kn_topic_python",
                "domain": "knowledge",
                "role": "focused",
                "is_locked": True,
                "feature_indices": [100, 200, 300],
                "content": "Python programming language core specification",
            },
            {
                "id": "kn_sub_1",
                "domain": "knowledge",
                "feature_indices": [100, 200],
                "content": "Python GIL and asyncio event loop",
            },
            {
                "id": "usr_python_fan",
                "domain": "user",
                "feature_indices": [100, 200, 300],
                "content": "User writes Python scripts every day",
            },
        ]

        # Lần 1: autolink cho kn_topic_python
        r1 = self.taker.autolink("kn_topic_python", candidate_pool=pool)
        self.assertTrue(r1["is_locked"])
        self.assertFalse(r1["was_reset"])

        kn_root = next(n for n in pool if n["id"] == "kn_topic_python")
        usr_node = next(n for n in pool if n["id"] == "usr_python_fan")

        # Knowledge chỉ link với kn_sub_1, TUYỆT ĐỐI không lan sang usr_python_fan
        self.assertIn("kn_sub_1", kn_root["links"])
        self.assertNotIn("usr_python_fan", kn_root["links"])
        self.assertEqual(usr_node.get("links", []), [])

        # Thêm một node knowledge mới vào pool và gọi autolink lần 2 -> Không reset kn_sub_1!
        pool.append({
            "id": "kn_sub_2",
            "domain": "knowledge",
            "feature_indices": [200, 300],
            "content": "Python type hints and dataclasses",
        })
        r2 = self.taker.autolink("kn_topic_python", candidate_pool=pool)
        self.assertFalse(r2["was_reset"])
        self.assertIn("kn_sub_1", kn_root["links"])
        self.assertIn("kn_sub_2", kn_root["links"])

    def test_knowledge_locked_node_prohibits_usurpation(self):
        """
        Test định luật bất khả xâm phạm của Locked Node / Knowledge Focused Node:
        Nghiêm cấm đảo chính (usurp) trên Locked Node hoặc trong domain 'knowledge'.
        """
        pool = [
            {
                "id": "kn_foc",
                "domain": "knowledge",
                "role": "focused",
                "is_locked": True,
                "content": "Core physics theorem",
            },
            {
                "id": "kn_branch",
                "domain": "knowledge",
                "role": "branch",
                "content": "Sub-theorem derivation",
            },
        ]

        with self.assertRaises(LockedNodeUsurpationError) as ctx:
            self.taker.usurp("kn_foc", "kn_branch", candidate_pool=pool)
        self.assertTrue(issubclass(LockedNodeUsurpationError, LockedNodeError))
        self.assertTrue(issubclass(LockedNodeError, LinkingError))
        self.assertIn("Locked Node Usurpation Prohibited", str(ctx.exception))

    def test_two_stage_autoform_knowledge_first_and_shared_borrowing(self):
        """
        Test cơ chế 2-Stage Autoform:
        - Giai đoạn 1: Knowledge chạy link trước, cô lập nội bộ, đóng khóa Locked Node.
        - Giai đoạn 2: Các domain động (user, environment) chạy link sau và mượn thông tin
          từ Knowledge dưới dạng Shared Node (is_shared = True) mà không phá vỡ cụm Knowledge.
        """
        pool = [
            # Knowledge nodes
            {
                "id": "kn_rust",
                "domain": "knowledge",
                "feature_indices": [10, 20, 30],
                "content": "Rust borrow checker and ownership rules",
                "importance": 25.0,
            },
            {
                "id": "kn_cargo",
                "domain": "knowledge",
                "feature_indices": [10, 20],
                "content": "Cargo build system and crates.io",
            },
            # User nodes cùng chủ đề Rust
            {
                "id": "usr_proj",
                "domain": "user",
                "feature_indices": [10, 20, 30],
                "content": "User is building Project PAA in Rust",
                "importance": 20.0,
            },
        ]

        report = self.taker.autoform(candidate_pool=pool)
        self.assertEqual(report["status"], "completed")
        self.assertIn("kn_rust", report["locked_nodes"])
        self.assertIn("kn_rust", report["knowledge_clusters"])
        self.assertIn("usr_proj", report["dynamic_clusters"])

        kn_rust = next(n for n in pool if n["id"] == "kn_rust")
        kn_cargo = next(n for n in pool if n["id"] == "kn_cargo")
        usr_proj = next(n for n in pool if n["id"] == "usr_proj")

        # kn_rust vẫn giữ nguyên là Locked Focused Node của cụm kn_rust
        self.assertTrue(kn_rust.get("is_locked"))
        self.assertEqual(kn_rust.get("cluster_id"), "kn_rust")
        self.assertEqual(kn_cargo.get("cluster_id"), "kn_rust")

        # usr_proj mượn thông tin từ knowledge dưới dạng Shared Node
        borrowed_kn = [
            n for n in (kn_rust, kn_cargo)
            if "usr_proj" in n.get("shared_clusters", [])
        ]
        self.assertTrue(len(borrowed_kn) >= 1, "User cluster phải mượn được thông tin từ Knowledge dưới dạng Shared!")
        for bn in borrowed_kn:
            self.assertTrue(bn.get("is_shared"))
            self.assertEqual(bn.get("domain"), "knowledge")
            self.assertEqual(bn.get("cluster_id"), "kn_rust")

    # =========================================================================
    # 11. TEST ATTENTION DYNAMICS & ACCELERATED DECAY (TICK_ATTENTION)
    # =========================================================================
    def test_tick_attention_accelerated_decay_and_auto_vanish(self):
        """
        Test cơ chế suy giảm Attention gia tốc (càng thấp càng bị trừ mạnh tay):
        - Focused Node và Locked Node được miễn trừ (attention_frozen).
        - Node có attention thấp bị trừ nhiều hơn node có attention cao.
        - Khi attention <= 0, node tự động biến mất khỏi bộ nhớ và gọt sạch link 2 chiều!
        """
        pool = [
            {
                "id": "foc_main",
                "domain": "user",
                "role": "focused",
                "attention": 10.0,
                "attention_frozen": True,
                "links": ["br_high", "br_low", "br_dying"],
            },
            {
                "id": "br_high",
                "domain": "user",
                "role": "branch",
                "attention": 10.0,
                "links": ["foc_main"],
            },
            {
                "id": "br_low",
                "domain": "user",
                "role": "branch",
                "attention": 3.0,
                "links": ["foc_main"],
            },
            {
                "id": "br_dying",
                "domain": "user",
                "role": "branch",
                "attention": 0.8,
                "links": ["foc_main"],
            },
        ]

        res = self.taker.tick_attention(candidate_pool=pool, base_drop=0.5, accel_scale=2.0)
        self.assertIn("foc_main", res["protected_nodes"])
        self.assertIn("br_dying", res["deleted_nodes"])

        # Kiểm tra br_dying đã biến mất hoàn toàn khỏi pool và khỏi links của foc_main
        remaining_ids = [n["id"] for n in pool]
        self.assertNotIn("br_dying", remaining_ids)
        foc_main = next(n for n in pool if n["id"] == "foc_main")
        self.assertNotIn("br_dying", foc_main["links"])
        self.assertEqual(foc_main["attention"], 10.0)

        # Kiểm tra gia tốc suy giảm: độ sụt của br_low (attention=3.0) phải LỚN HƠN độ sụt của br_high (attention=10.0)
        br_high = next(n for n in pool if n["id"] == "br_high")
        br_low = next(n for n in pool if n["id"] == "br_low")
        drop_high = 10.0 - br_high["attention"]
        drop_low = 3.0 - br_low["attention"]
        self.assertGreater(drop_low, drop_high, "Attention càng thấp phải bị trừ càng mạnh tay!")

        # Test boost_attention hồi phục điểm chú ý
        boost_res = self.taker.boost_attention("br_low", boost_amount=4.0, candidate_pool=pool)
        self.assertGreater(boost_res["new_attention"], boost_res["old_attention"])

    # =========================================================================
    # 12. TEST CLUSTER MITOSIS (PHÂN BÀO CỤM QUÁ TẢI CHO DYNAMIC DOMAINS)
    # =========================================================================
    def test_cluster_mitosis_splits_oversized_dynamic_cluster_but_skips_knowledge(self):
        """
        Test cơ chế Phân bào (Mitosis):
        - Cụm thuộc domain động ('user') khi vượt ngưỡng mitosis_threshold sẽ tự tách nhánh mạnh nhất
          ra làm Focused Node mới, chia sẻ thần dân tương thích và giữ cầu nối Shared Node.
        - Cụm thuộc 'knowledge' (hoặc Locked Node) TUYỆT ĐỐI không phân bào.
        """
        pool = [
            {
                "id": "usr_root",
                "domain": "user",
                "role": "focused",
                "cluster_id": "usr_root",
                "feature_indices": [1, 2, 3],
                "content": "User main profile and lifestyle",
            },
            {
                "id": "usr_subleader",
                "domain": "user",
                "role": "branch",
                "cluster_id": "usr_root",
                "feature_indices": [10, 20, 30],
                "attention": 15.0,
                "content": "User gaming hardware and competitive esports",
            },
        ]
        # Tạo thêm 6 node con xoay quanh usr_subleader và usr_root để vượt ngưỡng threshold=6
        for i in range(6):
            pool.append({
                "id": f"usr_game_{i}",
                "domain": "user",
                "role": "branch",
                "cluster_id": "usr_root",
                "feature_indices": [10, 20] if i < 4 else [1, 2],
                "content": f"Gaming peripheral item {i}",
            })

        # Thêm cụm knowledge lớn tương đương để kiểm chứng knowledge không bị phân bào
        pool.append({
            "id": "kn_big",
            "domain": "knowledge",
            "role": "focused",
            "is_locked": True,
            "cluster_id": "kn_big",
            "feature_indices": [50, 60],
            "content": "Encyclopedia root",
        })
        for i in range(7):
            pool.append({
                "id": f"kn_item_{i}",
                "domain": "knowledge",
                "role": "branch",
                "cluster_id": "kn_big",
                "feature_indices": [50, 60],
                "content": f"Encyclopedia entry {i}",
            })

        # Liên kết ban đầu cho usr_root
        self.taker.autolink("usr_root", candidate_pool=pool)

        # Chạy mitosis với threshold = 6
        m_res = self.taker.mitosis(candidate_pool=pool, mitosis_threshold=6)
        self.assertEqual(m_res["total_splits"], 1)

        split_info = m_res["split_clusters"][0]
        self.assertEqual(split_info["parent_focused_id"], "usr_root")
        new_foc_id = split_info["new_focused_id"]
        new_foc_node = next(n for n in pool if n["id"] == new_foc_id)

        self.assertEqual(new_foc_node["role"], "focused")
        self.assertTrue(new_foc_node["attention_frozen"])
        self.assertGreater(split_info["migrated_count"], 0)

    # =========================================================================
    # 13. REGRESSION TESTS: CROSS-DOMAIN USURP, SHARED LIFECYCLE & ANTI-DILUTION
    # =========================================================================
    def test_cross_domain_usurpation_inferred_prefix_and_shared_child_protection(self):
        """
        Test chặn đảo chính xuyên domain kể cả khi node thiếu trường 'domain' (suy luận từ tiền tố ID),
        và bảo vệ cluster_id gốc của Shared Node xuyên domain khi cụm mượn thực hiện usurp nội bộ.
        """
        pool_missing_dom = [
            {"id": "usr_00001", "role": "focused", "content": "User focus without explicit domain"},
            {"id": "env_00001", "role": "branch", "content": "Env branch without explicit domain"},
        ]
        with self.assertRaises(CrossDomainUsurpationError):
            self.taker.usurp("usr_00001", "env_00001", candidate_pool=pool_missing_dom)

        # Kiểm tra bảo vệ Shared Node khác domain khi usurp nội domain
        pool_shared = [
            {
                "id": "usr_old",
                "domain": "user",
                "role": "focused",
                "cluster_id": "usr_old",
                "cluster_links": {
                    "usr_old": [
                        {"target_id": "usr_hero", "rel": "branch"},
                        {"target_id": "env_shared", "rel": "branch"},
                    ]
                },
                "links": ["usr_hero", "env_shared"],
            },
            {
                "id": "usr_hero",
                "domain": "user",
                "role": "branch",
                "cluster_id": "usr_old",
                "cluster_links": {"usr_old": [{"target_id": "usr_old", "rel": "focused"}]},
                "links": ["usr_old"],
            },
            {
                "id": "env_shared",
                "domain": "environment",
                "role": "branch",
                "cluster_id": "env_root",
                "is_shared": True,
                "shared_clusters": ["env_root", "usr_old"],
                "cluster_links": {
                    "env_root": [{"target_id": "env_root", "rel": "focused"}],
                    "usr_old": [{"target_id": "usr_old", "rel": "focused"}],
                },
                "links": ["env_root", "usr_old"],
            },
        ]
        res = self.taker.usurp("usr_old", "usr_hero", candidate_pool=pool_shared)
        self.assertEqual(res["status"], "usurpation_successful")

        env_s = next(n for n in pool_shared if n["id"] == "env_shared")
        self.assertEqual(env_s["cluster_id"], "env_root", "Không được ghi đè cluster_id gốc của Shared Node khác domain!")
        self.assertTrue(env_s["is_shared"])
        self.assertIn("usr_hero", env_s["shared_clusters"])
        self.assertNotIn("usr_old", env_s["shared_clusters"])
        self.assertIn("usr_hero", env_s["cluster_links"])

    def test_delete_focused_cleans_shared_node_compartments_and_reassigns_cluster_id(self):
        """
        Test khi xóa một Focused Node:
        - Xóa sạch khoang cluster_links[deleted_id] và ID trong shared_clusters của Shared Node.
        - Tự động chuyển giao cluster_id sang cụm hợp lệ còn lại trong shared_clusters.
        - Tự động hạ cờ is_shared về False nếu chỉ còn 1 cụm duy nhất.
        """
        pool = [
            {
                "id": "usr_f1",
                "domain": "user",
                "role": "focused",
                "cluster_id": "usr_f1",
                "feature_indices": [1, 2, 99],
                "content": "Focus 1",
            },
            {
                "id": "usr_f2",
                "domain": "user",
                "role": "focused",
                "cluster_id": "usr_f2",
                "feature_indices": [1, 2, 88],
                "content": "Focus 2",
            },
            {
                "id": "usr_s",
                "domain": "user",
                "role": "branch",
                "feature_indices": [1, 2],
                "content": "Shared between f1 and f2",
            },
        ]
        self.taker.link("usr_f1", focused_id="usr_f1", candidate_pool=pool)
        self.taker.link("usr_f2", focused_id="usr_f2", candidate_pool=pool, shared_margin=0.2)

        usr_s = next(n for n in pool if n["id"] == "usr_s")
        self.assertTrue(usr_s.get("is_shared"))
        self.assertEqual(set(usr_s.get("shared_clusters", [])), {"usr_f1", "usr_f2"})

        self.taker.delete("usr_f1", candidate_pool=pool)
        self.assertNotIn("usr_f1", usr_s.get("shared_clusters", []))
        self.assertNotIn("usr_f1", usr_s.get("cluster_links", {}))
        self.assertEqual(usr_s.get("cluster_id"), "usr_f2")
        self.assertFalse(usr_s.get("is_shared"))
        self.assertEqual(usr_s.get("links"), ["usr_f2"])

    def test_steal_shared_node_purges_all_old_same_domain_clusters(self):
        """
        Test khi một cụm mới chôm (steal) một Shared Node đang thuộc nhiều cụm cùng domain:
        Toàn bộ các cụm cũ cùng domain đều phải được dọn sạch link 2 chiều, không để lại ghost links.
        """
        pool = [
            {"id": "usr_f1", "domain": "user", "role": "focused", "cluster_id": "usr_f1", "feature_indices": [1, 2, 90, 91]},
            {"id": "usr_f2", "domain": "user", "role": "focused", "cluster_id": "usr_f2", "feature_indices": [1, 2, 80, 81]},
            {"id": "usr_f3", "domain": "user", "role": "focused", "cluster_id": "usr_f3", "feature_indices": [1, 2, 3, 4]},
            {"id": "usr_s", "domain": "user", "role": "branch", "feature_indices": [1, 2, 3, 4]},
        ]
        self.taker.link("usr_f1", focused_id="usr_f1", candidate_pool=pool)
        self.taker.link("usr_f2", focused_id="usr_f2", candidate_pool=pool, shared_margin=0.2)
        self.taker.link("usr_f3", focused_id="usr_f3", candidate_pool=pool, steal_margin=0.1)

        f1 = next(n for n in pool if n["id"] == "usr_f1")
        f2 = next(n for n in pool if n["id"] == "usr_f2")
        f3 = next(n for n in pool if n["id"] == "usr_f3")
        s = next(n for n in pool if n["id"] == "usr_s")

        self.assertNotIn("usr_s", f1.get("links", []))
        self.assertNotIn("usr_s", f2.get("links", []))
        self.assertIn("usr_s", f3.get("links", []))
        self.assertEqual(s["cluster_id"], "usr_f3")
        self.assertEqual(s["links"], ["usr_f3"])

    def test_shared_node_compartment_block_isolation(self):
        """
        Test một Shared Node bị đầy khoang ở cụm A (đạt max_links_per_node) vẫn còn nguyên
        khả năng kết nối ở khoang của cụm B mà không bị chặn oan bởi is_block.
        """
        pool = [
            {"id": "usr_f1", "domain": "user", "role": "focused", "cluster_id": "usr_f1", "feature_indices": [1, 2, 3]},
            {"id": "usr_f2", "domain": "user", "role": "focused", "cluster_id": "usr_f2", "feature_indices": [1, 2, 3]},
            {"id": "usr_shared", "domain": "user", "role": "branch", "feature_indices": [1, 2]},
        ]
        # Với max_links_per_node=1, sau khi usr_f1 link usr_shared, khoang usr_f1 của usr_shared đã đầy (1/1)
        self.taker.link("usr_f1", focused_id="usr_f1", candidate_pool=pool, max_links_per_node=1)
        # Nhưng usr_f2 (khác cụm) vẫn phải mượn được usr_shared vào khoang usr_f2 của riêng nó!
        linked_f2 = self.taker.link("usr_f2", focused_id="usr_f2", candidate_pool=pool, max_links_per_node=1, shared_margin=0.2)
        self.assertIn("usr_shared", linked_f2)

    def test_anti_dilution_branch_overlap_requirement(self):
        """
        Test chống loãng cụm ở tầng nhánh:
        Một Branch F1 chỉ được liên kết xuống ứng viên F2 nếu F2 có overlap >= min_overlap_ratio
        với chính Branch F1 đó (không chỉ dựa vào overlap với Focused F0).
        """
        pool = [
            {"id": "F0", "domain": "user", "role": "focused", "feature_indices": [1, 2, 3, 4]},
            {"id": "B_left", "domain": "user", "role": "branch", "cluster_id": "F0", "feature_indices": [1, 2]},
            {"id": "C_right_only", "domain": "user", "role": "branch", "feature_indices": [3, 4]},
        ]
        # B_left có [1, 2], C_right_only có [3, 4] -> overlap với F0 là 100%, nhưng overlap với B_left là 0%!
        linked = self.taker.link("B_left", focused_id="F0", candidate_pool=pool)
        self.assertNotIn("C_right_only", linked, "Branch không được phép nối vào ứng viên có 0% overlap với chính mình!")


if __name__ == "__main__":
    unittest.main()


