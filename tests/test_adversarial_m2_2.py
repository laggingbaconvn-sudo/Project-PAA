# -*- coding: utf-8 -*-
"""
tests/test_adversarial_m2_2.py — Adversarial Stress Tests for Milestone 2:
1. io_utils.atomic_write_json:
   - Concurrent multithreaded and multiprocess writes
   - Rapid sequential overwrites & temp file cleanup
   - Complex multilingual unicode characters (Vietnamese, CJK, Emoji, RTL, math symbols)
   - Deeply nested and massive dictionaries
   - Unserializable payload error handling & temp file cleanup
   - Nested non-existent parent directory auto-creation
2. Compatibility Shims (MemoryModule, LinkingEngine, core):
   - Attribute mutation synchronization
   - unittest.mock.patch and unittest.mock.patch.object compatibility
   - core.tts piper synthesizer shim wrapper
3. Root Delegators (server.py, cli.py):
   - CLI argument forwarding (status, --help, unknown commands)
   - server.py symbol re-export integrity
"""

import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from tier3_libraries import io_utils


class TestAdversarialAtomicIO(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="ppa_test_io_")

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_rapid_sequential_overwrites(self):
        """Perform 150 rapid sequential writes to the same file; verify final payload & no temp file leaks."""
        filepath = os.path.join(self.test_dir, "sequential_test.json")
        for i in range(150):
            data = {"iteration": i, "payload": f"data_{i}"}
            io_utils.atomic_write_json(filepath, data)

        # Read back and verify final write
        result = io_utils.safe_read_json(filepath)
        self.assertEqual(result, {"iteration": 149, "payload": "data_149"})

        # Verify no orphan temporary files exist
        orphan_tmps = [f for f in os.listdir(self.test_dir) if f.startswith(".tmp_")]
        self.assertEqual(orphan_tmps, [], f"Found orphaned temp files: {orphan_tmps}")

    def test_multithreaded_concurrent_writes(self):
        """Simulate 12 threads aggressively writing concurrent updates to a single file."""
        filepath = os.path.join(self.test_dir, "concurrent_threads.json")
        num_threads = 12
        writes_per_thread = 15
        errors = []

        def worker(thread_id: int):
            try:
                for i in range(writes_per_thread):
                    data = {
                        "thread_id": thread_id,
                        "iteration": i,
                        "timestamp": time.time(),
                        "content": f"thread_{thread_id}_cycle_{i}_" + "X" * 100,
                    }
                    io_utils.atomic_write_json(filepath, data, max_retries=15, initial_delay=0.01)
                    time.sleep(0.002)
            except Exception as e:
                errors.append((thread_id, e))

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [], f"Thread write errors occurred: {errors}")

        # Ensure final state is valid JSON matching one of the threads' writes
        self.assertTrue(os.path.exists(filepath))
        final_data = io_utils.safe_read_json(filepath)
        self.assertIsNotNone(final_data)
        self.assertIn("thread_id", final_data)
        self.assertIn("content", final_data)
        self.assertTrue(final_data["content"].startswith(f"thread_{final_data['thread_id']}_cycle_"))

        # Verify no temporary files left behind
        orphan_tmps = [f for f in os.listdir(self.test_dir) if f.startswith(".tmp_")]
        self.assertEqual(orphan_tmps, [])

    def test_multiprocess_concurrent_writes(self):
        """Run multiple independent Python processes writing concurrently to one file."""
        filepath = os.path.join(self.test_dir, "concurrent_procs.json")
        code = f"""
import sys, time
sys.path.insert(0, r'{ROOT_DIR}')
from tier3_libraries import io_utils
proc_id = int(sys.argv[1])
for i in range(20):
    payload = {{'proc_id': proc_id, 'iter': i, 'str': 'proc_' + str(proc_id) + '_' * 30}}
    io_utils.atomic_write_json(r'{filepath}', payload, max_retries=20, initial_delay=0.02)
    time.sleep(0.005)
"""
        script_path = os.path.join(self.test_dir, "mp_worker.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(code)

        num_procs = 4
        procs = [
            subprocess.Popen([sys.executable, script_path, str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            for pid in range(num_procs)
        ]

        stderrs = []
        for p in procs:
            _, err = p.communicate(timeout=30)
            if p.returncode != 0:
                stderrs.append(err.decode("utf-8", errors="replace"))

        self.assertEqual(stderrs, [], f"Subprocess errors: {stderrs}")

        final_data = io_utils.safe_read_json(filepath)
        self.assertIsNotNone(final_data)
        self.assertIn("proc_id", final_data)
        self.assertIn("iter", final_data)

    def test_complex_multilingual_unicode_resilience(self):
        """Stress-test Vietnamese diacritics, CJK, Emoji, RTL, math symbols with ensure_ascii True and False."""
        unicode_corpus = {
            "vietnamese": "Tiếng Việt hoàn chỉnh: Nguyễn Du - Đoạn trường tân thanh, học hỏi, trăn trở, bừng sáng, ức chế.",
            "cjk": "人工智能架构 - 深度学习与知识图谱 - コンピュータと深層学習 - 인공지능 신경망",
            "emoji": "🚀 🔥 🤖 🧠 💡 🛡️ ⚡ 💻 🎯 🌐 🧪 💎",
            "math_symbols": "∀x ∈ ℝ, ∃y: y = ∫_0^∞ e^{-x^2} dx = √π / 2, ∑_{i=1}^n x_i ≢ ∅ ∧ λ ∉ ℝ",
            "rtl": "العربية: مرحبًا بك في نظام الذكاء الاصطناعي — עברית: שלום עולם ומערכת זיכרון",
            "special_escapes": "Tabs:\t Newlines:\n Quotes: \" ' Slashes: / \\ Backspace: \b Formfeed: \f",
            "zero_width": "A\u200bB\u200cC\u200dD",
        }

        # 1. Test ensure_ascii = False (UTF-8 direct)
        filepath_utf8 = os.path.join(self.test_dir, "unicode_utf8.json")
        io_utils.atomic_write_json(filepath_utf8, unicode_corpus, ensure_ascii=False)
        read_utf8 = io_utils.safe_read_json(filepath_utf8)
        self.assertEqual(read_utf8, unicode_corpus)

        # 2. Test ensure_ascii = True (Escaped ASCII)
        filepath_ascii = os.path.join(self.test_dir, "unicode_ascii.json")
        io_utils.atomic_write_json(filepath_ascii, unicode_corpus, ensure_ascii=True)
        read_ascii = io_utils.safe_read_json(filepath_ascii)
        self.assertEqual(read_ascii, unicode_corpus)

    def test_deeply_nested_and_massive_dicts(self):
        """Test write and read of deep 120-level nested dicts and 10,000-key wide dictionaries."""
        # Deep 120-level nest
        deep_dict = "leaf_value_42"
        for d in range(120):
            deep_dict = {f"level_{d}": deep_dict}

        filepath_deep = os.path.join(self.test_dir, "deep_nest.json")
        io_utils.atomic_write_json(filepath_deep, deep_dict)
        read_deep = io_utils.safe_read_json(filepath_deep)
        self.assertEqual(read_deep, deep_dict)

        # Wide 10,000-key dictionary
        wide_dict = {f"k_{i}": f"v_{i}" * 10 for i in range(10000)}
        filepath_wide = os.path.join(self.test_dir, "wide_dict.json")
        io_utils.atomic_write_json(filepath_wide, wide_dict)
        read_wide = io_utils.safe_read_json(filepath_wide)
        self.assertEqual(len(read_wide), 10000)
        self.assertEqual(read_wide["k_9999"], "v_9999" * 10)

    def test_unserializable_payload_cleanup(self):
        """Unserializable objects must raise TypeError and must NOT leave leftover temp files."""
        filepath = os.path.join(self.test_dir, "bad_payload.json")
        bad_payload = {"unserializable_set": {1, 2, 3}, "fn": lambda x: x}

        with self.assertRaises((TypeError, Exception)):
            io_utils.atomic_write_json(filepath, bad_payload)

        self.assertFalse(os.path.exists(filepath))
        leftovers = [f for f in os.listdir(self.test_dir) if f.startswith(".tmp_")]
        self.assertEqual(leftovers, [], f"Temp files leaked after serialization error: {leftovers}")

    def test_auto_create_nonexistent_parent_directories(self):
        """atomic_write_json must auto-create deeply nested non-existent directory trees."""
        deep_path = os.path.join(self.test_dir, "sub1", "sub2", "sub3", "sub4", "target.json")
        data = {"status": "created_deep"}
        io_utils.atomic_write_json(deep_path, data)
        self.assertTrue(os.path.exists(deep_path))
        self.assertEqual(io_utils.safe_read_json(deep_path), data)


class TestAdversarialCompatibilityShims(unittest.TestCase):
    def test_attribute_mutation_mirroring_memorymodule(self):
        """Mutating attributes on MemoryModule shim must immediately reflect in tier2_domain_logic underlying module."""
        import MemoryModule.storage as mm_storage
        import tier2_domain_logic.memory.storage
        t2_mod = sys.modules["tier2_domain_logic.memory.storage"]

        # Mutate on shim
        mm_storage.test_adv_attr = 4200
        self.assertEqual(getattr(t2_mod, "test_adv_attr", None), 4200)

        # Clean up
        if hasattr(mm_storage, "test_adv_attr"):
            del mm_storage.test_adv_attr
        if hasattr(t2_mod, "test_adv_attr"):
            del t2_mod.test_adv_attr

    def test_mock_patch_on_memorymodule_retriever(self):
        """unittest.mock.patch on MemoryModule.retriever must affect tier2 retriever and restore cleanly."""
        import MemoryModule.retriever as mm_retriever
        import tier2_domain_logic.memory.retriever
        t2_retriever_mod = sys.modules["tier2_domain_logic.memory.retriever"]

        dummy_mock = MagicMock(return_value={"mocked": True})

        with patch("MemoryModule.retriever.safe_read_json", dummy_mock):
            self.assertIs(mm_retriever.safe_read_json, dummy_mock)
            self.assertIs(t2_retriever_mod.safe_read_json, dummy_mock)
            res = mm_retriever.safe_read_json("fake_path")
            self.assertEqual(res, {"mocked": True})

        # Check restoration
        self.assertIsNot(mm_retriever.safe_read_json, dummy_mock)
        self.assertIsNot(t2_retriever_mod.safe_read_json, dummy_mock)
        self.assertEqual(mm_retriever.safe_read_json.__name__, "safe_read_json")

    def test_mock_patch_on_linkingengine(self):
        """unittest.mock.patch on LinkingEngine.linktaker.LinkTaker.findlink must affect tier2."""
        import LinkingEngine.linktaker as le_linktaker
        import tier2_domain_logic.linking.link_taker as t2_linktaker

        dummy_link = MagicMock(return_value={"link": "mocked"})

        with patch("LinkingEngine.linktaker.LinkTaker.findlink", dummy_link):
            self.assertIs(le_linktaker.LinkTaker.findlink, dummy_link)
            self.assertIs(t2_linktaker.LinkTaker.findlink, dummy_link)
            inst = le_linktaker.LinkTaker()
            self.assertEqual(inst.findlink(), {"link": "mocked"})

        self.assertIsNot(le_linktaker.LinkTaker.findlink, dummy_link)
        self.assertIsNot(t2_linktaker.LinkTaker.findlink, dummy_link)

    def test_mock_patch_on_core_tts(self):
        """unittest.mock.patch on core.tts._get_piper_voice must be intercepted cleanly by shim."""
        import core.tts as core_tts
        import tier2_domain_logic.engines.tts_engine as t2_tts

        dummy_voice = MagicMock()
        with patch("core.tts._get_piper_voice", return_value=dummy_voice):
            self.assertIs(core_tts._get_piper_voice(), dummy_voice)

        self.assertIsNot(core_tts._get_piper_voice, dummy_voice)

    def test_server_shim_attribute_sync(self):
        """server.py shim must dynamically sync mutations to tier1_orchestrators.server_orchestrator."""
        import server
        import tier1_orchestrators.server_orchestrator as so

        server.TEST_SERVER_FLAG = 7777
        self.assertEqual(getattr(so, "TEST_SERVER_FLAG", None), 7777)

        # Test patching on server.py
        dummy_mgr = MagicMock()
        with patch("server.ENGINE_MGR", dummy_mgr):
            self.assertIs(server.ENGINE_MGR, dummy_mgr)
            self.assertIs(so.ENGINE_MGR, dummy_mgr)

        self.assertIsNot(server.ENGINE_MGR, dummy_mgr)
        self.assertIsNot(so.ENGINE_MGR, dummy_mgr)

        if hasattr(server, "TEST_SERVER_FLAG"):
            del server.TEST_SERVER_FLAG
        if hasattr(so, "TEST_SERVER_FLAG"):
            del so.TEST_SERVER_FLAG


class TestAdversarialRootDelegators(unittest.TestCase):
    def test_cli_forwarding_status(self):
        """python cli.py status must exit code 0 and output valid system status banner."""
        cmd = [sys.executable, os.path.join(ROOT_DIR, "cli.py"), "status"]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=ROOT_DIR)
        self.assertEqual(proc.returncode, 0, f"cli.py status failed: {proc.stderr}")
        self.assertIn("PROJECT PAA — System Status", proc.stdout)
        self.assertTrue("ONLINE" in proc.stdout or "OFFLINE" in proc.stdout)

    def test_cli_forwarding_help(self):
        """python cli.py --help must exit code 0 and show usage guide."""
        cmd = [sys.executable, os.path.join(ROOT_DIR, "cli.py"), "--help"]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=ROOT_DIR)
        self.assertEqual(proc.returncode, 0, f"cli.py --help failed: {proc.stderr}")
        self.assertIn("Usage for 'paa':", proc.stdout)
        self.assertIn("paa status", proc.stdout)
        self.assertIn("paa start", proc.stdout)

    def test_cli_forwarding_invalid_command(self):
        """python cli.py invalid_subcommand must gracefully print help with exit code 0."""
        cmd = [sys.executable, os.path.join(ROOT_DIR, "cli.py"), "nonexistent_subcmd"]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=ROOT_DIR)
        self.assertEqual(proc.returncode, 0)
        self.assertIn("Unknown command: 'nonexistent_subcmd'", proc.stdout)
        self.assertIn("Usage for 'paa':", proc.stdout)

    def test_server_py_symbol_exports(self):
        """server.py must export server orchestration symbols."""
        import server
        self.assertTrue(callable(getattr(server, "main", None)))
        self.assertTrue(hasattr(server, "Handler"))
        self.assertTrue(hasattr(server, "ENGINE_MGR"))


if __name__ == "__main__":
    unittest.main()
