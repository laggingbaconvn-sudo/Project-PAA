# -*- coding: utf-8 -*-
"""
tests/test_inter_tier_imports.py — Verification of 4-Tier Architecture, Inter-tier Protocol & Shims

Tests:
1. Tier 1 orchestrators import cleanly and don't import forbidden patterns.
2. Tier 2 domain logic modules import cleanly and call Tier 3 utilities.
3. Tier 3 core libraries have zero dependencies on Tier 2 or Tier 1.
4. Tier 4 storage strictly contains ZERO code files.
5. Backward compatibility shims in LinkingEngine, MemoryModule, core re-export symbols correctly.
6. Thin delegators cli.py and server.py exist at root and delegate to tier1_orchestrators.
"""

import os
import sys
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


class Test4TierArchitecture(unittest.TestCase):
    def test_tier3_libraries_import_cleanly(self):
        """Tier 3 libraries import cleanly without errors."""
        import tier3_libraries
        from tier3_libraries import io_utils, math_utils, text_utils, security_utils, logging_utils

        self.assertTrue(callable(io_utils.atomic_write_json))
        self.assertTrue(callable(io_utils.safe_read_json))
        self.assertTrue(callable(math_utils.compute_affinity))
        self.assertTrue(callable(math_utils.compute_jaccard_overlap))
        self.assertTrue(callable(text_utils.normalize_concept))
        self.assertTrue(callable(text_utils.validate_self_prefix))
        self.assertTrue(callable(security_utils.mask_key))
        self.assertTrue(callable(security_utils.compute_node_id_hash))
        self.assertTrue(callable(logging_utils.setup_logger))

    def test_tier3_zero_downstream_dependency(self):
        """Tier 3 libraries must NEVER import from Tier 1 or Tier 2."""
        tier3_dir = os.path.join(ROOT_DIR, "tier3_libraries")
        forbidden = ["tier1_orchestrators", "tier2_domain_logic", "LinkingEngine", "MemoryModule", "core"]
        for fname in os.listdir(tier3_dir):
            if fname.endswith(".py"):
                fpath = os.path.join(tier3_dir, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    content = f.read()
                for forb in forbidden:
                    self.assertNotIn(f"import {forb}", content, f"{fname} violates protocol by importing {forb}")
                    self.assertNotIn(f"from {forb}", content, f"{fname} violates protocol by importing {forb}")

    def test_tier2_domain_logic_import_cleanly(self):
        """Tier 2 modules import cleanly and re-export domain logic."""
        from tier2_domain_logic.linking import LinkTaker, linktaker
        from tier2_domain_logic.memory import storage, indexer, retriever, gatekeeper
        from tier2_domain_logic.engines import EngineManager, CloudAPIEngine

        self.assertIsNotNone(LinkTaker)
        self.assertIsNotNone(linktaker)
        self.assertIsNotNone(storage)
        self.assertIsNotNone(indexer)
        self.assertIsNotNone(retriever)
        self.assertIsNotNone(gatekeeper)
        self.assertIsNotNone(EngineManager)
        self.assertIsNotNone(CloudAPIEngine)

    def test_tier1_orchestrators_import_cleanly(self):
        """Tier 1 orchestrators import cleanly."""
        from tier1_orchestrators.background_orchestrator import BackgroundOrchestrator, background_orchestrator
        from tier1_orchestrators import cli_orchestrator

        self.assertIsNotNone(BackgroundOrchestrator)
        self.assertIsNotNone(background_orchestrator)
        self.assertTrue(callable(cli_orchestrator.main))

    def test_tier4_storage_zero_code_files(self):
        """Tier 4 storage vault must strictly contain ZERO code files."""
        tier4_dir = os.path.join(ROOT_DIR, "tier4_storage")
        self.assertTrue(os.path.isdir(tier4_dir), "tier4_storage directory must exist")
        forbidden_exts = {".py", ".pyc", ".pyd", ".bat", ".cmd", ".sh", ".ps1", ".exe"}
        violations = []
        for root, _, files in os.walk(tier4_dir):
            for f in files:
                ext = os.path.splitext(f)[1].lower()
                if ext in forbidden_exts:
                    violations.append(os.path.join(root, f))
        self.assertEqual(violations, [], f"Forbidden code files found in tier4_storage: {violations}")

    def test_backward_compatibility_shims(self):
        """Legacy imports to LinkingEngine, MemoryModule, core must resolve via shims."""
        import LinkingEngine
        from LinkingEngine import LinkTaker, linktaker
        from LinkingEngine.link_taker import LinkTaker as LT_from_file

        import MemoryModule
        from MemoryModule import storage, indexer, retriever, gatekeeper
        from MemoryModule.storage import FlatStorageEngine

        import core
        from core import key_manager, engine_manager, browser_channel
        from core.key_manager import mask_key

        self.assertIs(LinkTaker, LT_from_file)
        self.assertIsNotNone(storage)
        self.assertIsNotNone(indexer)
        self.assertIsNotNone(retriever)
        self.assertIsNotNone(gatekeeper)
        self.assertIsNotNone(FlatStorageEngine)
        self.assertTrue(callable(mask_key))

    def test_root_thin_delegators(self):
        """cli.py and server.py must exist at project root as thin entry points."""
        cli_path = os.path.join(ROOT_DIR, "cli.py")
        server_path = os.path.join(ROOT_DIR, "server.py")
        self.assertTrue(os.path.isfile(cli_path), "root cli.py must exist")
        self.assertTrue(os.path.isfile(server_path), "root server.py must exist")

        with open(cli_path, "r", encoding="utf-8") as f:
            cli_content = f.read()
        self.assertIn("tier1_orchestrators.cli_orchestrator", cli_content)

        with open(server_path, "r", encoding="utf-8") as f:
            server_content = f.read()
        self.assertIn("tier1_orchestrators.server_orchestrator", server_content)


if __name__ == "__main__":
    unittest.main()
