# -*- coding: utf-8 -*-
import json
import os
import sys
import threading
import time
import urllib.request
import urllib.parse
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from server import Handler, ThreadingHTTPServer, free_port
from core import outputs


class TestServerPersonalityEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = free_port()
        cls.server = ThreadingHTTPServer(("127.0.0.1", cls.port), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        time.sleep(0.1)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_get_personalities(self):
        req = urllib.request.Request(f"{self.base_url}/api/personalities")
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertIn("personalities", data)
            self.assertGreaterEqual(len(data["personalities"]), 1)

    def test_get_personality_details(self):
        active = outputs.get_active()
        encoded = urllib.parse.quote(active)
        req = urllib.request.Request(f"{self.base_url}/api/personality/details?name={encoded}")
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["name"], active)
            self.assertIn("description", data)
            self.assertNotIn("gains", data)
            self.assertNotIn("bias", data)
            self.assertNotIn("alpha", data)

    def test_get_personality_presets(self):
        req = urllib.request.Request(f"{self.base_url}/api/personality/presets")
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertIn("presets", data)
            self.assertIn("Mommy Vibe", data["presets"])
            self.assertIn("description", data["presets"]["Mommy Vibe"])

    def test_save_and_delete_personality(self):
        temp_name = "__API_Test_Persona__"
        payload = json.dumps({
            "name": temp_name,
            "description": "API Test Persona Description",
            "activate": False,
        }).encode("utf-8")

        # 1. Save
        req = urllib.request.Request(
            f"{self.base_url}/api/personality/save",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(data.get("ok"))
            self.assertEqual(data["details"]["name"], temp_name)

        # 2. Delete
        del_payload = json.dumps({"name": temp_name}).encode("utf-8")
        del_req = urllib.request.Request(
            f"{self.base_url}/api/personality/delete",
            data=del_payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(del_req) as resp:
            self.assertEqual(resp.status, 200)
            del_data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(del_data.get("ok"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
