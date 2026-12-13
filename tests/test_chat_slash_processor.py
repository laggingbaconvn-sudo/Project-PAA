# -*- coding: utf-8 -*-
"""Tests for the isolated Chat Slash Command Processor (Tier 2/3/4 + Tier 1 CLI & Server)."""

import ast
from datetime import datetime
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from io import StringIO
from unittest.mock import patch
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tier1_orchestrators import cli_orchestrator
from tier1_orchestrators import server_orchestrator as server
from tier2_domain_logic.chat import (
    ArgSpec,
    CallerRole,
    ChatSlashEngine,
    CommandContext,
    CommandNode,
    CommandResult,
    PrivilegeGate,
    SudoSession,
    parse_command_line,
)
from tier3_libraries.security_utils import resolve_safe_subpath


FIXED_EPOCH = datetime(2026, 11, 13, 15, 30, 45).timestamp()


class _FakeClock:
    def now(self):
        return FIXED_EPOCH

    def short_time(self):
        return "15:30"

    def temporal_line(self):
        return "Current time: 2026-11-13 15:30"


class TestSlashLexerAndParser(unittest.TestCase):
    def setUp(self):
        self.engine = ChatSlashEngine(clock_provider=lambda: FIXED_EPOCH)

    def tearDown(self):
        self.engine.shutdown()

    def test_registered_root_commands_are_file_and_time(self):
        self.assertEqual(self.engine.tree.list_roots(), ["file", "time"])

    def test_time_default_and_year_formats(self):
        rep1 = self.engine.execute_line("/time")
        self.assertTrue(rep1.ok)
        self.assertEqual(rep1.format_output(), "13 - 11 - 2026")

        rep2 = self.engine.execute_line("/time year")
        self.assertTrue(rep2.ok)
        self.assertEqual(rep2.format_output(), "13 - 11 - 2026")

        rep3 = self.engine.execute_line("/time {exact = true}")
        self.assertTrue(rep3.ok)
        self.assertEqual(rep3.format_output(), "15:30:45 - 13 - 11 - 2026")

        rep4 = self.engine.execute_line("/time year {exact}")
        self.assertTrue(rep4.ok)
        self.assertEqual(rep4.format_output(), "15:30:45 - 13 - 11 - 2026")

    def test_semicolon_closes_command_and_preserves_trailing_text(self):
        rep = self.engine.execute_line("/time ; Còn khá sớm.")
        self.assertTrue(rep.ok)
        self.assertEqual(rep.format_output(), "13 - 11 - 2026")
        self.assertEqual(rep.trailing_text, " Còn khá sớm.")

    def test_missing_semicolon_triggers_unexpected(self):
        rep = self.engine.execute_line("/time Còn khá sớm.")
        self.assertFalse(rep.ok)
        self.assertEqual(rep.results[0].error_code, "UNEXPECTED")

    def test_multi_command_chaining_slash_and_semicolon(self):
        rep_slash = self.engine.execute_line("/time /time {exact = true} ; done")
        self.assertTrue(rep_slash.ok)
        self.assertEqual(len(rep_slash.results), 2)
        self.assertEqual(rep_slash.results[0].output, "13 - 11 - 2026")
        self.assertEqual(rep_slash.results[1].output, "15:30:45 - 13 - 11 - 2026")
        self.assertEqual(rep_slash.trailing_text, " done")

        rep_semi = self.engine.execute_line("/time ; /time year ;")
        self.assertTrue(rep_semi.ok)
        self.assertEqual(len(rep_semi.results), 2)

    def test_settings_braces_must_stay_at_end(self):
        res_mid = parse_command_line("/time {exact = true} year")
        self.assertFalse(res_mid.ok)
        self.assertEqual(res_mid.error.code, "UNEXPECTED")

        rep_semi_in_braces = self.engine.execute_line("/time {exact = true ;}")
        self.assertTrue(rep_semi_in_braces.ok)
        self.assertEqual(rep_semi_in_braces.format_output(), "15:30:45 - 13 - 11 - 2026")

    def test_syntax_errors_unclosed_and_empty(self):
        self.assertEqual(parse_command_line("/").error.code, "EMPTY_COMMAND")
        self.assertEqual(parse_command_line("/time {exact = true").error.code, "UNCLOSED_BRACE")
        self.assertEqual(parse_command_line('/time "unclosed').error.code, "UNCLOSED_QUOTE")

    def test_clockset_timer_and_not_enough(self):
        missing = self.engine.execute_line("/time clockset")
        self.assertFalse(missing.ok)
        self.assertEqual(missing.results[0].error_code, "NOT_ENOUGH")

        bad_dur = self.engine.execute_line("/time clockset nope")
        self.assertFalse(bad_dur.ok)
        self.assertEqual(bad_dur.results[0].error_code, "UNEXPECTED")

        ok_timer = self.engine.execute_line("/time clockset 10m")
        self.assertTrue(ok_timer.ok)
        self.assertEqual(ok_timer.format_output(), "Timer set - 10m")
        self.assertEqual(len(self.engine.timer_manager.list_active()), 1)

        exact_timer = self.engine.execute_line("/time clockset 30s {exact = true}")
        self.assertTrue(exact_timer.ok)
        self.assertIn("Timer set - 30s", exact_timer.format_output())
        self.assertIn("13 - 11 - 2026", exact_timer.format_output())

    def test_unknown_root_and_unknown_subcommand(self):
        for unknown in ("/create file", "/exe calc", "/sudo", "/time invalid"):
            rep = self.engine.execute_line(unknown)
            self.assertFalse(rep.ok, f"Expected failure for {unknown}")
            self.assertEqual(rep.results[0].error_code, "UNEXPECTED")

    def test_folder_node_without_default_handler_returns_not_enough(self):
        parent = CommandNode(name="demo", handler=None)
        parent.add_child(CommandNode(name="leaf", handler=lambda ctx: CommandResult(ok=True, command="demo", output="ok")))
        self.engine.register_external_command(parent)

        rep_incomplete = self.engine.execute_line("/demo")
        self.assertFalse(rep_incomplete.ok)
        self.assertEqual(rep_incomplete.results[0].error_code, "NOT_ENOUGH")

        rep_leaf = self.engine.execute_line("/demo leaf")
        self.assertTrue(rep_leaf.ok)
        self.assertEqual(rep_leaf.format_output(), "ok")

    def test_fenced_code_blocks_and_import_temp_are_ignored(self):
        ai_text = (
            "Here is documentation:\n"
            "```bash\n"
            "/time\n"
            "```\n"
            "[/IMPORT_TEMP/]\n"
            "/time clockset 5m\n"
            "[/END/]\n"
            "Midline /time is ignored.\n"
        )
        report = self.engine.process_model_output(ai_text)
        self.assertFalse(report.has_next)
        self.assertFalse(report.has_commands)
        self.assertEqual(self.engine.timer_manager.list_active(), [])


class TestSecurityAndIsolation(unittest.TestCase):
    def test_role_and_sudo_session_isolation(self):
        session = SudoSession(ttl_seconds=60.0)
        ok_llm, _ = session.escalate("LLM", verified=True, now=100.0)
        self.assertFalse(ok_llm)
        self.assertFalse(session.is_active(now=100.0))

        ok_tty, _ = session.escalate("TTY", verified=True, now=100.0)
        self.assertTrue(ok_tty)
        self.assertTrue(session.is_active(now=150.0))
        self.assertFalse(session.is_active(now=161.0))

        with tempfile.TemporaryDirectory() as tmp:
            gate = PrivilegeGate(sandbox_root=tmp, sudo_session=session)
            allowed_ai, _, _ = gate.authorize(CallerRole.AGENT_AI, frozenset({CallerRole.USER}), source="LLM", use_sudo=True)
            self.assertFalse(allowed_ai)

            ok_path, resolved = gate.validate_sandbox_path("notes/test.txt")
            self.assertTrue(ok_path)
            self.assertTrue(resolved.startswith(os.path.realpath(tmp)))

            bad_path, _ = gate.validate_sandbox_path("../../Windows/System32/cmd.exe")
            self.assertFalse(bad_path)
            with self.assertRaises(ValueError):
                resolve_safe_subpath(tmp, "../escape.txt")

    def test_chat_module_has_zero_cross_domain_imports(self):
        chat_dir = os.path.join(ROOT, "tier2_domain_logic", "chat")
        forbidden_prefixes = (
            "tier1_orchestrators",
            "tier2_domain_logic.memory",
            "tier2_domain_logic.linking",
            "tier2_domain_logic.engines",
            "core.outputs",
            "core.memory",
        )
        for fname in os.listdir(chat_dir):
            if not fname.endswith(".py"):
                continue
            fpath = os.path.join(chat_dir, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=fpath)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(
                            alias.name.startswith(forbidden_prefixes),
                            f"Forbidden import {alias.name} in {fname}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(
                        node.module.startswith(forbidden_prefixes),
                        f"Forbidden import {node.module} in {fname}",
                    )


class TestNextDirectiveAndPromptOutput(unittest.TestCase):
    def setUp(self):
        self.engine = ChatSlashEngine(clock_provider=lambda: FIXED_EPOCH)

    def tearDown(self):
        self.engine.shutdown()

    def test_next_directive_execution_and_feedback_format(self):
        raw = '[/NEXT/]["Tell user current date"]\n/time'
        report = self.engine.process_model_output(raw, role=CallerRole.AGENT_AI, source="LLM")
        self.assertTrue(report.has_next)
        self.assertEqual(report.next_question, "Tell user current date")
        self.assertEqual(report.display_text, "/time")
        self.assertEqual(report.feedback_text, "13 - 11 - 2026\nTell user current date")

    def test_output_without_next_defaults_false(self):
        report = self.engine.process_model_output("Normal chat reply")
        self.assertFalse(report.has_next)
        self.assertEqual(report.display_text, "Normal chat reply")

    def test_protocol_prompt_loaded(self):
        block = self.engine.compose_system_block()
        self.assertIn("CHAT COMMAND INTERFACE", block)
        self.assertIn("/time", block)


class TestCliAndServerIntegration(unittest.TestCase):
    def setUp(self):
        self._tmp_chats = tempfile.TemporaryDirectory()
        self._orig_chats_dir = server.CHATS_DIR
        self._orig_engine = server.ENGINE
        self._orig_clock = server.CLOCK
        self._orig_history = list(server.STATE["history"])
        self._orig_turn = server.STATE["turn"]
        self._orig_session_id = server.STATE.get("session_id")
        self._orig_session_name = server.STATE.get("session_name")
        self._orig_session_name_source = server.STATE.get("session_name_source")
        self._orig_private = server.STATE.get("private", False)
        server.CHATS_DIR = self._tmp_chats.name
        server.STATE["private"] = False
        server.STATE["session_id"] = "test_slash_session"
        server.STATE["session_name"] = None
        server.STATE["session_name_source"] = None

    def tearDown(self):
        server.CHATS_DIR = self._orig_chats_dir
        server.ENGINE = self._orig_engine
        server.CLOCK = self._orig_clock
        server.STATE["history"] = self._orig_history
        server.STATE["turn"] = self._orig_turn
        server.STATE["session_id"] = self._orig_session_id
        server.STATE["session_name"] = self._orig_session_name
        server.STATE["session_name_source"] = self._orig_session_name_source
        server.STATE["private"] = self._orig_private
        server.CHAT_ENGINE.shutdown()
        self._tmp_chats.cleanup()

    def test_cli_main_slash_and_cmd_dispatch(self):
        buf = StringIO()
        with patch("sys.stdout", buf):
            cli_orchestrator.main(["/time"])
            cli_orchestrator.main(["cmd", "/time year"])
        lines = [ln.strip() for ln in buf.getvalue().splitlines() if ln.strip()]
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[0], r"^\d{2} - \d{2} - \d{4}$")
        self.assertRegex(lines[1], r"^\d{2} - \d{2} - \d{4}$")

    def test_cli_terminal_repl_handles_commands_and_non_slash_cleanly(self):
        inputs = iter(["", "not a slash cmd", "/time", "exit"])
        buf = StringIO()
        with patch("sys.stdout", buf):
            rc = cli_orchestrator.cmd_terminal(input_fn=lambda _prompt: next(inputs))
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("Command FAILED", out)
        self.assertRegex(out, r"\d{2} - \d{2} - \d{4}")

    def test_build_system_prompt_contains_slash_interface(self):
        prompt = server.build_system_prompt()
        self.assertIn("CHAT COMMAND INTERFACE", prompt)
        self.assertIn("[/NEXT/]", prompt)

    def test_do_chat_direct_user_slash_works_in_standby_and_normal_chat_keeps_standby(self):
        server.ENGINE = None
        res_slash = server.do_chat("/time")
        self.assertTrue(res_slash["parse_ok"])
        self.assertRegex(res_slash["reply"], r"^\d{2} - \d{2} - \d{4}$")

        res_plain = server.do_chat("Hello")
        self.assertTrue(res_plain.get("standby"))

    def test_do_chat_autonomous_next_loop(self):
        seen_calls = []

        class FakeEngine:
            def chat(self, messages, **_kwargs):
                seen_calls.append(messages)
                if len(seen_calls) == 1:
                    return json.dumps({
                        "user_response": '[/NEXT/]["Now answer user nicely"]\n/time',
                    })
                return json.dumps({
                    "user_response": "Today is 13 - 11 - 2026!",
                })

        server.ENGINE = FakeEngine()
        server.CLOCK = _FakeClock()
        with patch.object(server, "tdai_recall", return_value=[]), \
             patch.object(server, "tdai_capture"), \
             patch.object(server, "memory_process_frontdoor"), \
             patch.object(server, "save_chat_session"), \
             patch.object(server, "maybe_autoname"):
            res = server.do_chat("Run slash check")

        self.assertEqual(len(seen_calls), 2)
        self.assertEqual(seen_calls[1][-1]["role"], "system")
        self.assertEqual(seen_calls[1][-1]["content"], "13 - 11 - 2026\nNow answer user nicely")
        self.assertEqual(res["reply"], "Today is 13 - 11 - 2026!")

    def test_stream_chat_suppresses_next_directive_and_streams_final_turn(self):
        class FakeStreamEngine:
            def __init__(self):
                self.calls = 0

            def chat_stream(self, _messages, **_kwargs):
                self.calls += 1
                if self.calls == 1:
                    payload = json.dumps({
                        "user_response": '[/NEXT/]["Respond cleanly"]\n/time',
                    })
                else:
                    payload = json.dumps({
                        "user_response": "Current date: 13 - 11 - 2026.",
                    })
                for i in range(0, len(payload), 6):
                    yield payload[i : i + 6]

        events = []
        server.ENGINE = FakeStreamEngine()
        server.CLOCK = _FakeClock()
        with patch.object(server, "tdai_recall", return_value=[]), \
             patch.object(server, "tdai_capture"), \
             patch.object(server, "memory_process_frontdoor"), \
             patch.object(server, "save_chat_session"), \
             patch.object(server, "maybe_autoname"):
            server.stream_chat("Check calendar date", lambda ev: events.append(ev))

        deltas = "".join(ev["text"] for ev in events if ev.get("type") == "delta")
        done_ev = [ev for ev in events if ev.get("type") == "done"][-1]
        self.assertNotIn("[/NEXT/]", deltas)
        self.assertEqual(deltas, "Current date: 13 - 11 - 2026.")
        self.assertEqual(done_ev["reply"], "Current date: 13 - 11 - 2026.")

    def test_http_api_chat_slash_endpoint(self):
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            req_ok = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chat/slash",
                data=json.dumps({"command": "/time year"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_ok, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                body_ok = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(body_ok["ok"])
                self.assertRegex(body_ok["output"], r"^\d{2} - \d{2} - \d{4}$")

            req_bad = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chat/slash",
                data=json.dumps({"command": "/unknown"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req_bad, timeout=5)
            self.assertEqual(ctx.exception.code, 400)
            body_bad = json.loads(ctx.exception.read().decode("utf-8"))
            self.assertFalse(body_bad["ok"])
            self.assertEqual(body_bad["results"][0]["error_code"], "UNEXPECTED")
        finally:
            httpd.shutdown()
            httpd.server_close()


class TestFileStagingCommands(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.sandbox = os.path.join(self._tmp.name, "workspace")
        self.target_dir = os.path.join(self._tmp.name, "external_project")
        os.makedirs(self.sandbox, exist_ok=True)
        self.engine = ChatSlashEngine(
            clock_provider=lambda: FIXED_EPOCH,
            sandbox_dir=self.sandbox,
        )

    def tearDown(self):
        self.engine.shutdown()
        self._tmp.cleanup()

    def test_file_temp_and_push_creates_new_file_with_code_block(self):
        dest = os.path.join(self.target_dir, "nested", "hello.py").replace("\\", "/")
        script = (
            "/file temp ;\n"
            "```python\n"
            "def greet():\n"
            "    return 'hello /world;'\n"
            "```\n"
            f"/file push {dest} ;"
        )
        rep = self.engine.process_model_output(script)
        self.assertEqual(len(rep.executed_results), 2)
        self.assertTrue(all(r.ok for r in rep.executed_results))
        self.assertTrue(os.path.isfile(dest))
        with open(dest, "r", encoding="utf-8") as f:
            self.assertEqual(f.read(), "def greet():\n    return 'hello /world;'")

    def test_file_temp_and_push_with_raw_lines(self):
        dest = os.path.join(self.target_dir, "notes.txt").replace("\\", "/")
        script = (
            "/file temp\n"
            "Line 1\n"
            "Line 2\n"
            f"/file push {dest}"
        )
        rep = self.engine.execute_line(script)
        self.assertTrue(rep.ok)
        with open(dest, "r", encoding="utf-8") as f:
            self.assertEqual(f.read(), "Line 1\nLine 2")

    def test_file_edit_loads_into_temp_and_replace_updates_target(self):
        dest = os.path.join(self.target_dir, "cfg.json").replace("\\", "/")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "w", encoding="utf-8") as f:
            f.write('{"v": 1}')

        rep_edit = self.engine.execute_line(f"/file edit {dest}")
        self.assertTrue(rep_edit.ok)
        self.assertIn('{"v": 1}', rep_edit.format_output())

        rep_rep = self.engine.process_model_output(
            f"/file replace {dest} ;\n```json\n{{\"v\": 2}}\n```"
        )
        self.assertTrue(rep_rep.executed_results[0].ok)
        with open(dest, "r", encoding="utf-8") as f:
            self.assertEqual(f.read(), '{"v": 2}')

    def test_windows_and_system32_paths_are_blocked(self):
        self.engine.execute_line("/file temp\nunsafe")
        for blocked in (
            "C:/Windows/System32/drivers/etc/hosts",
            "C:\\Windows\\win.ini",
            "D:/backup/System32/test.dll",
        ):
            rep_push = self.engine.execute_line(f'/file push "{blocked}"')
            self.assertFalse(rep_push.ok)
            self.assertEqual(rep_push.results[0].error_code, "PERMISSION_DENIED")

            rep_edit = self.engine.execute_line(f'/file edit "{blocked}"')
            self.assertFalse(rep_edit.ok)
            self.assertEqual(rep_edit.results[0].error_code, "PERMISSION_DENIED")


if __name__ == "__main__":
    unittest.main()
