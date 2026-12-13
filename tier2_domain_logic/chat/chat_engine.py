# -*- coding: utf-8 -*-
"""
tier2_domain_logic/chat/chat_engine.py — Public Domain Facade for Chat Slash Processing (Tier 2)

Orchestrates Lexing/Parsing -> Folder-Tree Resolution -> Privilege Verification -> Execution ->
[/NEXT/] Feedback Assembly while remaining 100% isolated from Memory and Emotion domains.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import time
from typing import Any, Callable, Dict, List, Optional

from tier2_domain_logic.chat.prompt_composer import PromptComposer
from tier2_domain_logic.chat.slash_handlers import ClockTimerManager, register_builtin_commands
from tier2_domain_logic.chat.slash_parser import ParseError, ParsedCommand, extract_command_lines, parse_command_line
from tier2_domain_logic.chat.slash_security import CallerRole, PrivilegeGate, SudoSession
from tier2_domain_logic.chat.slash_tree import CommandContext, CommandNode, CommandResult, SlashCommandTree
from tier3_libraries.logging_utils import get_logger


logger = get_logger("chat_slash")
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_SANDBOX_DIR = os.path.join(ROOT_DIR, "tier4_storage", "workspace")


@dataclass(frozen=True)
class LineExecutionReport:
    """Result of executing one slash command line (may hold multiple chained commands)."""

    ok: bool
    results: List[CommandResult] = field(default_factory=list)
    trailing_text: str = ""
    parse_error: Optional[ParseError] = None

    def format_output(self) -> str:
        if self.parse_error is not None and not self.results:
            return f"Command FAILED [{self.parse_error.code}]: {self.parse_error.message}"
        lines = [r.format_for_ai() for r in self.results]
        return "\n".join(lines)


@dataclass(frozen=True)
class OutputProcessReport:
    """Complete result of inspecting an AI model response for slash commands and [/NEXT/]."""

    has_next: bool
    next_question: str
    display_text: str
    executed_results: List[CommandResult] = field(default_factory=list)
    feedback_text: str = ""

    @property
    def has_commands(self) -> bool:
        return len(self.executed_results) > 0


class ChatSlashEngine:
    """Self-contained Chat Slash Command & Prompt Interaction Engine."""

    def __init__(
        self,
        clock_provider: Optional[Callable[[], float]] = None,
        protocol_path: Optional[str] = None,
        sandbox_dir: Optional[str] = None,
        on_timer_fired: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self._clock_provider = clock_provider or time.time
        self.sandbox_dir = sandbox_dir or DEFAULT_SANDBOX_DIR
        self.tree = SlashCommandTree()
        self.sudo_session = SudoSession()
        self.privilege_gate = PrivilegeGate(
            sandbox_root=self.sandbox_dir,
            sudo_session=self.sudo_session,
        )
        self.prompt_composer = PromptComposer(protocol_path=protocol_path)
        self.timer_manager: ClockTimerManager = register_builtin_commands(
            self.tree,
            on_timer_fired=on_timer_fired,
        )

    def compose_system_block(self) -> str:
        return self.prompt_composer.compose_system_block()

    def register_external_command(self, node: CommandNode) -> CommandNode:
        """Allow Tier 1 to bind external domain commands via Dependency Inversion."""
        return self.tree.register_root(node)

    def _execute_parsed(
        self,
        parsed: ParsedCommand,
        role: CallerRole,
        source: str,
        payload: Optional[str] = None,
    ) -> CommandResult:
        resolved = self.tree.resolve(parsed)
        if not resolved.ok or resolved.node is None:
            err = resolved.error
            return CommandResult(
                ok=False,
                command=parsed.root,
                error_code=err.code if err else "UNEXPECTED",
                error_message=err.message if err else "Invalid command.",
            )

        allowed, effective_role, deny_reason = self.privilege_gate.authorize(
            role=role,
            allowed_roles=resolved.node.allowed_roles,
            source=source,
            use_sudo=False,
        )
        if not allowed:
            return CommandResult(
                ok=False,
                command=parsed.root,
                error_code="PERMISSION_DENIED",
                error_message=deny_reason,
            )

        ctx = CommandContext(
            parsed=parsed,
            path=resolved.path,
            bound_args=resolved.bound_args,
            settings=resolved.settings,
            role=effective_role,
            source=source,
            clock_provider=self._clock_provider,
            payload=payload,
            sandbox_dir=self.sandbox_dir,
        )
        try:
            return resolved.node.handler(ctx)
        except Exception as exc:
            logger.exception("Unhandled error executing '/%s'", resolved.path)
            return CommandResult(
                ok=False,
                command=parsed.root,
                error_code="EXECUTION_ERROR",
                error_message=str(exc),
            )

    @staticmethod
    def _needs_multiline_payload(parsed: ParsedCommand) -> bool:
        if parsed.root != "file" or not parsed.tokens:
            return False
        sub = parsed.tokens[0].lower()
        return sub in ("temp", "replace")

    @staticmethod
    def _extract_attached_payload(
        lines: List[str],
        cmd_line_no: int,
        next_cmd_line_no: Optional[int],
    ) -> Optional[str]:
        """
        Extract body between a `/file temp` or `/file replace` command line and the
        next executable command line (or EOF). Supports fenced ```...``` blocks,
        [/IMPORT_TEMP/]...[/END/] blocks, or raw lines directly below the command.
        """
        start_idx = cmd_line_no  # 1-based line_no -> slice starts at index cmd_line_no
        end_idx = (next_cmd_line_no - 1) if next_cmd_line_no is not None else len(lines)
        if start_idx >= end_idx:
            return None
        segment = "".join(lines[start_idx:end_idx])
        if not segment.strip():
            return None

        # 1. Check [/IMPORT_TEMP/]...[/END/]
        open_tag, close_tag = "[/IMPORT_TEMP/]", "[/END/]"
        i_open = segment.find(open_tag)
        if i_open != -1:
            i_close = segment.find(close_tag, i_open + len(open_tag))
            body = segment[i_open + len(open_tag): i_close if i_close != -1 else len(segment)]
            return body.strip("\r\n")

        # 2. Check fenced ```...``` block
        seg_lines = segment.splitlines()
        first_non_empty = next((i for i, l in enumerate(seg_lines) if l.strip()), None)
        if first_non_empty is not None and seg_lines[first_non_empty].strip().startswith("```"):
            end_fence = None
            for j in range(first_non_empty + 1, len(seg_lines)):
                if seg_lines[j].strip().startswith("```"):
                    end_fence = j
                    break
            if end_fence is not None:
                return "\n".join(seg_lines[first_non_empty + 1 : end_fence])
            return "\n".join(seg_lines[first_non_empty + 1 :])

        # 3. Raw lines directly under `/file temp` or `/file replace`
        return segment.rstrip("\r\n")

    def execute_line(
        self,
        line: str,
        role: CallerRole = CallerRole.USER,
        source: str = "TTY",
    ) -> LineExecutionReport:
        """Parse and execute one command line or a multi-line slash script (e.g. /file temp + /file push)."""
        if "\n" in (line or ""):
            report = self.process_model_output(line, role=role, source=source)
            if report.executed_results:
                all_ok = all(r.ok for r in report.executed_results)
                return LineExecutionReport(ok=all_ok, results=report.executed_results)

        parsed_res = parse_command_line(line)
        if not parsed_res.ok:
            return LineExecutionReport(
                ok=False,
                results=[],
                parse_error=parsed_res.error,
            )

        results: List[CommandResult] = []
        all_ok = True
        for cmd in parsed_res.commands:
            res = self._execute_parsed(cmd, role=role, source=source)
            results.append(res)
            if not res.ok:
                all_ok = False
        return LineExecutionReport(
            ok=all_ok,
            results=results,
            trailing_text=parsed_res.trailing_text,
        )

    def process_model_output(
        self,
        raw_output: str,
        role: CallerRole = CallerRole.AGENT_AI,
        source: str = "LLM",
    ) -> OutputProcessReport:
        """Inspect AI output: extract leading [/NEXT/], run valid slash lines and attached /file payloads."""
        has_next, next_question, clean_output = self.prompt_composer.extract_next_directive(raw_output)
        cmd_lines = extract_command_lines(clean_output, require_line_start=True)
        all_lines = clean_output.splitlines(keepends=True)

        executed_results: List[CommandResult] = []
        for idx, (line_no, raw_line) in enumerate(cmd_lines):
            parsed_res = parse_command_line(raw_line, line_no=line_no)
            if not parsed_res.ok and parsed_res.error is not None:
                # Surface syntax failure explicitly so the AI can self-correct on next turn.
                first_word = raw_line.lstrip(" \t/").split(None, 1)[0].rstrip(";") if raw_line.lstrip(" \t/") else "command"
                executed_results.append(
                    CommandResult(
                        ok=False,
                        command=first_word,
                        error_code=parsed_res.error.code,
                        error_message=parsed_res.error.message,
                    )
                )
                continue

            next_cmd_line_no = cmd_lines[idx + 1][0] if idx + 1 < len(cmd_lines) else None
            for cmd_i, cmd in enumerate(parsed_res.commands):
                payload = None
                if cmd_i == len(parsed_res.commands) - 1 and self._needs_multiline_payload(cmd):
                    payload = self._extract_attached_payload(all_lines, line_no, next_cmd_line_no)
                executed_results.append(self._execute_parsed(cmd, role=role, source=source, payload=payload))

        feedback = ""
        if has_next or executed_results:
            feedback = self.prompt_composer.format_execution_feedback(
                executed_results,
                next_question=next_question if has_next else "",
            )

        return OutputProcessReport(
            has_next=has_next,
            next_question=next_question,
            display_text=clean_output,
            executed_results=executed_results,
            feedback_text=feedback,
        )

    def shutdown(self) -> None:
        self.timer_manager.cancel_all()
