# -*- coding: utf-8 -*-
"""
tier2_domain_logic/chat/prompt_composer.py — Chat Prompt Assembly & Output Feedback (Tier 2)

Handles the two interaction surfaces of the Chat module without touching Memory or Emotion:
1. Loading static slash protocol prompts from Tier 4 (.txt files).
2. Extracting optional leading [/NEXT/]["..."] continuation markers and formatting concise
   N-line execution feedback + self-question tail for the next autonomous model turn.
"""

from __future__ import annotations

import os
import re
from typing import Optional, Sequence, Tuple

from tier2_domain_logic.chat.slash_tree import CommandResult
from tier3_libraries.io_utils import safe_read_text
from tier3_libraries.text_utils import format_prompt_block, sanitize_prompt_text


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_PROTOCOL_FILE = os.path.join(ROOT_DIR, "tier4_storage", "prompts", "chat", "slash_protocol.txt")

# Matches [/NEXT/] or [/NEXT/]["..."] / [/NEXT/]['...'] at the start of model output.
_NEXT_HEAD_RE = re.compile(
    r'^\s*\[/NEXT/\]\s*(?:\[\s*(?:"((?:\\.|[^"\\])*)"|\'((?:\\.|[^\'\\])*)\')\s*\])?[ \t]*',
    re.IGNORECASE,
)


class PromptComposer:
    """Composes chat slash instructions and formats autonomous continuation feedback."""

    def __init__(self, protocol_path: Optional[str] = None):
        self.protocol_path = protocol_path or DEFAULT_PROTOCOL_FILE

    def load_protocol_text(self) -> str:
        """Read passive slash protocol prompt file from Tier 4 storage."""
        raw = safe_read_text(self.protocol_path, default="")
        return sanitize_prompt_text(raw)

    def compose_system_block(self) -> str:
        """Build a clean prompt block teaching active slash grammar and commands."""
        content = self.load_protocol_text()
        if not content:
            return ""
        return format_prompt_block("CHAT COMMAND INTERFACE", content)

    @staticmethod
    def extract_next_directive(raw_output: str) -> Tuple[bool, str, str]:
        """
        Inspect the beginning of LLM output for [/NEXT/]["question"].
        Returns (has_next, next_question, cleaned_output_without_directive).
        """
        if not raw_output:
            return False, "", ""
        m = _NEXT_HEAD_RE.match(raw_output)
        if not m:
            return False, "", raw_output

        raw_q = m.group(1) if m.group(1) is not None else (m.group(2) if m.group(2) is not None else "")
        question = raw_q.replace('\\"', '"').replace("\\'", "'").strip()
        remainder = raw_output[m.end():]
        # Strip a single leading newline immediately after [/NEXT/] if the directive was on its own line.
        if remainder.startswith("\r\n"):
            remainder = remainder[2:]
        elif remainder.startswith("\n"):
            remainder = remainder[1:]
        return True, question, remainder

    @staticmethod
    def format_execution_feedback(
        results: Sequence[CommandResult],
        next_question: str = "",
    ) -> str:
        """
        Format continuation payload:
        Lines 1..N -> One concise status/result line per executed command.
        Final line -> LLM's self-assigned follow-up question (if any).
        """
        lines = [res.format_for_ai() for res in results]
        if next_question:
            lines.append(next_question)
        return "\n".join(lines)
