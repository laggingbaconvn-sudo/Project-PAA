# -*- coding: utf-8 -*-
"""
tier2_domain_logic/chat — Chat Prompt/Output Interaction & Slash Command Domain (Tier 2)

Strictly isolated from tier2_domain_logic.memory and emotion modules.
"""

from tier2_domain_logic.chat.chat_engine import (
    ChatSlashEngine,
    LineExecutionReport,
    OutputProcessReport,
)
from tier2_domain_logic.chat.prompt_composer import PromptComposer
from tier2_domain_logic.chat.slash_handlers import ClockTimerManager, register_builtin_commands
from tier2_domain_logic.chat.slash_parser import (
    ParseError,
    ParsedCommand,
    ParseResult,
    extract_command_lines,
    parse_command_line,
)
from tier2_domain_logic.chat.slash_security import CallerRole, PrivilegeGate, SudoSession
from tier2_domain_logic.chat.slash_tree import (
    ArgSpec,
    CommandContext,
    CommandNode,
    CommandResult,
    ResolveResult,
    SlashCommandTree,
)

__all__ = [
    "ChatSlashEngine",
    "LineExecutionReport",
    "OutputProcessReport",
    "PromptComposer",
    "ClockTimerManager",
    "register_builtin_commands",
    "ParseError",
    "ParsedCommand",
    "ParseResult",
    "extract_command_lines",
    "parse_command_line",
    "CallerRole",
    "PrivilegeGate",
    "SudoSession",
    "ArgSpec",
    "CommandContext",
    "CommandNode",
    "CommandResult",
    "ResolveResult",
    "SlashCommandTree",
]
