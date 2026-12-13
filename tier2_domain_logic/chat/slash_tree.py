# -*- coding: utf-8 -*-
"""
tier2_domain_logic/chat/slash_tree.py — Folder-Style Command Trie & Error Classifier (Tier 2)

Implements the hierarchical command directory model:
- Each root command behaves like a directory containing sub-command folders/leaves.
- Descending stops cleanly with two outcomes:
  * Default handler present and required args satisfied -> execute default.
  * Missing required arguments or incomplete folder path -> NOT_ENOUGH error.
- Encountering an unrecognized sub-command or unexpected argument -> UNEXPECTED error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple

from tier2_domain_logic.chat.slash_parser import ParseError, ParsedCommand
from tier2_domain_logic.chat.slash_security import CallerRole, DEFAULT_ALLOWED_ROLES


ArgValidator = Callable[[str], Tuple[bool, str]]


@dataclass(frozen=True)
class ArgSpec:
    """Declarative specification for one positional argument inside a command node."""

    name: str
    required: bool = True
    validator: Optional[ArgValidator] = None
    description: str = ""


@dataclass(frozen=True)
class CommandResult:
    """Concise, uniform execution outcome returned by command handlers."""

    ok: bool
    command: str
    output: str = ""
    error_code: str = ""
    error_message: str = ""
    work_label: str = ""

    def format_for_ai(self) -> str:
        """Render one concise line for LLM continuation feedback (no excess tokens)."""
        if self.ok:
            if self.output:
                return self.output
            label = self.work_label or f"{self.command.capitalize()} WORK!"
            return label
        return f"{self.command.capitalize()} FAILED: {self.error_message}"


@dataclass
class CommandContext:
    """Runtime execution context handed cleanly to leaf/default handlers."""

    parsed: ParsedCommand
    path: str
    bound_args: Dict[str, str]
    settings: Dict[str, Any]
    role: CallerRole
    source: str
    clock_provider: Callable[[], float]
    payload: Optional[str] = None
    sandbox_dir: str = ""


CommandHandler = Callable[[CommandContext], CommandResult]


@dataclass
class CommandNode:
    """A directory or leaf node inside the slash command tree."""

    name: str
    handler: Optional[CommandHandler] = None
    children: Dict[str, "CommandNode"] = field(default_factory=dict)
    args: List[ArgSpec] = field(default_factory=list)
    allowed_flags: Optional[Set[str]] = field(default_factory=set)
    allowed_roles: FrozenSet[CallerRole] = DEFAULT_ALLOWED_ROLES
    description: str = ""

    def add_child(self, child: "CommandNode") -> "CommandNode":
        self.children[child.name.lower()] = child
        return child


@dataclass(frozen=True)
class ResolveResult:
    """Result of resolving a ParsedCommand through SlashCommandTree."""

    ok: bool
    node: Optional[CommandNode] = None
    path: str = ""
    bound_args: Dict[str, str] = field(default_factory=dict)
    settings: Dict[str, Any] = field(default_factory=dict)
    error: Optional[ParseError] = None


class SlashCommandTree:
    """Root folder registry holding all top-level slash commands."""

    def __init__(self) -> None:
        self._roots: Dict[str, CommandNode] = {}

    def register_root(self, node: CommandNode) -> CommandNode:
        self._roots[node.name.lower()] = node
        return node

    def get_root(self, name: str) -> Optional[CommandNode]:
        return self._roots.get((name or "").lower())

    def list_roots(self) -> List[str]:
        return sorted(self._roots.keys())

    def resolve(self, parsed: ParsedCommand) -> ResolveResult:
        """Traverse root -> sub-commands -> positional args -> settings with strict error labels."""
        root_node = self.get_root(parsed.root)
        if root_node is None:
            return ResolveResult(
                ok=False,
                error=ParseError(
                    "UNEXPECTED",
                    f"Unknown command '/{parsed.root}'. Active commands: {self.list_roots()}",
                    parsed.position,
                    parsed.root,
                ),
            )

        current = root_node
        path_parts = [root_node.name.lower()]
        bound_args: Dict[str, str] = {}

        idx = 0
        total = len(parsed.tokens)
        while idx < total:
            tok = parsed.tokens[idx]
            low = tok.lower()
            if low in current.children:
                current = current.children[low]
                path_parts.append(low)
                idx += 1
                continue

            # Once a token stops matching subfolders, treat remaining tokens as positional args.
            remaining = parsed.tokens[idx:]
            cur_path = " ".join(path_parts)
            if not current.args:
                if current.children:
                    valid_subs = ", ".join(sorted(current.children.keys()))
                    return ResolveResult(
                        ok=False,
                        path=cur_path,
                        error=ParseError(
                            "UNEXPECTED",
                            f"Unexpected token '{tok}' in '/{cur_path}'. Valid sub-commands: [{valid_subs}].",
                            parsed.position,
                            tok,
                        ),
                    )
                return ResolveResult(
                    ok=False,
                    path=cur_path,
                    error=ParseError(
                        "UNEXPECTED",
                        f"Unexpected token '{tok}' in '/{cur_path}' (did you forget ';'?).",
                        parsed.position,
                        tok,
                    ),
                )

            if len(remaining) > len(current.args):
                extra = remaining[len(current.args)]
                return ResolveResult(
                    ok=False,
                    path=cur_path,
                    error=ParseError(
                        "UNEXPECTED",
                        f"Unexpected extra argument '{extra}' in '/{cur_path}'.",
                        parsed.position,
                        extra,
                    ),
                )

            for spec, val in zip(current.args, remaining):
                if spec.validator is not None:
                    valid, err_msg = spec.validator(val)
                    if not valid:
                        return ResolveResult(
                            ok=False,
                            path=cur_path,
                            error=ParseError(
                                "UNEXPECTED",
                                err_msg,
                                parsed.position,
                                val,
                            ),
                        )
                bound_args[spec.name] = val
            break

        cur_path = " ".join(path_parts)

        missing_required = [spec.name for spec in current.args if spec.required and spec.name not in bound_args]
        if missing_required:
            return ResolveResult(
                ok=False,
                path=cur_path,
                error=ParseError(
                    "NOT_ENOUGH",
                    f"Not enough arguments for '/{cur_path}'. Missing: {', '.join(missing_required)}.",
                    parsed.position,
                ),
            )

        if current.handler is None:
            valid_subs = ", ".join(sorted(current.children.keys()))
            return ResolveResult(
                ok=False,
                path=cur_path,
                error=ParseError(
                    "NOT_ENOUGH",
                    f"Incomplete command '/{cur_path}'. Choose a sub-command: [{valid_subs}].",
                    parsed.position,
                ),
            )

        if current.allowed_flags is not None:
            for flag_key in parsed.settings:
                if flag_key not in current.allowed_flags:
                    return ResolveResult(
                        ok=False,
                        path=cur_path,
                        error=ParseError(
                            "UNEXPECTED",
                            f"Unexpected advanced setting '{flag_key}' in '/{cur_path}'.",
                            parsed.position,
                            flag_key,
                        ),
                    )

        return ResolveResult(
            ok=True,
            node=current,
            path=cur_path,
            bound_args=bound_args,
            settings=dict(parsed.settings),
        )
