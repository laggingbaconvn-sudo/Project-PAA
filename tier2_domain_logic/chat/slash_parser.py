# -*- coding: utf-8 -*-
"""
tier2_domain_logic/chat/slash_parser.py — Strict PAA Slash Lexer & Grammar Parser (Tier 2)

Implements C++-compatible explicit Try-Expect Result structures so a compiled C++
parser can drop in cleanly later with zero changes to command handlers:
- First command on a line starts at line start with '/' (ignoring fenced ```...``` blocks).
- ';' outside '{...}' ends the command block and returns to ordinary chat prose.
- A second '/' at a token boundary closes the preceding command and opens the next.
- '{...}' advanced settings may only stand at the very end of a command; inside '{...}',
  ';' acts as a setting delimiter rather than a command terminator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from tier3_libraries.text_utils import find_fenced_code_spans


@dataclass(frozen=True)
class ParseError:
    """Explicit error payload modeled after C++ std::expected error objects."""

    code: str  # SYNTAX_ERROR | UNEXPECTED | NOT_ENOUGH | UNCLOSED_BRACE | UNCLOSED_QUOTE | EMPTY_COMMAND
    message: str
    position: int = 0
    token: str = ""


@dataclass(frozen=True)
class ParsedCommand:
    """Structured output of a single parsed slash command (independent of runtime handlers)."""

    raw: str
    root: str
    tokens: List[str] = field(default_factory=list)
    settings: Dict[str, Any] = field(default_factory=dict)
    had_settings_block: bool = False
    line_no: int = 1
    position: int = 0


@dataclass(frozen=True)
class ParseResult:
    """Explicit Result container returning parsed commands or a structured ParseError."""

    ok: bool
    commands: List[ParsedCommand] = field(default_factory=list)
    error: Optional[ParseError] = None
    trailing_text: str = ""


def _coerce_setting_value(raw_val: str) -> Tuple[bool, Any, str]:
    """Convert raw setting literal into bool, int, float, or unquoted string."""
    val = raw_val.strip()
    if not val:
        return False, None, "Empty value after '=' in advanced settings."
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        if len(val) >= 2:
            return True, val[1:-1], ""
    low = val.lower()
    if low in ("true", "on", "yes"):
        return True, True, ""
    if low in ("false", "off", "no"):
        return True, False, ""
    if val.lstrip("+-").isdigit() and val.lstrip("+-"):
        return True, int(val), ""
    try:
        if "." in val and val.replace(".", "", 1).lstrip("+-").isdigit():
            return True, float(val), ""
    except ValueError:
        pass
    return True, val, ""


def _split_settings_entries(inner: str, base_pos: int) -> Tuple[Optional[List[str]], Optional[ParseError]]:
    """Split '{...}' body by ';' outside quotes."""
    entries: List[str] = []
    cur: List[str] = []
    quote_char: Optional[str] = None
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if quote_char is not None:
            if ch == "\\" and i + 1 < n and inner[i + 1] in (quote_char, "\\"):
                cur.append(inner[i + 1])
                i += 2
                continue
            cur.append(ch)
            if ch == quote_char:
                quote_char = None
        else:
            if ch in ('"', "'"):
                quote_char = ch
                cur.append(ch)
            elif ch == ";":
                entries.append("".join(cur).strip())
                cur = []
            elif ch == "{":
                return None, ParseError(
                    "SYNTAX_ERROR",
                    "Nested '{' is not allowed inside advanced settings.",
                    base_pos + i,
                    "{",
                )
            else:
                cur.append(ch)
        i += 1

    if quote_char is not None:
        return None, ParseError("UNCLOSED_QUOTE", "Unclosed quote inside '{...}'.", base_pos + n)
    tail = "".join(cur).strip()
    if tail:
        entries.append(tail)
    return [e for e in entries if e], None


def _parse_settings_block(inner: str, base_pos: int) -> Tuple[Optional[Dict[str, Any]], Optional[ParseError]]:
    """Parse '{key = value ; flag}' into an order-independent dict."""
    entries, err = _split_settings_entries(inner, base_pos)
    if err is not None:
        return None, err

    settings: Dict[str, Any] = {}
    for entry in entries or []:
        if "=" in entry:
            key_raw, val_raw = entry.split("=", 1)
            key = key_raw.strip().lower()
            if not key or not all(c.isalnum() or c == "_" for c in key):
                return None, ParseError("SYNTAX_ERROR", f"Invalid setting key '{key_raw.strip()}'.", base_pos, key_raw.strip())
            ok, parsed_val, msg = _coerce_setting_value(val_raw)
            if not ok:
                return None, ParseError("SYNTAX_ERROR", msg, base_pos, entry)
            settings[key] = parsed_val
        else:
            parts = entry.split(None, 1)
            key = parts[0].strip().lower()
            if not key or not all(c.isalnum() or c == "_" for c in key):
                return None, ParseError("SYNTAX_ERROR", f"Invalid setting flag '{entry}'.", base_pos, entry)
            if len(parts) == 1:
                settings[key] = True
            else:
                ok, parsed_val, msg = _coerce_setting_value(parts[1])
                if not ok:
                    return None, ParseError("SYNTAX_ERROR", msg, base_pos, entry)
                settings[key] = parsed_val
    return settings, None


def _scan_quoted(text: str, pos: int) -> Tuple[Optional[str], int, Optional[ParseError]]:
    """Scan a single or double quoted token starting at text[pos]. Preserve Windows paths."""
    quote_char = text[pos]
    start_pos = pos
    pos += 1
    out: List[str] = []
    n = len(text)
    while pos < n:
        ch = text[pos]
        if ch == "\\" and pos + 1 < n and text[pos + 1] in (quote_char, "\\"):
            out.append(text[pos + 1])
            pos += 2
            continue
        if ch == quote_char:
            return "".join(out), pos + 1, None
        out.append(ch)
        pos += 1
    return None, start_pos, ParseError("UNCLOSED_QUOTE", f"Unclosed {quote_char} quote in command.", start_pos, quote_char)


def _scan_brace_block(text: str, pos: int) -> Tuple[Optional[str], int, Optional[ParseError]]:
    """Scan '{...}' starting at text[pos] allowing ';' inside as option delimiter."""
    start_pos = pos
    pos += 1
    inner: List[str] = []
    quote_char: Optional[str] = None
    n = len(text)
    while pos < n:
        ch = text[pos]
        if quote_char is not None:
            inner.append(ch)
            if ch == "\\" and pos + 1 < n and text[pos + 1] in (quote_char, "\\"):
                inner.append(text[pos + 1])
                pos += 2
                continue
            if ch == quote_char:
                quote_char = None
        else:
            if ch in ('"', "'"):
                quote_char = ch
                inner.append(ch)
            elif ch == "}":
                return "".join(inner), pos + 1, None
            else:
                inner.append(ch)
        pos += 1
    return None, start_pos, ParseError("UNCLOSED_BRACE", "Unclosed '{' in advanced settings.", start_pos, "{")


def parse_command_line(line: str, line_no: int = 1) -> ParseResult:
    """
    Parse one command line starting with '/' (leading horizontal whitespace allowed).
    Supports chained '/cmd1 /cmd2 ;' and '/cmd1 ; /cmd2 ;', plus trailing prose after ';'.
    """
    n = len(line)
    pos = 0
    while pos < n and line[pos] in " \t":
        pos += 1

    if pos >= n or line[pos] != "/":
        return ParseResult(
            ok=False,
            error=ParseError("SYNTAX_ERROR", "Command line must start with '/'.", pos),
        )

    commands: List[ParsedCommand] = []
    while pos < n:
        while pos < n and line[pos] in " \t":
            pos += 1
        if pos >= n or line[pos] != "/":
            break

        cmd_start = pos
        pos += 1  # consume leading '/'
        tokens: List[str] = []
        settings: Dict[str, Any] = {}
        saw_settings = False
        closed_by_semicolon = False
        chaining_slash = False

        while pos < n:
            while pos < n and line[pos] in " \t":
                pos += 1
            if pos >= n or line[pos] in ("\r", "\n"):
                break

            ch = line[pos]
            if ch == ";":
                closed_by_semicolon = True
                pos += 1
                break
            if ch == "/":
                # Slash at a token boundary closes the old command and begins the next.
                chaining_slash = True
                break

            if ch == "{":
                if saw_settings:
                    return ParseResult(
                        ok=False,
                        error=ParseError("SYNTAX_ERROR", "Duplicate '{...}' advanced settings block.", pos, "{"),
                    )
                if not tokens:
                    return ParseResult(
                        ok=False,
                        error=ParseError("EMPTY_COMMAND", "Missing command name before '{...}'.", cmd_start, "/"),
                    )
                inner, next_pos, err = _scan_brace_block(line, pos)
                if err is not None:
                    return ParseResult(ok=False, error=err)
                parsed_flags, flag_err = _parse_settings_block(inner or "", pos + 1)
                if flag_err is not None:
                    return ParseResult(ok=False, error=flag_err)
                settings = parsed_flags or {}
                saw_settings = True
                pos = next_pos
                continue

            if ch in ('"', "'"):
                tok, next_pos, err = _scan_quoted(line, pos)
                if err is not None:
                    return ParseResult(ok=False, error=err)
                if saw_settings:
                    return ParseResult(
                        ok=False,
                        error=ParseError(
                            "UNEXPECTED",
                            f"Unexpected token '{tok}' after '{{...}}' — advanced settings must be at the very end.",
                            pos,
                            tok or "",
                        ),
                    )
                tokens.append(tok or "")
                pos = next_pos
                continue

            # Unquoted argument or sub-command token (stops before whitespace, ';', '{', '}', quote).
            tok_start = pos
            while pos < n and line[pos] not in " \t\r\n;{}":
                if line[pos] == "}" and not saw_settings:
                    return ParseResult(
                        ok=False,
                        error=ParseError("SYNTAX_ERROR", "Unexpected '}' without matching '{'.", pos, "}"),
                    )
                pos += 1
            tok = line[tok_start:pos]
            if saw_settings:
                return ParseResult(
                    ok=False,
                    error=ParseError(
                        "UNEXPECTED",
                        f"Unexpected token '{tok}' after '{{...}}' — advanced settings must be at the very end.",
                        tok_start,
                        tok,
                    ),
                )
            tokens.append(tok)

        if not tokens:
            return ParseResult(
                ok=False,
                error=ParseError("EMPTY_COMMAND", "Empty slash command '/' with no command name.", cmd_start, "/"),
            )

        cmd_end = pos - 1 if closed_by_semicolon else pos
        commands.append(
            ParsedCommand(
                raw=line[cmd_start + 1 : cmd_end].strip(),
                root=tokens[0].lower(),
                tokens=tokens[1:],
                settings=settings,
                had_settings_block=saw_settings,
                line_no=line_no,
                position=cmd_start,
            )
        )

        if chaining_slash:
            continue

        if closed_by_semicolon:
            # Skip horizontal whitespace; only continue parsing if another '/' immediately begins.
            look = pos
            while look < n and line[look] in " \t":
                look += 1
            if look < n and line[look] == "/":
                pos = look
                continue
            trailing = line[pos:].rstrip("\r\n")
            return ParseResult(ok=True, commands=commands, trailing_text=trailing)

        # Hit newline or EOF cleanly.
        break

    return ParseResult(ok=True, commands=commands, trailing_text="")


def _index_in_spans(idx: int, spans: List[Tuple[int, int]]) -> bool:
    for s, e in spans:
        if s <= idx < e:
            return True
    return False


def _find_temp_import_spans(text: str) -> List[Tuple[int, int]]:
    """Find character ranges inside [/IMPORT_TEMP/]...[/END/] so buffered payload stays unexecuted."""
    spans: List[Tuple[int, int]] = []
    cursor = 0
    open_tag = "[/IMPORT_TEMP/]"
    close_tag = "[/END/]"
    while True:
        start = text.find(open_tag, cursor)
        if start == -1:
            break
        end = text.find(close_tag, start + len(open_tag))
        if end == -1:
            spans.append((start, len(text)))
            break
        spans.append((start, end + len(close_tag)))
        cursor = end + len(close_tag)
    return spans


def extract_command_lines(text: str, require_line_start: bool = True) -> List[Tuple[int, str]]:
    """
    Scan multi-line text for executable command lines, strictly ignoring anything inside
    ```...``` code blocks or [/IMPORT_TEMP/]...[/END/] buffer blocks.
    """
    if not text or "/" not in text:
        return []

    ignored_spans = find_fenced_code_spans(text) + _find_temp_import_spans(text)
    results: List[Tuple[int, str]] = []
    offset = 0
    for line_no, raw_line in enumerate(text.splitlines(keepends=True), start=1):
        line_clean = raw_line.rstrip("\r\n")
        if not _index_in_spans(offset, ignored_spans):
            stripped = line_clean.lstrip(" \t")
            if require_line_start:
                if stripped.startswith("/"):
                    results.append((line_no, line_clean))
            else:
                slash_idx = line_clean.find("/")
                if slash_idx != -1 and not _index_in_spans(offset + slash_idx, ignored_spans):
                    results.append((line_no, line_clean[slash_idx:]))
        offset += len(raw_line)
    return results
