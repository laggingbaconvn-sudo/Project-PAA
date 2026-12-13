# -*- coding: utf-8 -*-
"""
tier2_domain_logic/chat/slash_handlers.py — Built-in Slash Command Implementations (Tier 2)

Currently registers ONLY 1 active root command:
- /time          -> defaults to 'year' (DD - MM - YYYY)
- /time year     -> DD - MM - YYYY (or HH:MM:SS - DD - MM - YYYY when {exact = true})
- /time clockset <duration> -> schedules a non-blocking countdown timer (e.g. 10m)
"""

from __future__ import annotations

from datetime import datetime
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from tier2_domain_logic.chat.slash_security import DEFAULT_ALLOWED_ROLES
from tier2_domain_logic.chat.slash_tree import ArgSpec, CommandContext, CommandNode, CommandResult, SlashCommandTree
from tier3_libraries.text_utils import parse_duration_seconds

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_WORKSPACE_DIR = os.path.join(ROOT_DIR, "tier4_storage", "workspace")
STAGING_TEMP_FILENAME = "_file_temp.txt"


def _blocked_windows_roots() -> List[str]:
    roots = ["C:\\Windows"]
    for env_key in ("WINDIR", "SystemRoot"):
        val = os.environ.get(env_key)
        if val:
            roots.append(val)
    seen = set()
    out = []
    for r in roots:
        norm = os.path.normcase(os.path.abspath(r)).rstrip("\\/")
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def validate_file_path_v09(raw_path: str, sandbox_dir: str = "") -> Tuple[bool, str, str]:
    """
    v0.9 File Path Guard:
    - Allows free read/write across local paths (relative paths resolve inside sandbox_dir).
    - Strictly blocks Windows OS directories (C:\\Windows, System32, SysWOW64, Sysnative)
      and raw Windows device paths (\\\\.\\, \\\\?\\).
    Returns (ok, resolved_path, error_message).
    """
    raw = str(raw_path or "").strip().strip("\"'")
    if not raw:
        return False, "", "Missing file path."
    if raw.startswith("\\\\.\\") or raw.startswith("\\\\?\\"):
        return False, "", "Blocked raw Windows device path."

    base_dir = sandbox_dir or DEFAULT_WORKSPACE_DIR
    candidate = raw if os.path.isabs(raw) else os.path.join(base_dir, raw)
    resolved = os.path.abspath(os.path.normpath(candidate))
    norm = os.path.normcase(resolved).rstrip("\\/")

    for win_root in _blocked_windows_roots():
        if norm == win_root or norm.startswith(win_root + os.sep):
            return False, "", f"Blocked protected Windows directory: '{resolved}'."

    parts = [p.lower() for p in norm.replace("/", "\\").split("\\") if p]
    if any(seg in ("system32", "syswow64", "sysnative", "winsxs") for seg in parts):
        return False, "", f"Blocked protected Windows system directory: '{resolved}'."

    return True, resolved, ""


def _staging_temp_path(ctx: CommandContext) -> str:
    ws = ctx.sandbox_dir or DEFAULT_WORKSPACE_DIR
    os.makedirs(ws, exist_ok=True)
    return os.path.join(ws, STAGING_TEMP_FILENAME)


class ClockTimerManager:
    """Manages active /time clockset countdown timers safely across threads."""

    def __init__(self, on_fired: Optional[Callable[[Dict[str, Any]], None]] = None):
        self._lock = threading.Lock()
        self._timers: Dict[int, Dict[str, Any]] = {}
        self._seq = 0
        self._on_fired = on_fired

    def schedule(self, duration_label: str, seconds: float, fire_at_epoch: float) -> int:
        with self._lock:
            self._seq += 1
            timer_id = self._seq

            def _fire() -> None:
                entry = None
                with self._lock:
                    entry = self._timers.pop(timer_id, None)
                if entry is not None and self._on_fired is not None:
                    try:
                        self._on_fired(entry)
                    except Exception:
                        pass

            timer = threading.Timer(seconds, _fire)
            timer.daemon = True
            self._timers[timer_id] = {
                "id": timer_id,
                "label": duration_label,
                "seconds": seconds,
                "fire_at": fire_at_epoch,
                "timer": timer,
            }
            timer.start()
            return timer_id

    def list_active(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "id": v["id"],
                    "label": v["label"],
                    "seconds": v["seconds"],
                    "fire_at": v["fire_at"],
                }
                for v in self._timers.values()
            ]

    def cancel_all(self) -> int:
        with self._lock:
            items = list(self._timers.values())
            self._timers.clear()
        for item in items:
            item["timer"].cancel()
        return len(items)


def _validate_duration_arg(val: str) -> Tuple[bool, str]:
    seconds = parse_duration_seconds(val)
    if seconds is None:
        return False, f"Invalid duration '{val}' for '/time clockset'. Use forms like 30s, 10m, 1h."
    return True, ""


def _read_exact_flag(settings: Dict[str, Any]) -> Tuple[bool, bool, str]:
    """Validate optional boolean setting 'exact'."""
    if "exact" not in settings:
        return True, False, ""
    val = settings["exact"]
    if isinstance(val, bool):
        return True, val, ""
    return False, False, f"Advanced setting 'exact' expects boolean true/false, got {val!r}."


def _handle_time_year(ctx: CommandContext) -> CommandResult:
    """Shared handler for both `/time` (default) and `/time year`."""
    ok, is_exact, err_msg = _read_exact_flag(ctx.settings)
    if not ok:
        return CommandResult(
            ok=False,
            command="time",
            error_code="UNEXPECTED",
            error_message=err_msg,
        )

    now_dt = datetime.fromtimestamp(ctx.clock_provider())
    if is_exact:
        formatted = now_dt.strftime("%H:%M:%S - %d - %m - %Y")
    else:
        formatted = now_dt.strftime("%d - %m - %Y")
    return CommandResult(ok=True, command="time", output=formatted)


def _make_clockset_handler(timer_mgr: ClockTimerManager):
    def _handle_time_clockset(ctx: CommandContext) -> CommandResult:
        ok, is_exact, err_msg = _read_exact_flag(ctx.settings)
        if not ok:
            return CommandResult(
                ok=False,
                command="time",
                error_code="UNEXPECTED",
                error_message=err_msg,
            )

        duration_label = ctx.bound_args["duration"]
        seconds = parse_duration_seconds(duration_label)
        if seconds is None:
            return CommandResult(
                ok=False,
                command="time",
                error_code="UNEXPECTED",
                error_message=f"Invalid duration '{duration_label}'.",
            )

        now_epoch = ctx.clock_provider()
        fire_epoch = now_epoch + seconds
        timer_mgr.schedule(duration_label, seconds, fire_epoch)

        if is_exact:
            fire_dt = datetime.fromtimestamp(fire_epoch)
            out = f"Timer set - {duration_label} (at {fire_dt.strftime('%H:%M:%S - %d - %m - %Y')})"
        else:
            out = f"Timer set - {duration_label}"
        return CommandResult(ok=True, command="time", output=out)

    return _handle_time_clockset


def _handle_file_temp(ctx: CommandContext) -> CommandResult:
    """Stage multi-line text/code into the intermediate temp file (/file temp)."""
    content = ctx.payload if ctx.payload is not None else ""
    if not content and ctx.parsed.tokens:
        # Support inline fallback `/file temp some text`
        rest = ctx.parsed.tokens[1:] if ctx.parsed.tokens[0].lower() == "temp" else ctx.parsed.tokens
        content = " ".join(rest)
    temp_path = _staging_temp_path(ctx)
    with open(temp_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    byte_len = len(content.encode("utf-8"))
    line_cnt = len(content.splitlines()) if content else 0
    return CommandResult(
        ok=True,
        command="file",
        output=f"Temp staged ({byte_len} bytes, {line_cnt} lines) -> {temp_path}",
    )


def _handle_file_push(ctx: CommandContext) -> CommandResult:
    """Push staged temp file content to target path (creates parent dirs & file if missing)."""
    ok, target, err = validate_file_path_v09(ctx.bound_args.get("path", ""), ctx.sandbox_dir)
    if not ok:
        return CommandResult(ok=False, command="file", error_code="PERMISSION_DENIED", error_message=err)

    temp_path = _staging_temp_path(ctx)
    if not os.path.isfile(temp_path):
        return CommandResult(
            ok=False,
            command="file",
            error_code="NOT_FOUND",
            error_message="Staging temp file is empty. Run '/file temp' first.",
        )

    with open(temp_path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    existed = os.path.isfile(target)
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)

    action = "Overwrote" if existed else "Created"
    return CommandResult(
        ok=True,
        command="file",
        output=f"{action} '{target}' ({len(content.encode('utf-8'))} bytes from temp).",
    )


def _handle_file_edit(ctx: CommandContext) -> CommandResult:
    """Load target file content into staging temp file and return it for editing."""
    ok, target, err = validate_file_path_v09(ctx.bound_args.get("path", ""), ctx.sandbox_dir)
    if not ok:
        return CommandResult(ok=False, command="file", error_code="PERMISSION_DENIED", error_message=err)
    if not os.path.isfile(target):
        return CommandResult(
            ok=False,
            command="file",
            error_code="NOT_FOUND",
            error_message=f"Target file does not exist: '{target}'. Use '/file push' to create a new file.",
        )

    with open(target, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    temp_path = _staging_temp_path(ctx)
    with open(temp_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)

    return CommandResult(
        ok=True,
        command="file",
        output=f"Loaded '{target}' ({len(content.encode('utf-8'))} bytes) into temp:\n```text\n{content}\n```",
    )


def _handle_file_replace(ctx: CommandContext) -> CommandResult:
    """Replace target file with attached payload or current staging temp content."""
    ok, target, err = validate_file_path_v09(ctx.bound_args.get("path", ""), ctx.sandbox_dir)
    if not ok:
        return CommandResult(ok=False, command="file", error_code="PERMISSION_DENIED", error_message=err)

    if ctx.payload is not None:
        content = ctx.payload
    else:
        temp_path = _staging_temp_path(ctx)
        if not os.path.isfile(temp_path):
            return CommandResult(
                ok=False,
                command="file",
                error_code="NOT_FOUND",
                error_message="No replacement content or staged temp file found. Provide content or run '/file temp' / '/file edit' first.",
            )
        with open(temp_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()

    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)

    return CommandResult(
        ok=True,
        command="file",
        output=f"Replaced '{target}' ({len(content.encode('utf-8'))} bytes).",
    )


def register_builtin_commands(
    tree: SlashCommandTree,
    on_timer_fired: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> ClockTimerManager:
    """Register built-in root commands: /time and /file."""
    timer_mgr = ClockTimerManager(on_fired=on_timer_fired)

    year_node = CommandNode(
        name="year",
        handler=_handle_time_year,
        args=[],
        allowed_flags={"exact"},
        allowed_roles=DEFAULT_ALLOWED_ROLES,
        description="Return current date as DD - MM - YYYY (or HH:MM:SS - DD - MM - YYYY with {exact = true}).",
    )
    clockset_node = CommandNode(
        name="clockset",
        handler=_make_clockset_handler(timer_mgr),
        args=[ArgSpec(name="duration", required=True, validator=_validate_duration_arg, description="Countdown duration e.g. 10m")],
        allowed_flags={"exact"},
        allowed_roles=DEFAULT_ALLOWED_ROLES,
        description="Schedule a countdown timer (requires duration argument).",
    )
    time_root = CommandNode(
        name="time",
        handler=_handle_time_year,  # /time defaults directly to /time year
        children={"year": year_node, "clockset": clockset_node},
        args=[],
        allowed_flags={"exact"},
        allowed_roles=DEFAULT_ALLOWED_ROLES,
        description="Time query and countdown timer root command.",
    )
    tree.register_root(time_root)

    file_temp_node = CommandNode(
        name="temp",
        handler=_handle_file_temp,
        args=[],
        allowed_flags=set(),
        allowed_roles=DEFAULT_ALLOWED_ROLES,
        description="Stage text/code into the intermediate temp file.",
    )
    file_push_node = CommandNode(
        name="push",
        handler=_handle_file_push,
        args=[ArgSpec(name="path", required=True, description="Destination file path (created if missing)")],
        allowed_flags=set(),
        allowed_roles=DEFAULT_ALLOWED_ROLES,
        description="Push staged temp file content to target path.",
    )
    file_edit_node = CommandNode(
        name="edit",
        handler=_handle_file_edit,
        args=[ArgSpec(name="path", required=True, description="Existing file path to load into temp for editing")],
        allowed_flags=set(),
        allowed_roles=DEFAULT_ALLOWED_ROLES,
        description="Load target file content into temp and return it for editing.",
    )
    file_replace_node = CommandNode(
        name="replace",
        handler=_handle_file_replace,
        args=[ArgSpec(name="path", required=True, description="Target file path to replace with staged/attached content")],
        allowed_flags=set(),
        allowed_roles=DEFAULT_ALLOWED_ROLES,
        description="Replace target file with attached content or staged temp file.",
    )
    file_root = CommandNode(
        name="file",
        children={
            "temp": file_temp_node,
            "push": file_push_node,
            "edit": file_edit_node,
            "replace": file_replace_node,
        },
        args=[],
        allowed_flags=set(),
        allowed_roles=DEFAULT_ALLOWED_ROLES,
        description="Staged file creation and editing commands (/file temp, push, edit, replace).",
    )
    tree.register_root(file_root)
    return timer_mgr
