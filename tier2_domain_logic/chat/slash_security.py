# -*- coding: utf-8 -*-
"""
tier2_domain_logic/chat/slash_security.py — Role-based Privilege Gate & Sandbox Guards (Tier 2)

Enforces strict role isolation for Chat slash commands without importing Memory or Emotion modules:
- USER: Lowest default privilege (read-only/safe commands such as /time).
- AGENT_AI: Autonomous LLM privilege (strictly forbidden from escalating via /sudo).
- INTERNAL: Reserved for internally registered Tier 1 command handlers.
- SUDO_ROOT: Escalated human TTY privilege only after verification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import FrozenSet, Tuple

from tier3_libraries.security_utils import resolve_safe_subpath


class CallerRole(str, Enum):
    """Privilege levels enforced at execution time before running any command node."""

    USER = "user"
    AGENT_AI = "agent_ai"
    INTERNAL = "internal"
    SUDO_ROOT = "sudo_root"


DEFAULT_ALLOWED_ROLES: FrozenSet[CallerRole] = frozenset({
    CallerRole.USER,
    CallerRole.AGENT_AI,
    CallerRole.INTERNAL,
    CallerRole.SUDO_ROOT,
})


@dataclass
class SudoSession:
    """Tracks physical TTY privilege escalation with automatic timeout expiration."""

    ttl_seconds: float = 300.0
    _escalated_until: float = field(default=0.0, init=False)

    def is_active(self, now: float | None = None) -> bool:
        now_ts = time.time() if now is None else now
        return now_ts < self._escalated_until

    def escalate(self, source: str, verified: bool = False, now: float | None = None) -> Tuple[bool, str]:
        """Grant SUDO_ROOT only for verified physical TTY sessions; reject LLM/automated callers."""
        if (source or "").upper() != "TTY":
            return False, "Privilege escalation denied: /sudo is strictly restricted to physical TTY input."
        if not verified:
            return False, "Privilege escalation requires explicit PIN or interactive confirmation."
        now_ts = time.time() if now is None else now
        self._escalated_until = now_ts + max(1.0, float(self.ttl_seconds))
        return True, "Escalated to SUDO_ROOT."

    def revoke(self) -> None:
        self._escalated_until = 0.0


class PrivilegeGate:
    """Validates caller roles against command permissions and sandboxes file paths."""

    def __init__(self, sandbox_root: str, sudo_session: SudoSession | None = None):
        self.sandbox_root = sandbox_root
        self.sudo_session = sudo_session or SudoSession()

    def authorize(
        self,
        role: CallerRole,
        allowed_roles: FrozenSet[CallerRole],
        source: str = "API",
        use_sudo: bool = False,
    ) -> Tuple[bool, CallerRole, str]:
        """Determine effective caller role and verify command permission."""
        effective_role = role
        if use_sudo:
            if role == CallerRole.AGENT_AI or (source or "").upper() != "TTY":
                return False, role, "PermissionDenied: AI and non-TTY callers cannot use /sudo."
            if not self.sudo_session.is_active():
                return False, role, "PermissionDenied: SUDO session not authenticated or expired."
            effective_role = CallerRole.SUDO_ROOT

        if effective_role == CallerRole.SUDO_ROOT or effective_role in allowed_roles:
            return True, effective_role, ""

        return (
            False,
            effective_role,
            f"PermissionDenied: Role '{effective_role.value}' is not authorized for this command.",
        )

    def validate_sandbox_path(self, relative_target: str) -> Tuple[bool, str]:
        """Ensure any future file target resolves strictly inside sandbox_root."""
        try:
            resolved = resolve_safe_subpath(self.sandbox_root, relative_target)
            return True, resolved
        except ValueError as exc:
            return False, str(exc)
