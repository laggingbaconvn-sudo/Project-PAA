# -*- coding: utf-8 -*-
"""
tier1_orchestrators — Tier 1 Orchestrators for Project PAA

Modules:
- server_orchestrator: Web server daemon and HTTP request routing
- cli_orchestrator: CLI dispatcher for paa commands
- background_orchestrator: Autonomous background loops and scheduled tasks
"""

from .background_orchestrator import BackgroundOrchestrator, background_orchestrator
from .cli_orchestrator import main as cli_main
from .server_orchestrator import main as server_main

__all__ = [
    "BackgroundOrchestrator",
    "background_orchestrator",
    "cli_main",
    "server_main",
]
