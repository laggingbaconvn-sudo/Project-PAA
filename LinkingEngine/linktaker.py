# -*- coding: utf-8 -*-
"""
Alias module so both `from LinkingEngine.linktaker import linktaker`
and `import LinkingEngine.linktaker` work seamlessly.
"""

from .link_taker import (
    LinkTaker,
    linktaker,
    LinkingError,
    MAX_FOCUSED_HISTORY,
    MAX_LINKS_PER_NODE,
    DEFAULT_HISTORY_FILE,
    RECLUSTER_THRESHOLD,
)

__all__ = [
    "LinkTaker",
    "linktaker",
    "LinkingError",
    "MAX_FOCUSED_HISTORY",
    "MAX_LINKS_PER_NODE",
    "DEFAULT_HISTORY_FILE",
    "RECLUSTER_THRESHOLD",
]
