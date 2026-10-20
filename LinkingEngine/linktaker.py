# -*- coding: utf-8 -*-
"""
Alias module so both `from LinkingEngine.linktaker import linktaker`
and `import LinkingEngine.linktaker` work seamlessly.
"""

from .exceptions import (
    LinkingError,
    RequiredFocusedNodeError,
    CrossDomainUsurpationError,
    NodeNotFoundError,
    StorageLinkingError,
)
from .link_taker import (
    LinkTaker,
    linktaker,
    MAX_FOCUSED_HISTORY,
    MAX_LINKS_PER_NODE,
    DEFAULT_HISTORY_FILE,
    RECLUSTER_THRESHOLD,
)

__all__ = [
    "LinkTaker",
    "linktaker",
    "LinkingError",
    "RequiredFocusedNodeError",
    "CrossDomainUsurpationError",
    "NodeNotFoundError",
    "StorageLinkingError",
    "MAX_FOCUSED_HISTORY",
    "MAX_LINKS_PER_NODE",
    "DEFAULT_HISTORY_FILE",
    "RECLUSTER_THRESHOLD",
]
