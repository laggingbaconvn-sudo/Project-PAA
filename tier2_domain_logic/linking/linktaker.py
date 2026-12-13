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
    LockedNodeError,
    LockedNodeUsurpationError,
)
from .link_taker import (
    LinkTaker,
    linktaker,
    MAX_FOCUSED_HISTORY,
    MAX_LINKS_PER_NODE,
    DEFAULT_HISTORY_FILE,
    RECLUSTER_THRESHOLD,
    MITOSIS_THRESHOLD,
)

# Delegate module-level methods to linktaker singleton instance to resolve namespace collisions
def delete(*args, **kwargs):
    return linktaker.delete(*args, **kwargs)

def autolink(*args, **kwargs):
    return linktaker.autolink(*args, **kwargs)

def take(*args, **kwargs):
    return linktaker.take(*args, **kwargs)

def link(*args, **kwargs):
    return linktaker.link(*args, **kwargs)

def findlink(*args, **kwargs):
    return linktaker.findlink(*args, **kwargs)

def __getattr__(name):
    """Fallback proxy for any other LinkTaker instance attribute."""
    return getattr(linktaker, name)

__all__ = [
    "LinkTaker",
    "linktaker",
    "delete",
    "autolink",
    "take",
    "link",
    "findlink",
    "LinkingError",
    "RequiredFocusedNodeError",
    "CrossDomainUsurpationError",
    "NodeNotFoundError",
    "StorageLinkingError",
    "LockedNodeError",
    "LockedNodeUsurpationError",
    "MAX_FOCUSED_HISTORY",
    "MAX_LINKS_PER_NODE",
    "DEFAULT_HISTORY_FILE",
    "RECLUSTER_THRESHOLD",
    "MITOSIS_THRESHOLD",
]

