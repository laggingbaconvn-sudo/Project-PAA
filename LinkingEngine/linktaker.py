# -*- coding: utf-8 -*-
"""
Alias module so both `from LinkingEngine.linktaker import linktaker`
and `import LinkingEngine.linktaker` work seamlessly.
"""

from .link_taker import LinkTaker, linktaker, MAX_FOCUSED_HISTORY, DEFAULT_HISTORY_FILE

__all__ = ["LinkTaker", "linktaker", "MAX_FOCUSED_HISTORY", "DEFAULT_HISTORY_FILE"]
