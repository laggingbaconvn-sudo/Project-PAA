# -*- coding: utf-8 -*-
"""LinkingEngine backward compatibility package."""
import tier2_domain_logic.linking as _impl

LinkTaker = _impl.LinkTaker
linktaker = _impl.linktaker
LinkingError = _impl.LinkingError
RequiredFocusedNodeError = _impl.RequiredFocusedNodeError
CrossDomainUsurpationError = _impl.CrossDomainUsurpationError
NodeNotFoundError = _impl.NodeNotFoundError
StorageLinkingError = _impl.StorageLinkingError
LockedNodeError = _impl.LockedNodeError
LockedNodeUsurpationError = _impl.LockedNodeUsurpationError
MITOSIS_THRESHOLD = _impl.MITOSIS_THRESHOLD

__all__ = _impl.__all__
