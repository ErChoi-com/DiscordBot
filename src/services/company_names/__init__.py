"""Employer names for ATS tenants whose slug is not one.

    cleaner    CompanyNameCleaner -- careers-page title -> employer, or ""
    resolvers  NameResolver per platform -- where a feed-less board keeps it
    store      CompanyNames -- the persisted platform:company -> name map

The package knows nothing of ats_service or job_service: scrapers hand it
names and a page fetcher, the display asks it for names. company_names() is
the process-wide instance both sides share.
"""
from __future__ import annotations

import threading
from pathlib import Path

from .cleaner import CompanyNameCleaner
from .resolvers import (DEFAULT_RESOLVERS, JsonResolver, NameResolver, PagePatternResolver,
                        page_title, same_board)
from .store import CompanyNames, FetchText

__all__ = [
    "CompanyNameCleaner", "CompanyNames", "DEFAULT_PATH", "DEFAULT_PUBLISHED", "DEFAULT_RESOLVERS",
    "FetchText", "JsonResolver", "NameResolver", "PagePatternResolver",
    "company_names", "page_title", "same_board", "use_company_names",
]

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "data" / "company_names.json"
# Where scripts/sync_ats_companies.py puts the names the harvest workflow read.
DEFAULT_PUBLISHED = DEFAULT_PATH.parent / "ats_harvest_ci"

_default: CompanyNames | None = None
_default_lock = threading.Lock()


def company_names() -> CompanyNames:
    global _default
    if _default is None:
        with _default_lock:
            if _default is None:
                _default = CompanyNames(DEFAULT_PATH, published=DEFAULT_PUBLISHED)
    return _default


def use_company_names(instance: CompanyNames | None) -> CompanyNames | None:
    """Swap the shared instance (tests point it at a tmp file). Returns the old one."""
    global _default
    with _default_lock:
        previous, _default = _default, instance
    return previous
