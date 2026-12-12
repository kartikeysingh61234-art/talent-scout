from __future__ import annotations

from .. import config
from .adzuna import AdzunaProvider
from .base import JobsProvider, SearchResult
from .cleanjobdata import CleanJobDataProvider

PROVIDERS = {"cleanjobdata": CleanJobDataProvider, "adzuna": AdzunaProvider}


def get_provider() -> JobsProvider:
    try:
        return PROVIDERS[config.JOBS_PROVIDER]()
    except KeyError:
        raise ValueError(f"Unknown JOBS_PROVIDER '{config.JOBS_PROVIDER}'. Choose: {', '.join(PROVIDERS)}")


__all__ = ["get_provider", "JobsProvider", "SearchResult", "PROVIDERS"]
