"""Provider contract: every jobs source returns postings in ONE normalised schema, so graph,
stats and brief code never know which API they are talking to."""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class SearchResult:
    postings: list[dict[str, Any]]
    total: int | None = None
    scope: str = ""                 # human-readable place actually searched, e.g. "city: Bengaluru"
    scope_degraded: bool = False    # True if the requested place could not be resolved (searched wider)
    pages_fetched: int = 1
    notes: list[str] = field(default_factory=list)


class JobsProvider(Protocol):
    name: str

    def missing_config(self) -> list[str]: ...

    def search(self, what: str, where: str, country: str, pages: int, max_days_old: int | None) -> SearchResult: ...


def num(value: Any) -> float | None:
    try:
        v = float(value)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def strip_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", html.unescape(text)).strip()
