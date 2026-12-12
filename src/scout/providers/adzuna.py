"""Adzuna provider (optional). Note: full access requires activating a paid-plan application."""
from __future__ import annotations

from typing import Any

from langchain_core.tools import ToolException

from .. import config
from ..http import get_json
from .base import SearchResult, num

BASE = "https://api.adzuna.com/v1/api/jobs"
SUPPORTED = {"us", "gb", "in", "au", "ca", "de", "fr", "it", "nl", "nz", "pl", "ru", "sg", "za", "br", "at", "mx", "es", "ch"}


def normalise(raw: dict[str, Any], country: str) -> dict[str, Any]:
    import re

    return {
        "id": str(raw.get("id", "")),
        "title": (raw.get("title") or "").strip(),
        "company": ((raw.get("company") or {}).get("display_name") or "").strip(),
        "location": ((raw.get("location") or {}).get("display_name") or "").strip(),
        "description": re.sub(r"\s+", " ", raw.get("description") or "").strip(),   # Adzuna truncates (~500 chars)
        "created": raw.get("created") or "",
        "url": raw.get("redirect_url") or "",
        "salary_min": num(raw.get("salary_min")),
        "salary_max": num(raw.get("salary_max")),
        "salary_currency": "",              # not reported: assumed to be the market's currency
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "contract_time": raw.get("contract_time") or "",
        "category": ((raw.get("category") or {}).get("label") or ""),
        "experience_level": "",
        "country": country,
    }


class AdzunaProvider:
    name = "adzuna"

    def missing_config(self) -> list[str]:
        return [] if (config.ADZUNA_APP_ID and config.ADZUNA_APP_KEY) else ["ADZUNA_APP_ID / ADZUNA_APP_KEY"]

    def search(self, what: str, where: str, country: str, pages: int, max_days_old: int | None) -> SearchResult:
        c = country.lower()
        if c not in SUPPORTED:
            raise ToolException(f"Adzuna does not support country '{c}'.")
        params: dict[str, Any] = {"app_id": config.ADZUNA_APP_ID, "app_key": config.ADZUNA_APP_KEY,
                                  "results_per_page": 50, "what": what, "content-type": "application/json"}
        if where.strip():
            params["where"] = where.strip()
        if max_days_old:
            params["max_days_old"] = max_days_old
        postings: list[dict[str, Any]] = []
        total = None
        fetched = 0
        for page in range(1, pages + 1):
            data = get_json(f"{BASE}/{c}/search/{page}", params)
            rows = data.get("results", [])
            total = data.get("count", total)
            postings += [normalise(r, c) for r in rows]
            fetched += 1
            if len(rows) < 50:
                break
        return SearchResult(postings=postings, total=total, scope=f"where: {where or c}", pages_fetched=fetched)
