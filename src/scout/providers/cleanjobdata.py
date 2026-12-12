"""CleanJobData provider (https://cleanjobdata.com/docs/api/jobs): free trial, no card.

Facts this adapter relies on (from the public docs):
  * Auth: `Authorization: Bearer <key>`.   * Search: GET /jobs?title=...   * Location filters take IDs
    (city_id/state_id/country_id), found via GET /geo/suggest?q=...; `location=US,IN` takes ISO-2 codes.
  * Pagination is cursor-based: send pagination.next_page back as `cursor` with the same filters.
  * Full descriptions need `extra_fields=description`. Trial returns <= 20 jobs per request.
  * salary_min/max can be annual OR hourly; salary_currency is per posting.
"""
from __future__ import annotations

from typing import Any

from langchain_core.tools import ToolException

from .. import config
from ..http import get_json
from .base import SearchResult, num, strip_html

BASE = "https://api.cleanjobdata.com"
# Common older/alternate place names -> the official names job databases usually use.
PLACE_ALIASES: dict[str, list[str]] = {
    "bangalore": ["Bengaluru"], "bombay": ["Mumbai"], "calcutta": ["Kolkata"], "madras": ["Chennai"],
    "gurgaon": ["Gurugram"], "poona": ["Pune"], "cochin": ["Kochi"], "trivandrum": ["Thiruvananthapuram"],
    "mysore": ["Mysuru"], "baroda": ["Vadodara"], "new delhi": ["Delhi"], "nyc": ["New York"], "sf": ["San Francisco"],
}
_GEO_CACHE: dict[tuple[str, str], tuple[dict[str, Any], str, bool]] = {}


def normalise(raw: dict[str, Any], country: str) -> dict[str, Any]:
    company = raw.get("company") or {}
    locs = raw.get("locations") or []
    primary = next((loc for loc in locs if loc.get("is_primary")), locs[0] if locs else {})
    location = raw.get("location") or primary.get("display_label") or ", ".join(
        x for x in (primary.get("city_name"), primary.get("state_name"), primary.get("country_name")) if x
    )
    return {
        "id": str(raw.get("id", "")),
        "title": (raw.get("title") or "").strip(),
        "company": (company.get("name") or "").strip(),
        "location": location or "",
        "description": strip_html(raw.get("description") or ""),
        "created": raw.get("published") or "",
        "url": raw.get("application_url") or "",
        "salary_min": num(raw.get("salary_min")),
        "salary_max": num(raw.get("salary_max")),
        "salary_currency": (raw.get("salary_currency") or "").upper(),
        "salary_is_predicted": False,       # this API only reports pay the employer published
        "contract_time": raw.get("employment_type") or "",
        "category": company.get("industry") or "",
        "experience_level": raw.get("experience_level") or "",
        "country": country,
    }


class CleanJobDataProvider:
    name = "cleanjobdata"

    def missing_config(self) -> list[str]:
        return [] if config.CLEANJOBDATA_API_KEY else ["CLEANJOBDATA_API_KEY (free trial, no card: https://cleanjobdata.com/signup)"]

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {config.CLEANJOBDATA_API_KEY}"}

    def _resolve_location(self, where: str, iso: str) -> tuple[dict[str, Any], str, bool]:
        """'Bangalore' / 'Texas' -> API filter params. Falls back to country-wide and says so."""
        where = where.strip()
        if not where:
            return {"location": iso}, f"country: {iso}", False
        key = (where.lower(), iso)
        if key in _GEO_CACHE:
            return _GEO_CACHE[key]
        first = where.split(",")[0].strip()
        queries = [where]
        for name in [first, *PLACE_ALIASES.get(first.lower(), [])]:
            if name and name not in queries:
                queries.append(name)
        for q in queries:
            results = get_json(f"{BASE}/geo/suggest", {"q": q, "kinds": "city,state", "limit": 10}, self._headers())
            if not isinstance(results, list):
                continue
            in_country = [r for r in results if (r.get("country_code") or "").upper() == iso] or []
            exact = [r for r in in_country if (r.get("name") or "").lower() == q.lower()]
            pick = (exact or in_country or [None])[0]
            if pick:
                if pick.get("kind") == "city" and pick.get("city_id"):
                    out = ({"city_id": pick["city_id"]}, f"city: {pick.get('display_label') or pick.get('name')}", False)
                elif pick.get("state_id"):
                    out = ({"state_id": pick["state_id"]}, f"state: {pick.get('display_label') or pick.get('name')}", False)
                else:
                    continue
                _GEO_CACHE[key] = out
                return out
        out = ({"location": iso}, f"country: {iso} (could not resolve '{where}')", True)
        _GEO_CACHE[key] = out
        return out

    def search(self, what: str, where: str, country: str, pages: int, max_days_old: int | None) -> SearchResult:
        iso = country.upper()
        geo_params, scope, degraded = self._resolve_location(where, iso)
        params: dict[str, Any] = {"title": what, "sort_by": "relevance", "extra_fields": "description", "limit": 100, **geo_params}
        if max_days_old:
            params["max_age"] = f"{max_days_old}d"
        postings: list[dict[str, Any]] = []
        notes: list[str] = []
        cursor = None
        fetched = 0
        for _ in range(pages):
            page_params = dict(params, **({"cursor": cursor} if cursor else {}))
            try:
                body = get_json(f"{BASE}/jobs", page_params, self._headers())
            except ToolException as exc:
                if not postings:
                    raise
                notes.append(f"stopped after {fetched} page(s): {exc}")  # keep what we already have
                break
            data = body.get("data") or []
            postings += [normalise(r, country) for r in data]
            fetched += 1
            cursor = (body.get("pagination") or {}).get("next_page")
            if not data or not cursor:
                break
        return SearchResult(postings=postings, scope=scope, scope_degraded=degraded, pages_fetched=fetched, notes=notes)