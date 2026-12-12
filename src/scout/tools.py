"""The jobs API exposed as a LangChain tool, bound to the model in the `fetch` node.

Design notes
------------
* The tool is provider-agnostic: it delegates to the provider chosen by JOBS_PROVIDER
  (CleanJobData by default, Adzuna optional), which returns one normalised posting schema.
* `response_format="content_and_artifact"`: the *model* sees only a compact summary (counts, a few
  titles), keeping its context small, while the *full* normalised postings travel as the
  ToolMessage artifact straight into graph state. The LLM decides how to call the tool (which
  title, how many pages, how many days back); it never has to retype posting data.
* All failure modes (rate limit, timeout, 5xx, bad args, missing key) become short error strings
  the model can react to, never an exception that kills the run. 429/5xx/timeouts are retried
  with exponential backoff first (see http.py).
"""
from __future__ import annotations

import hashlib
import re
from typing import Any

from langchain_core.tools import ToolException, tool
from pydantic import BaseModel, Field

from . import config
from .providers import get_provider


class SearchJobsInput(BaseModel):
    what: str = Field(description="Job title / keywords, e.g. 'data analyst'.")
    where: str = Field("", description="City or state/region, e.g. 'Bangalore' or 'Texas'. Empty string = whole country.")
    country: str = Field("us", description="Lowercase 2-letter country code, e.g. us, gb, in, au, ca.")
    pages: int = Field(
        1, ge=1, le=10,
        description="How many pages of results to pull for this title (about 20-50 postings per page). "
        "Use ceil(target / 20) to reach the plan's target for this title.",
    )
    max_days_old: int | None = Field(None, ge=1, le=365, description="Only postings newer than this many days.")


@tool(args_schema=SearchJobsInput, response_format="content_and_artifact")
def search_jobs(
    what: str, where: str = "", country: str = "us", pages: int = 1, max_days_old: int | None = None
) -> tuple[str, dict[str, Any]]:
    """Search real, current job postings. Returns a summary; the full postings are captured
    separately. Call it once per title variant; the same posting may appear under several
    variants, which is deduplicated afterwards."""
    country = country.lower().strip()
    if country not in config.COUNTRY_CURRENCY:
        raise ToolException(f"Unsupported country '{country}'. Supported: {', '.join(sorted(config.COUNTRY_CURRENCY))}.")
    provider = get_provider()
    if (missing := provider.missing_config()):
        raise ToolException("Missing configuration: " + "; ".join(missing))

    result = provider.search(what, where, country, pages, max_days_old)
    postings = result.postings
    with_pay = sum(1 for p in postings if p["salary_min"] or p["salary_max"])
    sample = "; ".join(p["title"] for p in postings[:4])
    summary = (
        f"OK: {len(postings)} postings from {result.pages_fetched} page(s) for what='{what}', scope=[{result.scope}], "
        f"country={country}. {with_pay} list a salary. Sample titles: {sample or 'none'}."
    )
    if result.scope_degraded:
        summary += " NOTE: the location could not be resolved, so this search was country-wide."
    if result.notes:
        summary += " " + " ".join(result.notes)
    if not postings:
        summary += " No results; do not request more pages for this title."
    return summary, {"postings": postings, "scope": result.scope, "scope_degraded": result.scope_degraded}


# ToolException -> error string returned to the model (instead of crashing the graph).
search_jobs.handle_tool_error = True


def dedupe_postings(postings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicates: same API id, or same (title, company, location) fingerprint.
    Job boards routinely list one vacancy under several ids."""
    seen_ids: set[str] = set()
    seen_fp: set[str] = set()
    out: list[dict[str, Any]] = []
    for p in postings:
        fp_src = "|".join(re.sub(r"\W+", " ", (p.get(k) or "").lower()).strip() for k in ("title", "company", "location"))
        fp = hashlib.md5(fp_src.encode()).hexdigest()
        if (p.get("id") and p["id"] in seen_ids) or fp in seen_fp:
            continue
        if p.get("id"):
            seen_ids.add(p["id"])
        seen_fp.add(fp)
        out.append(p)
    return out
