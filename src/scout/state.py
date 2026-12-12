"""Typed graph state: the single source of truth every node reads/writes.

Field-by-field rationale is in the README ("State schema").
Fields annotated with a reducer (`operator.add`) are *appended to* by nodes instead of
overwritten; that is what lets parallel `analyse_batch` workers (Send API) merge results.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class ScoutState(TypedDict, total=False):
    # ---- 1. intake (what the user asked)
    request: str                      # raw text, plus clarification Q&A appended on resume
    role: str | None
    location: str | None
    country: str | None               # Adzuna country code
    seniority: str | None
    work_mode: str
    currency: str | None
    approve_plan: bool                # run config: enable the optional 2nd pause

    # ---- 2. human-in-the-loop
    is_clear: bool                    # drives the clarify-or-skip conditional edge
    questions: list[str]              # latest batch of questions shown to the user
    questions_asked: Annotated[list[str], operator.add]
    answers_given: Annotated[list[str], operator.add]
    clarify_rounds: int               # guards against infinite clarify loops

    # ---- 3. plan + gather
    search_plan: dict[str, Any]       # SearchPlan.model_dump()
    postings: list[dict[str, Any]]    # deduped, normalised postings (cumulative across retries)
    relevant_count: int               # drives the enough-postings-or-broaden edge
    retry_count: int                  # broadening retries used (max 2)
    fetch_log: Annotated[list[str], operator.add]   # every API call made, incl. failures

    # ---- 4. analysis (parallel workers append to `extractions`)
    analysis_ids: list[str]           # ids of postings chosen for analysis (set before fan-out)
    extractions: Annotated[list[dict[str, Any]], operator.add]
    stats: dict[str, Any]             # computed in plain Python from postings + extractions

    # ---- 5. output
    brief: dict[str, Any]             # MarketBrief.model_dump()
    brief_markdown: str
    assumptions: Annotated[list[str], operator.add]
    run_notes: Annotated[list[str], operator.add]   # human-readable trace of decisions
