"""Pydantic models. Every LLM output goes through one of these (no free-text parsing).

Two layers:
  * LLM-facing models (ParsedRequest, SearchPlan, BatchExtraction, BriefDraft):
    only what the model is good at, i.e. understanding text and writing prose.
  * MarketBrief: the final artefact. Numbers in it are filled in by Python from
    computed stats, never taken from the model, so every figure is traceable.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


# ----------------------------------------------------------------- intake / clarify
class ParsedRequest(BaseModel):
    """The model's reading of the hiring request."""

    role: str | None = Field(None, description="Specific job title, e.g. 'Data Analyst'. None if missing.")
    location: str | None = Field(None, description="City/region/country as the user meant it. None if missing.")
    country: str | None = Field(
        None, description="Lowercase 2-letter country code of the location (us, gb, in, au, ca, de, ...). None if unsure."
    )
    seniority: str | None = Field(None, description="junior / mid / senior / lead etc., only if stated.")
    work_mode: Literal["remote", "onsite", "hybrid", "any"] = "any"
    currency: str | None = Field(None, description="ISO currency code if the user asked for one, e.g. 'USD'.")
    is_clear: bool = Field(
        description="True only if role AND location are specific enough to run a meaningful job-postings search."
    )
    questions: list[str] = Field(
        default_factory=list,
        description="1-3 targeted clarifying questions. Empty if is_clear is true.",
        max_length=3,
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Assumptions made when the user's input stayed vague but we proceed anyway.",
    )


# ----------------------------------------------------------------- planning
class SearchPlan(BaseModel):
    title_variants: list[str] = Field(
        min_length=1, max_length=4, description="1-4 search titles: the main title plus common synonyms."
    )
    where: str = Field(description="Location string passed to the jobs API ('' means country-wide).")
    country: str = Field(description="Adzuna country code, lowercase.")
    max_days_old: int = Field(30, ge=1, le=365)
    target_postings: int = Field(100, ge=20, le=400)
    rationale: str = Field("", description="One sentence on why this plan.")


class TitleSuggestions(BaseModel):
    titles: list[str] = Field(default_factory=list, max_length=3)


# ----------------------------------------------------------------- analysis
class PostingExtraction(BaseModel):
    id: str
    is_relevant: bool = Field(description="False if the posting is clearly a different kind of job than the target role.")
    skills: list[str] = Field(
        default_factory=list,
        description="Concrete skills/tools/technologies/certifications named in the posting. Max 15. No soft-skill filler.",
        max_length=15,
    )


class BatchExtraction(BaseModel):
    items: list[PostingExtraction]


# ----------------------------------------------------------------- brief
class Insight(BaseModel):
    dimension: Literal["demand", "compensation", "skills", "competition"]
    finding: str = Field(description="One specific sentence that uses ONLY numbers from the evidence pack.")
    postings_behind: int = Field(ge=0, description="How many postings this finding is based on (from the evidence pack).")
    confidence: Confidence = Field(description="Your proposal; it is re-checked against thresholds in code.")


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str = Field(description="One line, grounded in the evidence pack.")
    confidence: Confidence = "Medium"


class BriefDraft(BaseModel):
    """What the LLM writes. Salary figures are NOT its job; code adds them."""

    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[Insight] = Field(min_length=3, max_length=8)
    suggested_title: str
    top_skills: list[str] = Field(max_length=8, description="Skills to lead the job description with, from the evidence pack.")
    hiring_outlook: HiringOutlook


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: str = Field(description="Median-centred band from real disclosed pay, or 'Insufficient pay data'.")
    top_skills: list[str]


class RunNotes(BaseModel):
    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_analysed: int = 0
    searches_run: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    evidence: dict = Field(default_factory=dict, description="Computed stats + sample postings behind every number.")
