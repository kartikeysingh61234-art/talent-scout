"""Offline test harness: a scripted fake LLM + fake Adzuna HTTP layer.

Only the two LLM seams (`llm.call_structured`, `llm.get_tool_model`) and the HTTP seam
(`tools._http_get`) are patched. Graph, routing, interrupt/resume, the real @tool, dedupe,
stats and brief assembly all run for real.
"""
from __future__ import annotations

import json
import re

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage

from scout import config, llm, tools
from scout.schemas import (
    BatchExtraction, BriefDraft, HiringOutlook, Insight, ParsedRequest, PostingExtraction, SearchPlan, TitleSuggestions,
)

SKILLS_BY_KEYWORD = {"sql": "SQL", "postgres": "Postgres", "tableau": "Tableau", "excel": "Excel", "python": "Python"}


class World:
    """Mutable knobs a test can turn."""
    def __init__(self):
        self.n_results = 60                 # postings returned per distinct (what, where) query
        self.local_only_n = None            # if set, a non-empty `where` returns only this many
        self.http_error: Exception | None = None
        self.fetch_calls = 0
        self.llm_batch_fails = False
        self.fabricate_number = False
        self.skip_tools = False
        self.pay_every = 2                  # every k-th posting discloses pay
        self.geo_fail = False               # geo lookup finds nothing
        self.pages = None                   # override the number of pages the fake model asks for


def fake_job(world: World, title: str, scope: str, i: int, currency: str = "INR") -> dict:
    has_pay = i % world.pay_every == 0
    uid = f"{title}-{scope}-{i}".replace(" ", "_")
    return {
        "id": uid, "title": f"{title.title()} {'Senior ' if i % 3 == 0 else ''}".strip(),
        "company": {"name": f"Company {i}", "industry": "Software"},
        "locations": [{"is_primary": True, "display_label": scope or "Country"}],
        "description": "<p>We need <b>SQL</b> and " + ("Postgres" if i % 2 else "PostgreSQL") + " and Tableau. Python a plus.</p>",
        "published": "2026-12-01T09:00:00Z", "application_url": f"https://example.com/{uid}",
        "salary_min": (900000 + i * 10000) if has_pay else None, "salary_max": (1200000 + i * 10000) if has_pay else None,
        "salary_currency": currency if has_pay else None, "employment_type": "FULL_TIME", "experience_level": "MI",
    }


@pytest.fixture
def world(monkeypatch):
    w = World()
    monkeypatch.setattr(config, "JOBS_PROVIDER", "cleanjobdata")
    monkeypatch.setattr(config, "CLEANJOBDATA_API_KEY", "test-key")
    monkeypatch.setattr("time.sleep", lambda *_: None)
    from scout.providers import cleanjobdata
    cleanjobdata._GEO_CACHE.clear()

    def http_get(url, params, headers=None):
        w.fetch_calls += 1
        if w.http_error:
            raise w.http_error
        if url.endswith("/geo/suggest"):
            if w.geo_fail:
                return httpx.Response(200, json=[])
            q = params["q"]
            return httpx.Response(200, json=[
                {"kind": "city", "name": q, "display_label": f"{q}, IN", "city_id": 7, "country_code": "IN"},
                {"kind": "state" if q == "Texas" else "city", "name": q, "display_label": f"{q}, US", "state_id": 9, "city_id": 8, "country_code": "US"},
            ])
        local = "city_id" in params or "state_id" in params
        total = w.local_only_n if (w.local_only_n is not None and local) else w.n_results
        offset = int(params["cursor"][1:]) if params.get("cursor") else 0
        page = 20
        rows = [fake_job(w, params["title"], "local" if local else "national", i) for i in range(offset, min(offset + page, total))]
        nxt = f"o{offset + page}" if offset + page < total else None
        return httpx.Response(200, json={"data": rows, "pagination": {"limit": page, "next_page": nxt}, "meta": {}})

    monkeypatch.setattr("scout.http.http_get", http_get)

    def call_structured(schema, messages):
        text = "\n".join(str(m.content) for m in messages)
        if schema is ParsedRequest:
            req = text.split("Hiring request:", 1)[1]
            if "Clarifications:" in req:
                ans = req.split("A:")[1].split("\n")[0].strip().lower()
                if ans in {"idk", "any", "whatever"}:
                    if "FINAL ROUND" in text:
                        return ParsedRequest(role="Engineer", location="Texas", country="us", is_clear=True, assumptions=["Guessed software."])
                    return ParsedRequest(role="Engineer", location="Texas", country="us", is_clear=False, questions=["Which kind?"])
                return ParsedRequest(role="Software Engineer", location="Austin, Texas", country="us", is_clear=True)
            if req.strip().startswith("Engineer"):
                return ParsedRequest(role="Engineer", location="Texas", country="us", is_clear=False,
                                     questions=["Which kind of engineer?", "Whole state or one city?", "Seniority?", "A fourth?"][:3])
            if "Rare" in req:
                return ParsedRequest(role="Rare Role", location="Tiny Town", country="in", is_clear=True)
            return ParsedRequest(role="Data Analyst", location="Bangalore", country="in", is_clear=True)
        if schema is SearchPlan:
            role = re.search(r"Role: (.*)", text).group(1)
            return SearchPlan(title_variants=[role, f"{role} II"], where="x", country="in", max_days_old=30, target_postings=100)
        if schema is TitleSuggestions:
            return TitleSuggestions(titles=["Insights Analyst"])
        if schema is BatchExtraction:
            if world_ref.llm_batch_fails:
                raise ValueError("malformed output")
            ids = re.findall(r"\[id=([^\]]+)\]", text)
            return BatchExtraction(items=[PostingExtraction(id=i, is_relevant=True, skills=["SQL", "Postgres", "PostgreSQL", "Tableau"]) for i in ids])
        if schema is BriefDraft:
            ev = json.loads(text.split("EVIDENCE PACK (JSON):", 1)[1])
            conf = ev["dimension_confidence"]
            findings = {
                "demand": f"{ev['postings']['analysed']} postings analysed.",
                "compensation": "Median pay is 987654 per year." if world_ref.fabricate_number else "Pay is disclosed in some postings.",
                "skills": "SQL and PostgreSQL dominate.", "competition": "Employers are fragmented.",
            }
            return BriefDraft(
                summary="A busy market.", suggested_title="Data Analyst", top_skills=["SQL", "Rust"],
                insights=[Insight(dimension=d, finding=f, postings_behind=999, confidence="High") for d, f in findings.items()],
                hiring_outlook=HiringOutlook(rating="Competitive", reason="Many employers.", confidence="High"),
            )
        raise AssertionError(f"unexpected schema {schema}")

    world_ref = w
    monkeypatch.setattr(llm, "call_structured", call_structured)

    class FakeToolModel:
        def invoke(self, messages):
            if w.skip_tools or any(isinstance(m, ToolMessage) for m in messages):
                return AIMessage(content="done")
            plan = json.loads(re.search(r"Search plan \(JSON\): (\{.*\})", str(messages[1].content)).group(1))
            calls = [{"name": "search_jobs", "id": f"c{i}", "type": "tool_call", "args": {
                "what": t, "where": plan["where"], "country": plan["country"],
                "pages": w.pages or min(10, -(-plan["target_postings"] // 20)), "max_days_old": plan["max_days_old"]}}
                for i, t in enumerate(plan["title_variants"])]
            return AIMessage(content="", tool_calls=calls)

    monkeypatch.setattr(llm, "get_tool_model", lambda: FakeToolModel())
    return w
