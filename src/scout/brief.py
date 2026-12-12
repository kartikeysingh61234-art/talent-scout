"""Assembling the final brief: evidence pack -> (LLM prose) -> verified MarketBrief -> Markdown.

The LLM only drafts prose. Code then (1) overwrites every count/confidence tag from computed
stats, (2) builds the salary band from real pay data, (3) audits each insight for numbers that
are not in the evidence and swaps in a template sentence if it finds any.
"""
from __future__ import annotations

import re
from typing import Any

from . import stats as st
from .schemas import BriefDraft, HiringOutlook, Insight, MarketBrief, Recommendations, RunNotes

DIMENSIONS = ("demand", "compensation", "skills", "competition")


# --------------------------------------------------------------------------- evidence
def dimension_confidence(stats: dict[str, Any]) -> dict[str, dict[str, Any]]:
    n = stats["n_analysed"]
    pay = stats["salary"]["disclosed"]
    return {
        "demand": {"n": n, "tag": st.confidence_for(n)},
        "compensation": {"n": pay.get("n", 0), "tag": st.confidence_for(pay.get("n", 0), pay.get("relative_spread"))},
        "skills": {"n": n, "tag": st.confidence_for(n)},
        "competition": {"n": n, "tag": st.confidence_for(n)},
    }


def build_caveats(state: dict[str, Any], stats: dict[str, Any]) -> list[str]:
    caveats = []
    n = stats["n_analysed"]
    pay = stats["salary"]
    if n < st.MEDIUM_MIN_N:
        caveats.append(f"Only {n} relevant postings analysed: treat all findings as directional.")
    if pay["disclosure_share"] < 0.3:
        caveats.append(f"Only {round(pay['disclosure_share'] * 100)}% of postings disclose pay; salary figures are less reliable.")
    if pay["disclosed"].get("n", 0) < 5:
        caveats.append("Fewer than 5 postings with disclosed pay: no reliable salary band.")
    if pay["converted_from_hourly"]:
        caveats.append(f"{pay['converted_from_hourly']} hourly rates were converted to annual (x2080 hours).")
    if pay.get("other_currency_excluded"):
        caveats.append(f"{pay['other_currency_excluded']} postings state pay in a different currency and were excluded (no FX conversion).")
    if stats.get("n_extraction_fallback"):
        caveats.append(f"Skill extraction used a keyword fallback for {stats['n_extraction_fallback']} postings (LLM output failed).")
    caveats.extend(state.get("assumptions", []))
    return caveats


def build_evidence_pack(state: dict[str, Any]) -> dict[str, Any]:
    stats = state["stats"]
    plan = state.get("search_plan", {})
    pay = stats["salary"]
    return {
        "role": state.get("role"),
        "location": state.get("location"),
        "search": {"titles": plan.get("title_variants"), "where": plan.get("where"), "max_days_old": plan.get("max_days_old")},
        "postings": {"fetched": stats["n_fetched"], "analysed": stats["n_analysed"]},
        "demand": stats["demand"],
        "compensation": {k: pay[k] for k in ("currency", "period", "n_postings", "disclosure_share", "disclosed", "including_predicted")},
        "skills": {"n_postings": stats["skills"]["n_postings"], "top": stats["skills"]["top"][:12]},
        "dimension_confidence": dimension_confidence(stats),
        "caveats": build_caveats(state, stats),
    }


# --------------------------------------------------------------------------- templates
def _pct(x: float | None) -> str:
    return f"{round((x or 0) * 100)}%"


def template_finding(dim: str, stats: dict[str, Any]) -> str:
    """Deterministic sentence per dimension: used as LLM fallback and as audit replacement."""
    d, pay, sk = stats["demand"], stats["salary"], stats["skills"]
    if dim == "demand":
        age = d.get("median_age_days")
        recent = d.get("share_posted_last_14d")
        extra = f" The median posting is {age} days old and {_pct(recent)} were posted in the last 14 days." if age is not None else ""
        return f"{stats['n_analysed']} relevant postings were analysed.{extra}"
    if dim == "compensation":
        p = pay["disclosed"]
        if p.get("n", 0) >= 1:
            return (
                f"{p['n']} postings ({_pct(pay['disclosure_share'])} of all) disclose pay: median {pay['currency']} {p['median']:,} per year, "
                f"middle 50% between {p['p25']:,} and {p['p75']:,}."
            )
        return "No postings disclosed pay, so no reliable salary band can be given."
    if dim == "skills":
        top = sk["top"][:3]
        if not top:
            return "No skills could be extracted from the postings."
        return "Most requested skills: " + ", ".join(f"{t['skill']} ({_pct(t['share'])})" for t in top) + "."
    emp = d["top_employers"]
    if not emp:
        return "Employer names were not available in the postings."
    return (
        f"{d['unique_employers']} employers are hiring; the top five account for {_pct(d['top5_employer_share'])} of postings "
        f"(largest: {emp[0]['employer']})."
    )


def template_draft(state: dict[str, Any], stats: dict[str, Any]) -> BriefDraft:
    conf = dimension_confidence(stats)
    insights = [
        Insight(dimension=dim, finding=template_finding(dim, stats), postings_behind=conf[dim]["n"], confidence=conf[dim]["tag"])
        for dim in DIMENSIONS
    ]
    n = stats["n_analysed"]
    return BriefDraft(
        summary=(
            f"Based on {n} relevant postings for {state.get('role')} in {state.get('location')}. "
            "This summary was generated from computed statistics only (LLM drafting unavailable)."
        ),
        insights=insights,
        suggested_title=state.get("role") or "",
        top_skills=[t["skill"] for t in stats["skills"]["top"][:8]],
        hiring_outlook=HiringOutlook(
            rating="Competitive", reason="Default rating: LLM judgement unavailable, so no stronger claim is made.", confidence="Low"
        ),
    )


# --------------------------------------------------------------------------- audit
def _evidence_numbers(obj: Any, out: set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.add(float(obj))
        if isinstance(obj, float) and 0 < obj <= 1:
            out.add(round(obj * 100, 1))
            out.add(float(round(obj * 100)))
    elif isinstance(obj, dict):
        for v in obj.values():
            _evidence_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _evidence_numbers(v, out)


_NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def unverified_numbers(text: str, evidence: dict[str, Any]) -> list[str]:
    """Numbers in `text` that cannot be found in the evidence (small counts and '14 days' are exempt)."""
    allowed: set[float] = set()
    _evidence_numbers(evidence, allowed)
    bad = []
    for m in _NUM.findall(text):
        x = float(m.replace(",", ""))
        if x == int(x) and (x <= 10 or x == 14):
            continue
        if not any(abs(x - v) <= max(0.06, 0.01 * abs(v)) for v in allowed):
            bad.append(m)
    return bad


# --------------------------------------------------------------------------- finalise
def salary_band(pay: dict[str, Any]) -> str:
    cur = pay["currency"]
    d, ip = pay["disclosed"], pay["including_predicted"]
    if d.get("n", 0) >= 5:
        return f"{cur} {d['p25']:,} – {d['p75']:,} per year (median {d['median']:,}; {d['n']} postings with disclosed pay)"
    if ip.get("n", 0) >= 5:
        return (
            f"{cur} {ip['p25']:,} – {ip['p75']:,} per year (median {ip['median']:,}); ESTIMATED: based on {ip['n']} postings "
            "including job-board predicted salaries, so low confidence"
        )
    return "Insufficient pay data to recommend a band"


def finalize_brief(draft: BriefDraft, state: dict[str, Any], evidence: dict[str, Any], notes: list[str]) -> MarketBrief:
    stats = state["stats"]
    conf = evidence["dimension_confidence"]

    insights: list[Insight] = []
    seen = set()
    for ins in draft.insights:
        bad = unverified_numbers(ins.finding, evidence)
        finding = ins.finding
        if bad:
            finding = template_finding(ins.dimension, stats)
            notes.append(f"Insight on {ins.dimension} contained numbers not in the evidence ({', '.join(bad)}); replaced with a computed sentence.")
        insights.append(
            Insight(dimension=ins.dimension, finding=finding, postings_behind=conf[ins.dimension]["n"], confidence=conf[ins.dimension]["tag"])
        )
        seen.add(ins.dimension)
    for dim in ("demand", "compensation", "skills"):  # these three are mandatory
        if dim not in seen:
            insights.append(Insight(dimension=dim, finding=template_finding(dim, stats), postings_behind=conf[dim]["n"], confidence=conf[dim]["tag"]))

    ranked = [t["skill"] for t in stats["skills"]["top"]]
    lower = {s.lower(): s for s in ranked}
    chosen = [lower[s.lower()] for s in draft.top_skills if s.lower() in lower]
    top_skills = (chosen if len(chosen) >= 3 else ranked)[:8]

    outlook = draft.hiring_outlook.model_copy(update={"confidence": conf["demand"]["tag"]})
    bad = unverified_numbers(outlook.reason, evidence)
    if bad:
        outlook = outlook.model_copy(update={"reason": "Inferred from posting volume, recency, employer concentration and pay spread (see insights)."})
        notes.append("Outlook reason contained unverified numbers; replaced with a generic reason.")
    bad = unverified_numbers(draft.summary, evidence)
    summary = draft.summary
    if bad:
        summary = f"Based on {stats['n_analysed']} relevant postings for {state.get('role')} in {state.get('location')}; see insights for details."
        notes.append("Summary contained unverified numbers; replaced.")

    return assemble(state, stats, evidence, summary, insights, draft.suggested_title or state.get("role", ""), top_skills, outlook)


def assemble(state, stats, evidence, summary, insights, title, top_skills, outlook) -> MarketBrief:
    analysed_ids = set(stats.get("analysed_ids", []))
    samples = [
        {"id": p["id"], "title": p["title"], "company": p["company"], "url": p["url"]}
        for p in state.get("postings", [])
        if p["id"] in analysed_ids
    ][:10]
    run_notes = RunNotes(
        questions_asked=state.get("questions_asked", []),
        answers_given=state.get("answers_given", []),
        postings_fetched=stats["n_fetched"],
        postings_analysed=stats["n_analysed"],
        searches_run=state.get("fetch_log", []),
        assumptions=list(state.get("assumptions", [])) + list(state.get("brief_notes", [])),
    )
    return MarketBrief(
        role=state.get("role") or "",
        location=state.get("location") or "",
        summary=summary,
        insights=insights,
        recommendations=Recommendations(suggested_title=title, salary_band=salary_band(stats["salary"]), top_skills=top_skills),
        hiring_outlook=outlook,
        run_notes=run_notes,
        evidence={"stats": {k: v for k, v in stats.items() if k != "analysed_ids"}, "sample_postings": samples},
    )


def no_data_brief(state: dict[str, Any], stats: dict[str, Any]) -> MarketBrief:
    outlook = HiringOutlook(
        rating="Hard to fill",
        reason="No usable postings were found, so this rating is a placeholder, not a finding.",
        confidence="Low",
    )
    insights = [
        Insight(dimension=d, finding="No relevant postings were found, so there is no evidence for this dimension.", postings_behind=0, confidence="Low")
        for d in ("demand", "compensation", "skills")
    ]
    return assemble(
        state, stats, {}, f"No relevant job postings were found for {state.get('role')} in {state.get('location')}. "
        "Check the run notes for the searches attempted.", insights, state.get("role") or "", [], outlook,
    )


# --------------------------------------------------------------------------- markdown
def render_markdown(b: MarketBrief) -> str:
    L = [f"# Talent Market Brief: {b.role}, {b.location}", "", "## Summary", b.summary, ""]
    L += [f"## Hiring outlook: {b.hiring_outlook.rating}", f"{b.hiring_outlook.reason} *(confidence: {b.hiring_outlook.confidence})*", ""]
    L += ["## Insights", ""]
    for i in b.insights:
        L.append(f"- **{i.dimension.title()}** · `{i.confidence}` · {i.postings_behind} postings: {i.finding}")
    L += ["", "## Recommendations", f"- **Suggested job title:** {b.recommendations.suggested_title}",
          f"- **Salary band:** {b.recommendations.salary_band}",
          f"- **Lead the job description with:** {', '.join(b.recommendations.top_skills) or 'n/a'}", ""]
    n = b.run_notes
    L += ["## Run notes", f"- Postings fetched: {n.postings_fetched}; analysed: {n.postings_analysed}"]
    if n.questions_asked:
        L.append("- Clarifying questions and answers:")
        for k, q in enumerate(n.questions_asked):
            a = n.answers_given[k] if k < len(n.answers_given) else "(no answer)"
            L.append(f"  - Q: {q}  \n    A: {a}")
    else:
        L.append("- Clarifying questions: none needed")
    if n.assumptions:
        L.append("- Assumptions and caveats:")
        L += [f"  - {a}" for a in n.assumptions]
    if n.searches_run:
        L.append("- Searches run:")
        L += [f"  - {s}" for s in n.searches_run]
    samples = b.evidence.get("sample_postings", [])
    if samples:
        L += ["", "## Sample source postings"]
        L += [f"- {s['title']} · {s['company']} · {s['url']}" for s in samples]
    L += ["", "*Confidence: High ≥ 30 postings behind a finding, Medium 10–29, Low < 10 (pay findings drop a level when the middle-50% band exceeds 60% of the median).*", ""]
    return "\n".join(L)
