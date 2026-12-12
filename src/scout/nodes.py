"""Graph nodes and the routing functions used by conditional edges.

Convention: a node returns only the state keys it changes. Routers are pure functions of
state (no LLM calls) so the control flow is deterministic and unit-testable.
"""
from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Send, interrupt

from . import brief as brief_mod
from . import config, llm, prompts, stats as st
from .schemas import BatchExtraction, BriefDraft, ParsedRequest, SearchPlan, TitleSuggestions
from .tools import dedupe_postings, search_jobs

GENERIC_ROLES = {
    "engineer", "developer", "manager", "analyst", "specialist", "consultant", "associate", "executive",
    "assistant", "officer", "administrator", "coordinator", "technician", "designer", "scientist", "lead",
}
APPROVE_WORDS = {"", "ok", "okay", "yes", "y", "approve", "approved", "go", "proceed"}

# Words that show a question already covers a topic, so the code does not ask it a second time.
ROLE_TOPIC_WORDS = ("title", "role", "kind of", "type of", "specialization", "specialisation", "profession", "field")
LOCATION_TOPIC_WORDS = ("city", "state", "country", "location", "where", "region", "area")


# =============================================================================== intake
def _already_asked(questions: list[str], topic_words: tuple[str, ...]) -> bool:
    """True if any existing question already covers this topic (avoids duplicate questions)."""
    return any(w in q.lower() for q in questions for w in topic_words)


def _parse(request: str, final_round: bool) -> tuple[dict[str, Any], list[str]]:
    """LLM reads the request; deterministic guardrails then override it where it is
    known to be unreliable (missing/generic role, missing or unsupported country)."""
    extra = (
        "FINAL ROUND: do not ask more questions. Choose the most common interpretation and list guesses in `assumptions`."
        if final_round else ""
    )
    parsed = llm.call_structured(
        ParsedRequest,
        [SystemMessage(prompts.PARSE_SYSTEM), HumanMessage(prompts.PARSE_USER.format(request=request, extra=extra))],
    )
    questions = [q for q in parsed.questions if q.strip()][:3]
    assumptions = list(parsed.assumptions)
    clear = parsed.is_clear
    role = (parsed.role or "").strip() or None
    location = (parsed.location or "").strip() or None
    country = (parsed.country or "").lower().strip() or None
    if country not in config.COUNTRY_CURRENCY:
        country = None

    def need(question: str, topic_words: tuple[str, ...]) -> None:
        nonlocal clear
        clear = False
        if _already_asked(questions, topic_words):  # the model already asked about this topic
            return
        if question not in questions and len(questions) < 3:
            questions.append(question)

    if not role:
        need("Which job title should we research?", ROLE_TOPIC_WORDS)
    elif role.lower() in GENERIC_ROLES:
        need(
            f"'{role}' is broad. Which specific kind of {role.lower()} (e.g. software, civil, mechanical, data)?",
            ROLE_TOPIC_WORDS,
        )
    if not location:
        need("Which location should we look at (city, state or country)?", LOCATION_TOPIC_WORDS)
    elif country is None:
        need(f"Which country is '{location}' in?", LOCATION_TOPIC_WORDS)

    if final_round and not clear:  # cannot ask any more: proceed on stated assumptions
        clear = True
        if not role:
            role = "Software Engineer"
            assumptions.append("No job title was given; assumed 'Software Engineer'.")
        elif role.lower() in GENERIC_ROLES:
            assumptions.append(f"Role '{role}' stayed generic after clarification; results may mix several professions.")
        if not location:
            location = "United States"
            assumptions.append("No location was given; assumed the United States (country-wide).")
        if country is None:
            country = "us"
            assumptions.append("Country could not be determined; assumed US.")
        questions = []
    if clear:
        questions = []

    currency = (parsed.currency or "").upper() or (config.COUNTRY_CURRENCY.get(country) if country else None)
    fields = {
        "role": role, "location": location, "country": country, "seniority": parsed.seniority,
        "work_mode": parsed.work_mode, "currency": currency, "is_clear": clear, "questions": questions,
    }
    return fields, assumptions


def intake(state: dict[str, Any]) -> dict[str, Any]:
    """Step 1: read the request into typed state and decide if it is clear."""
    final = state.get("clarify_rounds", 0) >= config.MAX_CLARIFY_ROUNDS
    fields, assumptions = _parse(state["request"], final)
    note = "Request is clear; no clarification needed." if fields["is_clear"] else f"Request is ambiguous; will ask {len(fields['questions'])} question(s)."
    return {
        **fields,
        "clarify_rounds": state.get("clarify_rounds", 0),
        "retry_count": 0,
        "postings": [],
        "assumptions": assumptions,
        "run_notes": [f"intake: {note}"],
    }


def route_after_intake(state: dict[str, Any]) -> str:
    """Decision 1: clarify or skip."""
    return "plan" if state.get("is_clear") else "clarify"


# =============================================================================== clarify (human in the loop)
def _normalise_answers(raw: Any, n_questions: int) -> list[str]:
    if isinstance(raw, dict):
        raw = list(raw.values())
    if isinstance(raw, str):
        raw = [raw]
    answers = [str(a).strip() for a in (raw or [])]
    return (answers + [""] * n_questions)[: max(n_questions, len(answers))]


def clarify(state: dict[str, Any]) -> dict[str, Any]:
    """Step 2: PAUSE the graph, show the user the questions, resume with their answers.

    `interrupt()` raises a GraphInterrupt on first execution; the checkpointer saves state. When
    the caller invokes the graph with `Command(resume=...)` on the same thread, this node
    re-runs from the top and `interrupt()` returns the resume value instead of raising. That is why
    nothing with side effects may come before the interrupt() call.
    """
    questions = state["questions"]
    raw = interrupt({"type": "clarify", "round": state.get("clarify_rounds", 0) + 1, "questions": questions})

    answers = _normalise_answers(raw, len(questions))
    qa_text = "\n".join(f"Q: {q}\nA: {a or '(no answer)'}" for q, a in zip(questions, answers))
    request = f"{state['request']}\n\nClarifications:\n{qa_text}"
    rounds = state.get("clarify_rounds", 0) + 1
    fields, assumptions = _parse(request, final_round=rounds >= config.MAX_CLARIFY_ROUNDS)
    return {
        **fields,
        "request": request,
        "clarify_rounds": rounds,
        "questions_asked": list(questions),
        "answers_given": answers,
        "assumptions": assumptions,
        "run_notes": [f"clarify round {rounds}: {len(questions)} question(s) answered; request is now {'clear' if fields['is_clear'] else 'still unclear'}."],
    }


def route_after_clarify(state: dict[str, Any]) -> str:
    """Loop back to ask again only while unclear; the final round forces is_clear=True, so it terminates."""
    return "plan" if state.get("is_clear") else "clarify"


# =============================================================================== plan
def plan(state: dict[str, Any]) -> dict[str, Any]:
    """Step 3a: draft the search plan (title variants, location, date range, target)."""
    p = llm.call_structured(
        SearchPlan,
        [SystemMessage(prompts.PLAN_SYSTEM), HumanMessage(prompts.PLAN_USER.format(
            role=state["role"], seniority=state.get("seniority") or "any", location=state["location"],
            country=state["country"], work_mode=state.get("work_mode", "any"), request=state["request"]))],
    )
    variants = [v.strip() for v in p.title_variants if v.strip()]
    if state["role"].lower() not in {v.lower() for v in variants}:
        variants.insert(0, state["role"])
    if state.get("seniority") and state["seniority"].lower() not in state["role"].lower():
        variants.insert(0, f"{state['seniority']} {state['role']}")
    plan_dict = p.model_copy(update={
        "title_variants": variants[:4], "where": state["location"], "country": state["country"],
    }).model_dump()
    return {"search_plan": plan_dict, "run_notes": [f"plan: titles={plan_dict['title_variants']} where='{plan_dict['where']}' days={plan_dict['max_days_old']}"]}


def route_after_plan(state: dict[str, Any]) -> str:
    return "approve_plan" if state.get("approve_plan") else "fetch"


def approve_plan(state: dict[str, Any]) -> dict[str, Any]:
    """Optional 2nd pause: user approves or edits the plan before any API call is made."""
    decision = interrupt({"type": "approve_plan", "plan": state["search_plan"]})
    plan_dict = dict(state["search_plan"])
    note = "plan approved unchanged by user."
    if isinstance(decision, dict):
        for key in ("title_variants", "where", "max_days_old", "target_postings"):
            if key in decision and decision[key] not in (None, ""):
                plan_dict[key] = decision[key]
        note = f"plan edited by user: {sorted(decision)}"
    elif isinstance(decision, str) and decision.strip().lower() not in APPROVE_WORDS:
        plan_dict["title_variants"] = [t.strip() for t in decision.split(",") if t.strip()][:4]
        note = f"plan edited by user: titles={plan_dict['title_variants']}"
    plan_dict = SearchPlan.model_validate(plan_dict).model_dump()  # reject bad edits early
    return {"search_plan": plan_dict, "run_notes": [f"approve_plan: {note}"]}


# =============================================================================== fetch (tool calling)
def _run_tool_call(call: dict[str, Any]) -> tuple[ToolMessage, list[dict[str, Any]], str, bool]:
    """Execute one model-requested tool call. Returns (message, postings, log line, location_unresolved)."""
    args = call.get("args", {})
    label = ", ".join(f"{k}={v!r}" for k, v in args.items() if k in ("what", "where", "country", "pages", "max_days_old"))
    try:
        msg = search_jobs.invoke(call)  # a ToolCall dict in -> ToolMessage out (content + artifact)
    except Exception as exc:  # e.g. the model passed invalid args; never crash the run
        msg = ToolMessage(content=f"Tool call failed: {exc}", tool_call_id=call["id"], status="error")
    artifact = msg.artifact if isinstance(getattr(msg, "artifact", None), dict) else {}
    postings = artifact.get("postings", [])
    failed = getattr(msg, "status", "success") == "error" or str(msg.content).startswith(("Jobs API", "Unsupported", "Missing", "Tool call failed"))
    line = f"search_jobs({label}) -> " + (f"{len(postings)} postings [{artifact.get('scope', '')}]" if not failed else f"ERROR: {str(msg.content)[:140]}")
    return msg, postings, line, bool(artifact.get("scope_degraded"))


def fetch(state: dict[str, Any]) -> dict[str, Any]:
    """Step 3b: the MODEL decides which tool calls to make; we execute them, collect the
    full postings from the tool artifacts, then dedupe against everything fetched so far."""
    plan_dict = state["search_plan"]
    model = llm.get_tool_model()
    retry = state.get("retry_count", 0)
    broaden_note = f"This is broadening attempt {retry}: the previous search returned too few relevant postings." if retry else ""
    messages = [
        SystemMessage(prompts.FETCH_SYSTEM),
        HumanMessage(prompts.FETCH_USER.format(
            plan=json.dumps(plan_dict), have=len(state.get("postings", [])),
            log="\n".join(state.get("fetch_log", [])[-8:]) or "(none)", broaden_note=broaden_note)),
    ]
    collected: list[dict[str, Any]] = []
    log: list[str] = []
    unresolved = False
    calls_made = 0
    max_calls = config.MAX_TOOL_STEPS * 2

    for _ in range(config.MAX_TOOL_STEPS):
        ai = model.invoke(messages)
        messages.append(ai)
        calls = getattr(ai, "tool_calls", None) or []
        if not calls:
            break
        for call in calls:
            if calls_made >= max_calls:
                messages.append(ToolMessage(content="Call budget exhausted.", tool_call_id=call["id"], status="error"))
                continue
            msg, found, line, degraded = _run_tool_call(call)
            messages.append(msg)
            collected.extend(found)
            unresolved = unresolved or degraded
            log.append(line)
            calls_made += 1
        if calls_made >= max_calls:
            break

    if calls_made == 0:  # the model skipped the tool: fall back to one deterministic call per title variant
        log.append("model made no tool calls; falling back to a deterministic search per title variant")
        for i, title in enumerate(plan_dict["title_variants"]):
            call = {"name": "search_jobs", "id": f"fallback-{retry}-{i}", "type": "tool_call", "args": {
                "what": title, "where": plan_dict["where"], "country": plan_dict["country"],
                "pages": max(1, -(-plan_dict["target_postings"] // 20)), "max_days_old": plan_dict["max_days_old"]}}
            _, found, line, degraded = _run_tool_call(call)
            collected.extend(found)
            unresolved = unresolved or degraded
            log.append(line)

    merged = dedupe_postings(list(state.get("postings", [])) + collected)
    relevant = sum(st.is_relevant_title(p["title"], plan_dict["title_variants"]) for p in merged)
    update: dict[str, Any] = {
        "postings": merged,
        "relevant_count": relevant,
        "fetch_log": log,
        "run_notes": [f"fetch: +{len(collected)} raw, {len(merged)} unique after dedupe, {relevant} title-relevant."],
    }
    note = f"Location '{plan_dict['where']}' could not be resolved to a city or state by the jobs API, so that search was country-wide."
    if unresolved and plan_dict["where"] and note not in state.get("assumptions", []):
        update["assumptions"] = [note]
    return update


def route_after_fetch(state: dict[str, Any]) -> str:
    """Decision 2: enough postings, or broaden and fetch again (at most MAX_BROADEN_RETRIES times)."""
    too_few = state.get("relevant_count", 0) < config.MIN_RELEVANT_POSTINGS
    if too_few and state.get("retry_count", 0) < config.MAX_BROADEN_RETRIES:
        return "broaden"
    return "prepare_analysis"


def broaden(state: dict[str, Any]) -> dict[str, Any]:
    """Widen the search. Attempt 1: longer date window + synonym titles. Attempt 2: also drop the
    local-area restriction (country-wide). Every widening is recorded as an assumption."""
    attempt = state.get("retry_count", 0) + 1
    plan_dict = dict(state["search_plan"])
    variants = list(plan_dict["title_variants"])
    try:
        sugg = llm.call_structured(TitleSuggestions, [SystemMessage(prompts.BROADEN_SYSTEM), HumanMessage(
            f"Role: {state['role']}\nAlready tried: {variants}")])
        for t in sugg.titles:
            if t.strip() and t.lower() not in {v.lower() for v in variants} and len(variants) < 6:
                variants.append(t.strip())
    except Exception:
        pass  # synonyms are a bonus; the deterministic widening below still happens
    plan_dict["title_variants"] = variants
    plan_dict["max_days_old"] = min(max(plan_dict["max_days_old"] * 2, 60), 90) if attempt == 1 else 90
    msgs = [f"Search broadened (attempt {attempt}): date window now {plan_dict['max_days_old']} days, titles {variants}."]
    if attempt >= 2 and plan_dict["where"]:
        msgs.append(
            f"Location widened from '{plan_dict['where']}' to country-wide ('{plan_dict['country']}') because too few local postings were found; "
            "figures describe the national market, not just the requested location."
        )
        plan_dict["where"] = ""
    return {"search_plan": plan_dict, "retry_count": attempt, "assumptions": msgs, "run_notes": [f"broaden: {m}" for m in msgs]}


# =============================================================================== analyse (parallel via Send)
def prepare_analysis(state: dict[str, Any]) -> dict[str, Any]:
    """Choose which postings go to the LLM: title-relevant ones, or everything if too few
    pass the title filter (the LLM's own relevance flag then decides). Cap total cost."""
    variants = state["search_plan"]["title_variants"]
    postings = state.get("postings", [])
    relevant = [p for p in postings if st.is_relevant_title(p["title"], variants)]
    pool = relevant if len(relevant) >= config.MIN_RELEVANT_POSTINGS else postings
    notes = []
    if len(pool) > config.MAX_POSTINGS_ANALYSED:
        notes.append(f"{len(pool)} postings found; analysing the first {config.MAX_POSTINGS_ANALYSED} to bound cost.")
        pool = pool[: config.MAX_POSTINGS_ANALYSED]
    notes.append(f"prepare_analysis: {len(pool)} postings selected for analysis.")
    return {"analysis_ids": [p["id"] for p in pool], "run_notes": notes}


def fan_out(state: dict[str, Any]):
    """Conditional edge that returns one Send per batch: LangGraph runs the workers in parallel,
    and the `extractions` reducer merges their outputs. Handles any volume (> 200 postings)."""
    ids = set(state.get("analysis_ids", []))
    pool = [p for p in state.get("postings", []) if p["id"] in ids]
    if not pool:
        return "aggregate"
    size = config.BATCH_SIZE
    return [
        Send("analyse_batch", {"batch": pool[i : i + size], "batch_idx": i // size, "role": state["role"]})
        for i in range(0, len(pool), size)
    ]


def analyse_batch(payload: dict[str, Any]) -> dict[str, Any]:
    """Worker: extract skills + relevance for one batch. If the LLM fails or omits a posting,
    a keyword fallback fills in so the batch never poisons the run."""
    batch, idx = payload["batch"], payload["batch_idx"]
    text = "\n\n".join(f"[id={p['id']}] {p['title']} | {p['company']}\n{_excerpt(p['description'])}" for p in batch)
    by_id: dict[str, dict[str, Any]] = {}
    note = f"batch {idx}: {len(batch)} postings analysed by LLM."
    try:
        out = llm.call_structured(
            BatchExtraction,
            [SystemMessage(prompts.EXTRACT_SYSTEM.format(role=payload["role"])), HumanMessage(text)],
        )
        valid = {p["id"] for p in batch}
        for item in out.items:
            if item.id in valid and item.id not in by_id:
                by_id[item.id] = {"id": item.id, "is_relevant": item.is_relevant, "skills": item.skills, "source": "llm"}
    except Exception as exc:
        note = f"batch {idx}: LLM extraction failed ({type(exc).__name__}); used keyword fallback."
    missing = [p for p in batch if p["id"] not in by_id]
    for p in missing:
        by_id[p["id"]] = {"id": p["id"], "is_relevant": True, "skills": st.fallback_skills(p["description"]), "source": "fallback"}
    if missing and "failed" not in note:
        note += f" {len(missing)} omitted by the model; keyword fallback used."
    return {"extractions": list(by_id.values()), "run_notes": [note]}


def aggregate(state: dict[str, Any]) -> dict[str, Any]:
    """Merge worker output and compute ALL statistics in plain Python (no LLM arithmetic)."""
    by_id = {p["id"]: p for p in state.get("postings", [])}
    ext = {}
    for e in state.get("extractions", []):
        ext.setdefault(e["id"], e)
    analysed = [by_id[i] for i in state.get("analysis_ids", []) if i in by_id and ext.get(i, {"is_relevant": True})["is_relevant"]]
    dropped = len(state.get("analysis_ids", [])) - len(analysed)
    currency = config.COUNTRY_CURRENCY.get(state.get("country") or "", state.get("currency") or "USD")
    notes, assumptions = [f"aggregate: {len(analysed)} relevant postings after LLM relevance check ({dropped} dropped as off-topic)."], []
    if state.get("currency") and state["currency"] != currency:
        assumptions.append(
            f"Pay reported in {currency} (the market's currency); no FX conversion to the requested {state['currency']} is performed."
        )
    stats = {
        "n_fetched": len(state.get("postings", [])),
        "n_analysed": len(analysed),
        "n_dropped_offtopic": dropped,
        "n_extraction_fallback": sum(1 for p in analysed if ext.get(p["id"], {}).get("source") == "fallback"),
        "analysed_ids": [p["id"] for p in analysed],
        "demand": st.demand_summary(analysed),
        "salary": st.salary_summary(analysed, currency),
        "skills": st.skills_summary({p["id"]: ext.get(p["id"], {}).get("skills", []) for p in analysed}),
    }
    return {"stats": stats, "assumptions": assumptions, "run_notes": notes}


# =============================================================================== write brief
def write_brief(state: dict[str, Any]) -> dict[str, Any]:
    """Step 5: LLM drafts prose from an evidence pack; code verifies and assembles the brief."""
    stats = state["stats"]
    if stats["n_analysed"] == 0:
        b = brief_mod.no_data_brief(state, stats)
        return {"brief": b.model_dump(), "brief_markdown": brief_mod.render_markdown(b), "run_notes": ["write_brief: no data; produced a no-data brief."]}

    evidence = brief_mod.build_evidence_pack(state)
    notes: list[str] = []
    try:
        draft = llm.call_structured(BriefDraft, [
            SystemMessage(prompts.BRIEF_SYSTEM),
            HumanMessage(prompts.BRIEF_USER.format(role=state["role"], location=state["location"], evidence=json.dumps(evidence, indent=1))),
        ])
    except Exception as exc:
        notes.append(f"LLM brief drafting failed ({type(exc).__name__}); brief built from computed statistics only.")
        draft = brief_mod.template_draft(state, stats)
    b = brief_mod.finalize_brief(draft, {**state, "brief_notes": notes}, evidence, notes)
    return {"brief": b.model_dump(), "brief_markdown": brief_mod.render_markdown(b), "run_notes": ["write_brief: brief generated and verified."] + notes}

def _excerpt(text: str, limit: int = 2200) -> str:
    """Keep the start of a long posting plus the part after a requirements-style heading,
    because skills usually live there, not in the company intro."""
    import re

    if len(text) <= limit:
        return text
    m = re.search(
        r"(requirements?|qualifications?|what you.?ll (?:bring|need)|must[- ]have|key skills|technical skills|you have|about you)",
        text[300:], re.I,
    )
    if not m:
        return text[:limit]
    start = 300 + m.start()
    return text[:300] + " ... " + text[start : start + limit - 305]
