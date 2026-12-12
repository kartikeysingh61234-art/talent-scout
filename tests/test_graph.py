import math

import httpx
from langgraph.types import Command

from scout import config
from scout.graph import build_graph


def run_until_done(request, answers=(), approve_plan=False, thread="t1", plan_reply=""):
    """Mimic the CLI loop: invoke, and on each interrupt resume the same thread."""
    graph = build_graph()
    cfg = {"configurable": {"thread_id": thread}}
    payload = {"request": request, "approve_plan": approve_plan}
    answers = iter(answers)
    pauses = []
    while True:
        result = graph.invoke(payload, cfg)
        pending = result.get("__interrupt__")
        if not pending:
            return result, pauses
        info = pending[0].value
        pauses.append(info)
        payload = Command(resume=plan_reply if info["type"] == "approve_plan" else next(answers))


def test_clear_request_skips_the_pause(world):
    result, pauses = run_until_done("Data Analyst, Bangalore")
    assert pauses == []
    brief = result["brief"]
    assert brief["run_notes"]["questions_asked"] == []
    assert brief["hiring_outlook"]["rating"] in {"Favourable", "Competitive", "Hard to fill"}
    assert result["retry_count"] == 0
    assert "Postgres" not in str(brief["recommendations"]["top_skills"])  # variants merged to PostgreSQL


def test_every_number_comes_from_computed_stats(world):
    result, _ = run_until_done("Data Analyst, Bangalore")
    stats, brief = result["stats"], result["brief"]
    n = stats["n_analysed"]
    top = {t["skill"]: t for t in stats["skills"]["top"]}
    # each fake posting lists SQL once -> counted once per posting, Postgres/PostgreSQL merged into one skill
    assert top["SQL"]["postings"] == n and top["PostgreSQL"]["postings"] == n
    assert brief["run_notes"]["postings_analysed"] == n
    # LLM claimed postings_behind=999 and confidence High everywhere: code must override both
    for ins in brief["insights"]:
        assert ins["postings_behind"] in {n, stats["salary"]["disclosed"]["n"]}
    comp = next(i for i in brief["insights"] if i["dimension"] == "compensation")
    assert comp["postings_behind"] == stats["salary"]["disclosed"]["n"]
    # salary band is built from real pay, not from the model
    assert str(f"{stats['salary']['disclosed']['median']:,}") in brief["recommendations"]["salary_band"]
    # the model proposed "Rust", which no posting mentions: it must be dropped
    assert "Rust" not in brief["recommendations"]["top_skills"]


def test_fabricated_number_is_caught_and_replaced(world):
    world.fabricate_number = True
    result, _ = run_until_done("Data Analyst, Bangalore")
    comp = next(i for i in result["brief"]["insights"] if i["dimension"] == "compensation")
    assert "987654" not in comp["finding"]
    assert any("not in the evidence" in a for a in result["brief"]["run_notes"]["assumptions"])


def test_ambiguous_request_pauses_then_resumes_on_same_thread(world):
    graph = build_graph()
    cfg = {"configurable": {"thread_id": "amb"}}
    first = graph.invoke({"request": "Engineer, Texas"}, cfg)
    info = first["__interrupt__"][0].value
    assert info["type"] == "clarify" and 1 <= len(info["questions"]) <= 3
    assert "brief" not in first                                  # paused BEFORE fetching anything
    assert world.fetch_calls == 0
    snapshot = graph.get_state(cfg)
    assert snapshot.next == ("clarify",)                         # parked at the clarify node
    final = graph.invoke(Command(resume=["software", "Austin"]), cfg)
    assert "__interrupt__" not in final
    notes = final["brief"]["run_notes"]
    assert notes["questions_asked"] == info["questions"]
    # answers stay aligned 1:1 with questions; an unanswered question is recorded as ""
    assert notes["answers_given"] == ["software", "Austin", ""]
    assert final["role"] == "Software Engineer"


def test_vague_answers_terminate_with_assumptions_not_a_loop(world):
    result, pauses = run_until_done("Engineer, Texas", answers=["idk", "any", "whatever"])
    assert len(pauses) <= config.MAX_CLARIFY_ROUNDS
    assert result["brief"] and any("generic" in a or "Guessed" in a for a in result["brief"]["run_notes"]["assumptions"])


def test_too_few_postings_broadens_at_most_twice_then_continues(world):
    world.n_results = 4                      # always too few
    result, _ = run_until_done("Data Analyst, Bangalore")
    assert result["retry_count"] == config.MAX_BROADEN_RETRIES == 2
    assumptions = result["brief"]["run_notes"]["assumptions"]
    assert any("country-wide" in a for a in assumptions)         # told the reader the scope changed
    assert result["brief"]["run_notes"]["postings_analysed"] > 0  # continued with what it had


def test_broadening_recovers_when_wider_search_has_data(world):
    world.local_only_n = 3                   # local search thin; country-wide search is rich
    result, _ = run_until_done("Data Analyst, Bangalore")
    assert result["retry_count"] == 2
    assert result["relevant_count"] >= config.MIN_RELEVANT_POSTINGS


def test_large_volume_is_batched(world, monkeypatch):
    monkeypatch.setattr(config, "MAX_POSTINGS_ANALYSED", 1000)
    world.n_results, world.pages = 250, 10   # 10 pages x 20 per title x 2 titles = 400 unique postings (> 200)
    result, _ = run_until_done("Data Analyst, Bangalore")
    n = result["stats"]["n_analysed"]
    assert n == 400
    batches = [x for x in result["run_notes"] if x.startswith("batch")]
    assert len(batches) == math.ceil(n / config.BATCH_SIZE)


def test_cost_cap_limits_analysed_postings(world, monkeypatch):
    monkeypatch.setattr(config, "MAX_POSTINGS_ANALYSED", 100)
    world.n_results, world.pages = 250, 10
    result, _ = run_until_done("Data Analyst, Bangalore")
    assert result["stats"]["n_analysed"] == config.MAX_POSTINGS_ANALYSED
    assert any("to bound cost" in n for n in result["run_notes"])


def test_api_timeouts_do_not_crash(world):
    world.http_error = httpx.ReadTimeout("slow")
    result, _ = run_until_done("Data Analyst, Bangalore")
    assert result["brief"]["run_notes"]["postings_analysed"] == 0
    assert "No relevant job postings" in result["brief"]["summary"]
    assert any("ERROR" in line for line in result["brief"]["run_notes"]["searches_run"])


def test_malformed_llm_batch_output_falls_back_to_keywords(world):
    world.llm_batch_fails = True
    result, _ = run_until_done("Data Analyst, Bangalore")
    assert result["stats"]["n_extraction_fallback"] == result["stats"]["n_analysed"] > 0
    assert any("fallback" in c.lower() for c in result["brief"]["run_notes"]["assumptions"]) or result["brief"]["recommendations"]["top_skills"]


def test_model_that_skips_the_tool_triggers_deterministic_fallback(world):
    world.skip_tools = True
    result, _ = run_until_done("Data Analyst, Bangalore")
    assert any("falling back" in line for line in result["fetch_log"])
    assert result["stats"]["n_analysed"] > 0


def test_no_pay_data_yields_no_salary_band(world):
    world.pay_every = 10**9
    result, _ = run_until_done("Data Analyst, Bangalore")
    # i % huge == 0 only for i == 0, so almost nothing discloses pay
    assert result["stats"]["salary"]["disclosed"]["n"] < 5
    assert "Insufficient pay data" in result["brief"]["recommendations"]["salary_band"]


def test_plan_approval_pause_applies_user_edits(world):
    result, pauses = run_until_done("Data Analyst, Bangalore", approve_plan=True, plan_reply="BI Developer, Reporting Analyst")
    assert [p["type"] for p in pauses] == ["approve_plan"]
    assert result["search_plan"]["title_variants"] == ["BI Developer", "Reporting Analyst"]


def test_unresolvable_location_is_disclosed(world):
    world.geo_fail = True
    result, _ = run_until_done("Data Analyst, Bangalore")
    assert any("could not be resolved" in a for a in result["brief"]["run_notes"]["assumptions"])


def test_missing_api_key_gives_a_clear_error_not_a_crash(world, monkeypatch):
    monkeypatch.setattr(config, "CLEANJOBDATA_API_KEY", "")
    result, _ = run_until_done("Data Analyst, Bangalore")
    assert result["brief"]["run_notes"]["postings_analysed"] == 0
    assert any("Missing configuration" in line for line in result["brief"]["run_notes"]["searches_run"])
