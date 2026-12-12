# Talent Market Scout Agent

A human-in-the-loop AI agent, built with **LangGraph** and **LangChain**, that turns a hiring request
("Data Analyst, Bangalore") into an evidence-backed **talent market brief**: how many jobs are open, what
they pay, which skills employers want, and how hard the role will be to hire. Postings come from the
[CleanJobData](https://cleanjobdata.com) jobs API (free trial, no card). [Adzuna](https://developer.adzuna.com) is available as an alternative provider.

- **Pauses to ask the user** when the request is ambiguous ("Engineer, Texas"), then resumes on the same thread.
- **Every number is computed in plain Python** from real postings. The LLM reads postings and writes prose; it never does arithmetic.
- **Fails soft**: rate limits, timeouts, malformed LLM output, thin data and vague answers all produce a brief with caveats, not a crash.

## How it works

```mermaid
flowchart TD
  S([start]) --> I[intake<br/>parse request]
  I -->|clear| P[plan search]
  I -->|ambiguous| C[/clarify<br/>interrupt: ask 1-3 questions/]
  C -->|answers via Command resume| P
  C -.->|still unclear, rounds left| C
  P -->|optional| A[/approve_plan<br/>2nd interrupt/]
  P --> F
  A --> F[fetch<br/>model-driven search_jobs tool calls + dedupe]
  F -->|too few and retries left| B[broaden<br/>max 2]
  B --> F
  F -->|enough, or retries used up| PA[prepare_analysis]
  PA -->|Send x N batches| W[analyse_batch<br/>parallel workers]
  W --> AG[aggregate<br/>stats in Python]
  AG --> WB[write_brief<br/>structured output + verification]
  WB --> E([brief JSON + Markdown])
```

The two routing decisions are **conditional edges** (`route_after_intake`, `route_after_fetch` in `nodes.py`).
They are pure functions of state, with no LLM involved, so control flow is deterministic and unit-tested.

| Node | What it does |
|---|---|
| `intake` | LLM reads the request into a Pydantic `ParsedRequest`. Code guardrails then force a clarification if the role is missing or a bare family word ("Engineer") or the country is unknown. |
| `clarify` | `interrupt()` with 1-3 questions. On `Command(resume=answers)` it re-parses the request with the Q&A. Loops at most `MAX_CLARIFY_ROUNDS` (2); on the last round it proceeds on **recorded assumptions** instead of asking again. |
| `plan` | LLM proposes title variants, date window and target size (`SearchPlan`). Code pins location and country. |
| `approve_plan` | *Optional second pause* (`--approve-plan`): user approves or edits the plan before any API call. |
| `fetch` | The model, with `search_jobs` bound via `bind_tools`, decides which calls to make. Code executes them, collects full postings from the tool *artifacts*, dedupes. If the model makes no tool call, a deterministic fallback searches each title. |
| `broaden` | Attempt 1: wider date window + synonym titles. Attempt 2: also drop the local restriction (country-wide). Each widening is logged as an assumption and shown in the brief. |
| `prepare_analysis` | Selects title-relevant postings (or all if too few pass), capped at `MAX_POSTINGS_ANALYSED` to bound cost. |
| `analyse_batch` | **Send API**: one parallel worker per batch of `BATCH_SIZE` postings extracts skills and a relevance flag. Falls back to a keyword lexicon if the LLM output is malformed. |
| `aggregate` | Computes demand, pay and skill statistics in Python (`stats.py`). |
| `write_brief` | LLM drafts prose (`BriefDraft`) from an evidence pack; code overwrites counts and confidence, builds the salary band from real pay, audits every number and assembles the `MarketBrief`. |

## State schema (field by field)

Defined in `src/scout/state.py` as a `TypedDict`. Fields marked **(+)** use an `operator.add` reducer, so nodes *append* instead of overwrite; this is what lets parallel workers merge results safely.

| Field | Written by | Why it exists |
|---|---|---|
| `request` | caller, `clarify` | Raw text; the Q&A is appended on resume so re-parsing sees the whole conversation. |
| `role`, `location`, `country`, `seniority`, `work_mode`, `currency` | `intake`, `clarify` | The typed reading of the request; everything downstream uses these, not the raw text. |
| `approve_plan` | caller | Run config that switches on the second pause. |
| `is_clear` | `intake`, `clarify` | Drives the clarify-or-skip conditional edge. |
| `questions` | `intake`, `clarify` | Questions shown to the user during the pause. |
| `questions_asked` (+), `answers_given` (+) | `clarify` | Permanent record for the brief's run notes. |
| `clarify_rounds` | `clarify` | Guards against an endless clarification loop. |
| `search_plan` | `plan`, `approve_plan`, `broaden` | Title variants, location, date window, target. |
| `postings` | `fetch` | Deduped, normalised postings, cumulative across retries. |
| `relevant_count` | `fetch` | Drives the enough-postings-or-broaden edge. |
| `retry_count` | `intake`, `broaden` | Enforces "at most 2 retries". |
| `fetch_log` (+) | `fetch` | Every API call and its outcome, errors included. |
| `analysis_ids` | `prepare_analysis` | Which postings were sent for analysis (fan-out reads this). |
| `extractions` (+) | `analyse_batch` workers | Per-posting skills and relevance; the reducer merges parallel batches. |
| `stats` | `aggregate` | All computed numbers (demand, pay, skills). The single source for the brief. |
| `assumptions` (+) | several | Everything the agent assumed or widened; surfaced in the brief. |
| `run_notes` (+) | every node | Human-readable trace of decisions. |
| `brief`, `brief_markdown` | `write_brief` | Final outputs. |

## Setup

```bash
git clone https://github.com/kartikeysingh61234-art/talent-scout.git
cd talent-scout
python -m venv .venv
.venv\Scripts\activate            # Windows PowerShell. macOS/Linux: source .venv/bin/activate
pip install -e .                  # installs the package and its dependencies
copy .env.example .env            # Windows. macOS/Linux: cp .env.example .env  (then fill in the keys)
```

If `pip install -e .` does not pull in everything (for example `pytest` or `streamlit`), run `pip install -r requirements.txt`.

You need two keys in `.env`:

- **`CLEANJOBDATA_API_KEY`**: free 14-day trial, no card, at [cleanjobdata.com/signup](https://cleanjobdata.com/signup) (up to 300 requests/day and 20 jobs per request on the trial).
- **One LLM key**, for the provider you choose in `.env`: `ANTHROPIC_API_KEY` (default: `LLM_PROVIDER=anthropic`, `LLM_MODEL=claude-sonnet-5-5`), `GOOGLE_API_KEY` (`google_genai`, e.g. `gemini-3.5-flash-lite`) or `OPENAI_API_KEY` (`openai`). `.env.example` shows each option. The sample runs in `samples/` were generated with Gemini.

To use Adzuna instead of CleanJobData, set `JOBS_PROVIDER=adzuna` and its two keys (Adzuna asks for a billing card to activate full access).
Keys live only in `.env`, which is git-ignored.

## Run

```bash
python -m scout "Data Analyst, Bangalore"                        # clear: goes straight through
python -m scout "Engineer, Texas"                                # ambiguous: pauses and asks you
python -m scout "Engineer, Texas" --approve-plan                 # also pauses to approve the search plan
python -m scout "Data Analyst, Bangalore" --save samples/my_run  # write brief.json/.md, questions, trace
streamlit run app.py                                             # minimal web UI that handles the pauses
```

Put the request in quotes. Each run makes several LLM calls, so allow a minute or two.
To regenerate the two sample runs, use `--save samples/data-analyst-bangalore` and
`--approve-plan --save samples/engineer-texas` with the commands above
(`scripts/make_samples.sh` does the same on macOS/Linux or Git Bash; see `samples/README.md`).

## Tests

```bash
pytest -q --deselect tests/test_ui.py
```

The suite runs **offline**: a scripted fake LLM and a fake jobs-API HTTP layer (geo lookup, cursor pagination) are plugged into the two LLM seams and
the HTTP seam, while the real graph, interrupt/resume, `@tool`, dedupe, stats and brief assembly all run.
It covers: skipping the pause on a clear request, pause then resume on the same thread, vague answers terminating,
broadening at most twice, >200 postings being batched, the cost cap, API timeouts, malformed LLM output, a model
that skips the tool, no-salary data, the plan-approval pause and number auditing.
`tests/test_ui.py` also tests the Streamlit flow, but it timed out on Python 3.14 in my environment (see Known limitations), so it is deselected above.

## Key design decisions

- **LLM reads, Python counts.** Counts, medians, quartiles, disclosure share, top employers and skill tallies are
  computed deterministically (`stats.py`). The brief's `postings_behind` and confidence tags are overwritten from those
  numbers, the salary band comes from real pay data, and every number in LLM-written prose is audited against the
  evidence pack. A sentence containing a number not in the evidence is replaced by a computed one and the replacement is logged.
- **Tool artifacts keep context small.** The tool is provider-agnostic (`providers/`): each source is adapted to one posting schema. `search_jobs` uses `response_format="content_and_artifact"`: the model sees a short
  summary, while full postings flow into state out-of-band.
- **Salary hygiene.** One currency (the market's) and one period (annual). Hourly figures (below a per-currency threshold)
  are converted at 2,080 h/year. A provider's `salary_is_predicted` flag (Adzuna) is respected: *disclosed* pay drives the headline
  numbers; predicted pay is reported separately and flagged.
- **Pause design.** `interrupt()` re-runs its node from the top on resume, so nothing with side effects precedes it in `clarify`.
  Only the questions are shown; answers are re-parsed together with the original request.
- **Reliable LLM calls.** Structured output through Pydantic, up to 3 attempts on malformed output, an optional fallback model
  (`LLM_FALLBACK_*` in `.env`), and request timeouts so a dead connection fails instead of hanging.

### Confidence thresholds

| Tag | Rule | Reasoning |
|---|---|---|
| High | ≥ 30 postings behind the finding | About where a median or share stops swinging on one or two postings; safe to share. |
| Medium | 10-29 | Usable with a caveat. |
| Low | < 10 | Directional only. |

Pay findings drop one level if the middle-50% band is wider than 60% of the median (mixed seniority levels in one pool).
The outlook's confidence follows the demand evidence. Thresholds live in `stats.py` (`HIGH_MIN_N`, `MEDIUM_MIN_N`, `MAX_RELATIVE_SPREAD`).

## Known limitations

- **Pay is sparse and uneven.** In my sample runs pay was disclosed for about 3% of Bangalore postings (1 of 37) and about 29% of Austin postings (9 of 31), so the salary band is often based on few postings (or missing) and is tagged accordingly. Adzuna's *predicted* salaries, if you use that provider, are excluded from headline figures.
- **Confidence tags measure sample size, not signal strength.** A finding backed by 30+ analysed postings is tagged High even if the specific claim (for example, a top skill) appears in only a small share of them. Top skills in small samples can also be skewed by a few employers posting many similar roles.
- **Results vary between runs.** The LLM judges relevance and extracts skills, so two runs of the same request can analyse slightly different numbers of postings and rank skills differently.
- **Source skew.** CleanJobData indexes employer ATS and career sites, so it over-represents larger employers and under-represents small businesses and job-board-only postings; "top employers" and demand reflect that.
- **Mixed currencies and periods.** Postings state their own currency; those not matching the market currency are excluded (no FX conversion), and hourly values are detected by a threshold heuristic. Monthly salaries are not detected.
- **Location lookup can miss.** Locations are resolved to IDs through the provider's geo endpoint. A small alias map (`PLACE_ALIASES` in `providers/cleanjobdata.py`: Bangalore→Bengaluru, Bombay→Mumbai, Calcutta→Kolkata, Madras→Chennai) handles common old names. Other spellings can still fail, in which case the search goes country-wide and the brief says so.
- **Broadening trades precision for volume.** The second retry goes country-wide; the brief states this, but the numbers then describe a national market.
- **Hiring outlook is an inference.** The data has demand-side signals only (volume, recency, employer concentration, pay spread). There is no supply data, so the outlook says it is inferred.
- **Title-based relevance filter.** The pre-filter that drives broadening is a token-overlap heuristic; unusual synonyms can be counted as irrelevant until the LLM relevance pass.
- **Fingerprint dedupe can over-merge.** Two genuinely separate openings with the same title, company and location are treated as one.
- **Clarifying-question de-duplication is keyword-based.** Code-generated questions are skipped when the model already asked about the same topic, but unusual wording can slip through.
- **Network workaround.** On some networks a broken IPv6 route makes connections hang, so `llm.py` forces IPv4. This is a workaround, not a general fix.
- **UI test.** `tests/test_ui.py` (Streamlit `AppTest`) timed out on Python 3.14 in my environment. I verified the UI by hand. Use `pytest -q --deselect tests/test_ui.py`, or try Python 3.12.
- **Presentation rough edges.** Some shares print as decimals (0.452) instead of percentages.
- **Limited market list.** Only countries in `config.COUNTRY_CURRENCY` are supported; others trigger a clarifying question and, on the final round, a US assumption.
- **Trial expiry.** The CleanJobData trial lasts 14 days and allows one account per person.
- **MemorySaver is in-process.** A paused run is lost if the process restarts; swap in `SqliteSaver`/`PostgresSaver` for durability.

## Project layout

```
src/scout/
  state.py     typed graph state          schemas.py  Pydantic models (LLM + final brief)
  graph.py     StateGraph wiring          nodes.py    nodes + routing functions
  tools.py     jobs @tool + dedupe        stats.py    deterministic statistics
  providers/   CleanJobData + Adzuna      http.py     shared HTTP with retries
  brief.py     evidence pack, audit, Markdown       llm.py / prompts.py  model access, prompts
  cli.py       CLI that handles the pauses
app.py         Streamlit UI               tests/      offline test suite
samples/       two sample runs            docs/WRITEUP.md   one-page write-up
```