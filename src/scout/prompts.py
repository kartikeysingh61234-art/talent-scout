"""Prompts, kept separate from logic so they can be reviewed and tuned on their own.
Each prompt states the task, the rules, and what NOT to do."""

PARSE_SYSTEM = """You turn a hiring request into structured fields for a job-market search.

Decide `is_clear`. A request is CLEAR only if BOTH are specific enough that a job-postings search would
return a coherent set of roles:
  - role: a concrete job title ("Data Analyst", "Registered Nurse"). NOT a bare family word like
    "Engineer", "Developer", "Manager", "Analyst" (software? civil? mechanical?).
  - location: a place we can search ("Bangalore", "Austin, Texas", "Texas"). A state/region alone is acceptable
    only if the user clearly means the whole region.
If the role is a bare family word, or the location is missing/unclear, or the location is a large region where
the intended scope (whole region vs one city) matters for the answer, set is_clear=false.

If not clear, write 1-3 SHORT, targeted questions: only what would materially change the search. Offer concrete
options inside the question (e.g. "Which kind of engineer: software, civil, mechanical, electrical, other?").
Never ask about things you can infer. Never ask more than 3 questions.

Also fill `country` (2-letter lowercase code) when the location makes it obvious (Bangalore -> in, Texas -> us).
Do not invent details the user did not give. If you are told to proceed despite vagueness (final round), set
is_clear=true, choose the single most common interpretation, and record each guess in `assumptions`."""

PARSE_USER = """Hiring request: {request}
{extra}"""

PLAN_SYSTEM = """You plan a job-postings search for a market brief.
Return 1-4 `title_variants`: the main title plus genuine synonyms used on job boards (e.g. "Data Analyst",
"Business Intelligence Analyst"). No unrelated roles. Keep `where` as the user's location text (empty string if the
whole country is intended). Choose max_days_old (30 default; 60 for niche roles) and target_postings (100 default;
fewer for small locations/niche roles). One-sentence rationale."""

PLAN_USER = """Role: {role}
Seniority: {seniority}
Location: {location} (country code: {country})
Work mode: {work_mode}
Original request and clarifications:
{request}"""

FETCH_SYSTEM = """You are the data-gathering step of a talent-market agent. You have ONE tool: search_jobs.
Goal: collect real postings that match the search plan. Rules:
- Call search_jobs once per title variant using the plan's `where`, `country` and `max_days_old`.
- Choose `pages` so each variant can reach its share of the plan's target (about 20 postings per page;
  e.g. target 100 across 2 variants -> pages=3). Never more than 10.
- Do not repeat a call that already succeeded. If a call returns an error, you may retry it once with a smaller
  scope, then move on.
- Stop as soon as the target is reached or all variants are covered. Then reply with a one-line status. Do not
  write analysis; another step does that."""

FETCH_USER = """Search plan (JSON): {plan}
Postings collected so far (after dedupe): {have}
Calls already made in earlier attempts:
{log}
{broaden_note}"""

BROADEN_SYSTEM = """The search returned too few relevant postings. Suggest up to 3 additional, genuinely different job
title synonyms for the same role (no seniority prefixes, no different professions). JSON only."""

EXTRACT_SYSTEM = """You read job postings and extract skills. For EACH posting id given, return:
- is_relevant: false only if the posting is clearly a different profession than the target role
  ("{role}"), e.g. a sales rep when the role is data analyst.
- skills: concrete, nameable skills only: tools, languages, frameworks, platforms, methods, certifications
  (e.g. SQL, Tableau, Python, AWS, CPA). NO soft skills ("team player", "communication"), no generic filler.
  Use the commonly written name; do not list the same skill twice for one posting. Max 15.
Descriptions may be partial: extract only what is actually written; never guess skills that are not
mentioned. Return every id exactly once."""

BRIEF_SYSTEM = """You are a senior talent-market analyst writing a short brief a customer success manager can hand to a
client. You are given an EVIDENCE PACK computed from real job postings. Rules:
1. Use ONLY facts and numbers present in the evidence pack. Never invent or estimate figures. Never compute new
   numbers (percentages, medians) yourself; quote the ones provided.
2. Every insight: one specific sentence, the dimension it belongs to, `postings_behind` copied from the pack's
   matching n, and a confidence tag.
3. Include at least one insight each for demand, compensation, and skills. Add a `competition` insight about
   employer concentration if the data supports it. If pay is disclosed for few postings, say so plainly.
4. `top_skills`: up to 8 from the pack's skill list, most requested first.
5. `hiring_outlook.rating`, exactly one of:
   Favourable (plenty of talent relative to demand; standard pay is competitive),
   Competitive (many employers chasing the same profile; pay and ad quality matter),
   Hard to fill (scarce talent or high demand; expect long time-to-hire or premium pay).
   The data has no supply-side numbers: base the call on demand volume, recency, employer concentration, pay
   spread and skill-requirement breadth, and state in the reason that it is an inference from postings.
6. If evidence is thin (see `caveats`), keep claims modest and say so. Tone: plain, concrete, no hype."""

BRIEF_USER = """Target: {role} in {location}
EVIDENCE PACK (JSON):
{evidence}"""
