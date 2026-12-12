# Sample runs

Run `bash scripts/make_samples.sh` (needs `.env` with a jobs-API key and an LLM key). It creates:

| Folder | Request | What it shows |
|---|---|---|
| `01_clear_data_analyst_bangalore/` | "Data Analyst, Bangalore" | A clear request that goes straight through; `questions.json` has an empty list. |
| `02_ambiguous_engineer_texas/` | "Engineer, Texas" | Triggers the clarifying pause; `questions.json` records each question and your answer. |

Each folder contains `brief.json`, `brief.md`, `questions.json`, `postings_analysed.json` (the raw postings behind every
number, so any figure can be recomputed) and `trace.txt` (the agent's decision log).

Commit the generated folders. Do not edit the briefs by hand.
