#!/usr/bin/env bash
# Creates a clean git history with meaningful commits. Run once from the repo root.
set -euo pipefail
cd "$(dirname "$0")/.."
if ls ./*Assessment*.pdf ./Joveo_*.pdf >/dev/null 2>&1; then echo "Remove the assessment PDF from this folder first."; exit 1; fi
[ -d .git ] || git init -q -b main
c() { msg="$1"; shift; git add -- "$@"; git commit -q -m "$msg"; echo "committed: $msg"; }

c "chore: project scaffold, config and env template" .gitignore .env.example requirements.txt pyproject.toml src/scout/__init__.py src/scout/config.py
c "feat: typed graph state and Pydantic schemas for structured output" src/scout/state.py src/scout/schemas.py
c "feat: jobs @tool with provider layer (CleanJobData, Adzuna), retries and dedupe" src/scout/tools.py src/scout/http.py src/scout/providers
c "feat: deterministic stats for demand, pay, skills and confidence tags" src/scout/stats.py
c "feat: provider-agnostic LLM access with retry/fallback, and prompts" src/scout/llm.py src/scout/prompts.py
c "feat: graph nodes with clarify interrupt, broaden loop and Send fan-out" src/scout/nodes.py
c "feat: evidence pack, number audit and Markdown brief rendering" src/scout/brief.py
c "feat: wire StateGraph with conditional edges and add CLI runner" src/scout/graph.py src/scout/cli.py src/scout/__main__.py
c "test: offline suite with fake LLM and fake jobs API for graph, stats, providers and edge cases" tests/conftest.py tests/test_stats.py tests/test_graph.py tests/test_providers.py
c "feat: Streamlit UI that handles clarify and plan-approval pauses" app.py tests/test_ui.py
c "docs: README, one-page write-up, sample-run script and demo materials" README.md docs scripts samples
git log --oneline
