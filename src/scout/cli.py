"""Command-line runner that handles the human-in-the-loop pauses.

    python -m scout.cli "Data Analyst, Bangalore"
    python -m scout.cli "Engineer, Texas" --save samples/ambiguous
    python -m scout.cli "Engineer, Texas" --approve-plan
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
from pathlib import Path
from typing import Callable

from langgraph.types import Command

from . import config
from .graph import build_graph


def check_env() -> list[str]:
    from .providers import get_provider

    return get_provider().missing_config()


def run(request: str, approve_plan: bool = False, ask: Callable[[str], str] = input, thread_id: str | None = None, say: Callable[[str], None] = print):
    """Drive the graph; whenever it pauses, ask the human and resume the SAME thread."""
    graph = build_graph()
    cfg = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}
    payload: object = {"request": request, "approve_plan": approve_plan}
    while True:
        result = graph.invoke(payload, cfg)
        pending = result.get("__interrupt__")
        if not pending:
            return result
        info = pending[0].value
        if info["type"] == "clarify":
            say("\nThe agent needs a bit more detail:")
            payload = Command(resume=[ask(f"  {i + 1}. {q}\n     > ") for i, q in enumerate(info["questions"])])
        else:  # approve_plan
            say("\nProposed search plan:\n" + json.dumps(info["plan"], indent=2))
            reply = ask("Press Enter to approve, or type comma-separated job titles to use instead:\n> ")
            payload = Command(resume=reply)


def save_outputs(result: dict, folder: str) -> None:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    enc = "utf-8"
    (out / "brief.json").write_text(
        json.dumps(result["brief"], indent=2, ensure_ascii=False), encoding=enc
    )
    (out / "brief.md").write_text(result["brief_markdown"], encoding=enc)
    qa = [
        {"question": q, "answer": a}
        for q, a in zip(result.get("questions_asked", []), result.get("answers_given", []))
    ]
    (out / "questions.json").write_text(
        json.dumps(
            {"clarifying_questions": qa, "note": "empty list = request was clear, no pause"},
            indent=2,
            ensure_ascii=False,
        ),
        encoding=enc,
    )
    ids = set(result.get("stats", {}).get("analysed_ids", []))
    (out / "postings_analysed.json").write_text(
        json.dumps(
            [p for p in result.get("postings", []) if p["id"] in ids],
            indent=2,
            ensure_ascii=False,
        ),
        encoding=enc,
    )
    (out / "trace.txt").write_text("\n".join(result.get("run_notes", [])), encoding=enc)


def make_ask(scripted: list[str]) -> Callable[[str], str]:
    """Use pre-supplied answers first (reproducible runs), then fall back to the keyboard."""
    it = iter(scripted)

    def ask(prompt: str) -> str:
        try:
            answer = next(it)
        except StopIteration:
            return input(prompt)
        print(f"{prompt}{answer}")
        return answer

    return ask


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Talent Market Scout Agent")
    ap.add_argument("request", help='e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--approve-plan", action="store_true", help="pause to approve/edit the search plan before fetching")
    ap.add_argument("--answer", action="append", default=[], help="pre-supplied answer(s) for non-interactive runs, in order")
    ap.add_argument("--save", metavar="DIR", help="write brief.json, brief.md, questions.json, trace.txt here")
    args = ap.parse_args(argv)

    if (missing := check_env()):
        print("Missing configuration:\n  - " + "\n  - ".join(missing) + "\nCopy .env.example to .env and fill it in.", file=sys.stderr)
        return 2

    result = run(args.request, args.approve_plan, ask=make_ask(args.answer))
    print("\n" + result["brief_markdown"])
    if args.save:
        save_outputs(result, args.save)
        print(f"\nSaved to {args.save}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
