"""For each ripgrep answer, find where retrieval put the gold evidence.

Usage: uv run python scripts/diagnose_retrieval.py evals/runs/<ripgrep run>.jsonl

It re-runs the record's own patterns with no slot limit and reports the position
of the first snippet that overlaps a gold span:
  shown     - position <= 8: the evidence was in front of the model
  ranking   - a pattern matched gold, but at position > 8 (crowded out)
  patterns  - no pattern matched any gold line at all
  n/a       - unanswerable question (no gold)
"""

import json
import sys
from pathlib import Path

from codebase_assistant.search import build_snippets

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "evals" / "questions.jsonl"
REPO = ROOT / "data" / "fastapi"
SLOTS = 8


def overlaps(snippet, gold: dict) -> bool:
    return (
        snippet.path == gold["path"]
        and snippet.start_line <= gold["end_line"]
        and gold["start_line"] <= snippet.end_line
    )


def gold_position(patterns: list[str], gold: list[dict]) -> tuple[int | None, int]:
    """1-based position of the first snippet that overlaps gold, and the total count."""
    every = build_snippets(patterns, REPO, k=10_000)
    for i, s in enumerate(every, 1):
        if any(overlaps(s, g) for g in gold):
            return i, len(every)
    return None, len(every)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    questions = {}
    with open(QUESTIONS, encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            questions[q["id"]] = q

    with open(sys.argv[1], encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    print(f"{'id':4} {'correct':7} {'verdict':9} {'gold at':>7} {'of':>5}  patterns")
    for r in records:
        gold = questions[r["id"]]["gold"]
        if not gold:
            verdict, pos, total = "n/a", None, None
        elif not r["patterns"]:
            verdict, pos, total = "patterns", None, 0
        else:
            pos, total = gold_position(r["patterns"], gold)
            if pos is None:
                verdict = "patterns"
            elif pos <= SLOTS:
                verdict = "shown"
            else:
                verdict = "ranking"
        print(
            f"{r['id']:4} {str(r['correct']):7} {verdict:9} {pos or '-':>7} {total or '-':>5}  "
            f"{r['patterns']}"
        )


if __name__ == "__main__":
    main()
