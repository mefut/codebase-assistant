"""Shared eval helpers: question files, saved pattern runs, and the gold-overlap check."""

import json
from pathlib import Path

from codebase_assistant.search import Snippet

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "evals" / "questions.jsonl"  # q01-q16
NEW_QUESTIONS = ROOT / "evals" / "questions_new.jsonl"  # n001-n080
RUNS = ROOT / "evals" / "runs"
REPO = ROOT / "data" / "fastapi"


PATTERN_RUNS = [
    "20261202-151719_ripgrep_reasoning-on.jsonl",  # q01-q16: full pilot run (15 rows)
    "20261203-230100_patterns_reasoning-on.jsonl",  # n001-n040: patterns only (36 rows)
    "20261204-194644_patterns_reasoning-on.jsonl",  # n041-n080: patterns only (36 rows)
]
REAL_USER_SOURCES = {"stackoverflow", "discussions"}


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_questions() -> dict[str, dict]:
    return {q["id"]: q for q in load_jsonl(QUESTIONS) + load_jsonl(NEW_QUESTIONS)}


def load_pattern_records(questions: dict[str, dict]) -> list[dict]:
    """Saved pattern rows for every question that has both patterns and gold lines."""
    rows = [r for name in PATTERN_RUNS for r in load_jsonl(RUNS / name)]
    return [r for r in rows if r.get("patterns") and questions[r["id"]]["gold"]]


def overlaps(s: Snippet, gold: dict) -> bool:
    return (
        s.path == gold["path"]
        and s.start_line <= gold["end_line"]
        and gold["start_line"] <= s.end_line
    )


def gold_rank(snippets: list, gold: list[dict]) -> int | None:
    """1-based position of the first snippet overlapping any gold span, else None."""
    for i, s in enumerate(snippets, 1):
        if any(overlaps(s, g) for g in gold):
            return i
    return None
