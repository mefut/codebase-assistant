"""Shared eval helpers: question files, saved pattern runs, cached question vectors and the
gold-overlap check (used by eval_hybrid.py and pilot.py)."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from codebase_assistant.embed import MAX_LENGTH, format_query
from codebase_assistant.embed import MODEL_NAME as EMBED_MODEL
from codebase_assistant.search import Snippet

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "evals" / "questions.jsonl"  # q01-q16
NEW_QUESTIONS = ROOT / "evals" / "questions_new.jsonl"  # n001-n080
RUNS = ROOT / "evals" / "runs"
REPO = ROOT / "data" / "fastapi"
QUERY_VECTORS = ROOT / "data" / "eval_query_vectors.npy"  # row i belongs to key i in the .json


PATTERN_RUNS = [
    "20261202-151719_ripgrep_reasoning-on.jsonl",  # q01-q16: full pilot run (15 rows)
    "20261203-230100_patterns_reasoning-on.jsonl",  # n001-n040: patterns only (36 rows)
    "20261204-194644_patterns_reasoning-on.jsonl",  # n041-n080: patterns only (36 rows)
    "20261208-171944_patterns_reasoning-on.jsonl",  # 8 unanswerable n0xx (for pilot.py)
    "20261208-185334_patterns_reasoning-on.jsonl",  # n024, n037, n038 after rewording
]
REAL_USER_SOURCES = {"stackoverflow", "discussions"}


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_questions() -> dict[str, dict]:
    return {q["id"]: q for q in load_jsonl(QUESTIONS) + load_jsonl(NEW_QUESTIONS)}


class StalePatternsError(ValueError):
    """Saved patterns were generated for a question whose text has since changed."""


def pattern_records(questions: dict[str, dict]) -> dict[str, dict]:
    """The saved pattern row per question id: a later file in PATTERN_RUNS overrides an
    earlier one. Raises StalePatternsError if any row's question text differs from the
    current text in the question files (its patterns were written for other wording)."""
    rows: dict[str, dict] = {}
    for name in PATTERN_RUNS:
        for r in load_jsonl(RUNS / name):
            if r.get("patterns"):
                rows[r["id"]] = r
    stale = [
        i for i, r in rows.items() if i in questions and r["question"] != questions[i]["question"]
    ]
    if stale:
        raise StalePatternsError(
            f"saved patterns are for old wording of {', '.join(stale)}: regenerate them with "
            f"gen_patterns.py --ids {','.join(stale)} and add the run to PATTERN_RUNS"
        )
    return rows


def load_patterns(questions: dict[str, dict]) -> dict[str, list[str]]:
    """Saved reasoning-on patterns for every question that has them, gold or not."""
    return {i: r["patterns"] for i, r in pattern_records(questions).items()}


def load_pattern_records(questions: dict[str, dict]) -> list[dict]:
    """Saved pattern rows for every question that has both patterns and gold lines."""
    return [r for r in pattern_records(questions).values() if questions[r["id"]]["gold"]]


def query_key(question: str) -> str:
    """Changes when the embedding model, its max length or the query format changes."""
    blob = json.dumps([EMBED_MODEL, MAX_LENGTH, format_query(question)], ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def query_vectors(questions: list[str]) -> tuple[list[np.ndarray], list[bool], float]:
    """Vectors in question order, embedding only those not yet on disk.
    Returns (vectors, was_cached per question, seconds spent embedding)."""
    keys_path = QUERY_VECTORS.with_suffix(".json")
    cached: dict[str, np.ndarray] = {}
    if QUERY_VECTORS.exists() and keys_path.exists():
        keys = json.loads(keys_path.read_text(encoding="utf-8"))
        matrix = np.load(QUERY_VECTORS)
        if len(keys) == len(matrix):
            cached = dict(zip(keys, matrix, strict=True))
    was_cached = [query_key(q) in cached for q in questions]
    missing = [q for q in dict.fromkeys(questions) if query_key(q) not in cached]
    seconds = 0.0
    if missing:
        from codebase_assistant.embed import Embedder

        embedder = Embedder()
        t = time.perf_counter()
        for q in missing:
            cached[query_key(q)] = embedder.embed_query(q)
        seconds = time.perf_counter() - t
        embedder.close()
        QUERY_VECTORS.parent.mkdir(parents=True, exist_ok=True)
        np.save(QUERY_VECTORS, np.stack(list(cached.values())).astype(np.float32))
        keys_path.write_text(json.dumps(list(cached)), encoding="utf-8")
    return [cached[query_key(q)] for q in questions], was_cached, seconds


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
