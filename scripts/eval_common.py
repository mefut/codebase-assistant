"""Shared eval helpers: question files, saved pattern runs, cached question vectors and the
gold-overlap check (used by eval_hybrid.py and pilot.py).

load_questions() returns the questions scored against the active benchmark gold, frozen gold
v2.1 (gold.py, EVALS §3 rule 8); load_questions("v1") keeps the question files' own gold."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from gold import ACTIVE as ACTIVE_GOLD
from gold import with_gold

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


def load_questions(gold: str = ACTIVE_GOLD) -> dict[str, dict]:
    raw = {q["id"]: q for q in load_jsonl(QUESTIONS) + load_jsonl(NEW_QUESTIONS)}
    return with_gold(raw, gold)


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


def _gold_lines(gold: list[dict]) -> set[tuple[str, int]]:
    """Expand gold spans into a set of (path, line_number) pairs they require."""
    lines = {(g["path"], n) for g in gold for n in range(g["start_line"], g["end_line"] + 1)}
    if not lines:
        raise ValueError("gold must not be empty!")
    return lines


def gold_line_coverage(snippets: list, gold: list[dict]) -> float:
    """Fraction of gold lines that appear in at least one snippet (0.0 to 1.0).

    Counts lines, not spans: gold 509-515 (7 lines) with one snippet 513-523 covers
    513, 514, 515, so the result is 3/7. Lines shown by several snippets count once.
    A snippet only covers lines in the same path. Unanswerable questions (empty gold)
    are not scored: raise ValueError.
    """
    required = _gold_lines(gold)
    covered = {
        (path, n)
        for path, n in required
        if any(s.path == path and s.start_line <= n <= s.end_line for s in snippets)
    }
    return len(covered) / len(required)


def full_gold_rank(snippets: list, gold: list[dict]) -> int | None:
    """Smallest k such that snippets[:k] together cover every gold line, else None.

    The strict sibling of gold_rank: gold_rank asks "when does any gold line first
    appear?", full_gold_rank asks "when has all of the gold appeared?".
    """
    uncovered = _gold_lines(gold)
    for k, s in enumerate(snippets, 1):
        uncovered = {
            (path, n)
            for path, n in uncovered
            if not (s.path == path and s.start_line <= n <= s.end_line)
        }
        if not uncovered:
            return k
    return None


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def rebuild_text(path: str, start: int, end: int, masked: bool, repo: Path = REPO) -> str:
    """Snippet text in "N: line" form; masked=True replaces >1000-char lines as rg does."""
    from codebase_assistant.search import shown_line

    lines = (repo / path).read_text(encoding="utf-8").splitlines()
    if masked:
        return "\n".join(shown_line(n, lines[n - 1]) for n in range(start, end + 1))
    return "\n".join(f"{n}: {lines[n - 1]}" for n in range(start, end + 1))


def compact_snippet(s: dict, repo: Path = REPO) -> dict:
    """Drop 'text' when the corpus rebuilds it exactly; otherwise keep it inline."""
    out = {k: v for k, v in s.items() if k != "text"}
    out["sha"] = text_hash(s["text"])
    for masked in (False, True):
        try:
            if rebuild_text(s["path"], s["start_line"], s["end_line"], masked, repo) == s["text"]:
                if masked:
                    out["masked"] = True
                return out
        except (OSError, IndexError):
            break
    out["text"] = s["text"]  # not rebuildable: keep it
    return out


def expand_snippet(s: dict, repo: Path = REPO) -> dict:
    """Inverse of compact_snippet; raises ValueError if the corpus no longer matches."""
    if "text" in s:
        return {k: v for k, v in s.items() if k not in ("sha", "masked")}
    text = rebuild_text(s["path"], s["start_line"], s["end_line"], s.get("masked", False), repo)
    if text_hash(text) != s["sha"]:
        raise ValueError(f"corpus changed: {s['path']}:{s['start_line']}-{s['end_line']}")
    out = {k: v for k, v in s.items() if k not in ("sha", "masked")}
    out["text"] = text
    return out


def compact_record(r: dict) -> dict:
    if not r.get("snippets"):
        return r
    return {**r, "snippets": [compact_snippet(s) for s in r["snippets"]]}


def expand_record(r: dict) -> dict:
    if not r.get("snippets"):
        return r
    return {**r, "snippets": [expand_snippet(s) for s in r["snippets"]]}
