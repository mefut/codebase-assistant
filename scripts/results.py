"""Rebuild the pilot results table (EVALS.md section 11) from graded run files.

Usage:
    uv run python scripts/results.py                 # the four pilot runs
    uv run python scripts/results.py RUN.jsonl ...   # any graded runs
"""

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "evals" / "questions.jsonl"
RUNS = ROOT / "evals" / "runs"
PILOT_RUNS = [
    "20261201-164505_closed-book.jsonl",
    "20261201-164524_ripgrep.jsonl",
    "20261202-151719_closed-book_reasoning-on.jsonl",
    "20261202-151719_ripgrep_reasoning-on.jsonl",
]
# The ripgrep prompt makes the model refuse with exactly this sentence.
REFUSAL = "the repository does not cover"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_refusal(answer: str | None) -> bool:
    return REFUSAL in (answer or "").lower()


def frac(hits: int, total: int) -> str:
    return f"{hits}/{total}" if total else "n/a"


def summarise(records: list[dict], unanswerable: set[str], needs: set[str]) -> dict:
    ungraded = [r["id"] for r in records if r.get("correct") is None]
    if ungraded:
        raise SystemExit(f"Ungraded records: {ungraded}. Run scripts/grade.py first.")

    answerable = [r for r in records if r["id"] not in unanswerable]
    no_answer = [r for r in records if r["id"] in unanswerable]
    need = [r for r in records if r["id"] in needs]
    # citations_supported is None when the answer made no claims to cite.
    cited = [r for r in records if r.get("citations_supported") is not None]
    latencies = [r["latency_s"] for r in records if r.get("latency_s") is not None]

    return {
        "correct": frac(sum(r["correct"] for r in records), len(records)),
        "needs": frac(sum(r["correct"] for r in need), len(need)),
        "citations": frac(sum(r["citations_supported"] for r in cited), len(cited)),
        "refusals_right": frac(sum(r["correct"] for r in no_answer), len(no_answer)),
        "false_refusals": frac(sum(is_refusal(r["answer"]) for r in answerable), len(answerable)),
        "p50": f"{statistics.median(latencies):.1f}" if latencies else "n/a",
        "cost": f"{sum(r.get('cost_usd') or 0 for r in records) / len(records):.4g}",
    }


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]] or [RUNS / name for name in PILOT_RUNS]
    questions = load_jsonl(QUESTIONS)
    unanswerable = {q["id"] for q in questions if q["category"] == "unanswerable"}

    runs = {}  # (mode, reasoning) -> records
    for path in paths:
        records = load_jsonl(path)
        first = records[0]
        reasoning = "on" if (first.get("reasoning") or {}).get("enabled") else "off"
        runs[(first["mode"], reasoning)] = records

    print(f"Model: {first['model']}, prompt {first['prompt_version']}, n = {len(records)}\n")
    print(
        "| Mode | Reasoning | Correct (all / needs-retrieval) | Citation support "
        "| Refusals right (unanswerable) | False refusals (answerable) | p50 s | $/query |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for (mode, reasoning), records in sorted(runs.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        # "Needs retrieval" = answerable questions closed-book got wrong with the same setting.
        closed = runs.get(("closed-book", reasoning), [])
        needs = {r["id"] for r in closed if not r["correct"] and r["id"] not in unanswerable}
        s = summarise(records, unanswerable, needs)
        citations = s["citations"] if mode != "closed-book" else "n/a"
        print(
            f"| {mode} | {reasoning} | {s['correct']} / {s['needs']} | {citations} "
            f"| {s['refusals_right']} | {s['false_refusals']} | {s['p50']} | {s['cost']} |"
        )


if __name__ == "__main__":
    main()
