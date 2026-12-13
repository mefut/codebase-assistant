"""Hand-grade a pilot run: shows each answer beside its reference, records your verdict."""

import json
import re
import sys
from pathlib import Path

from gold import gold_groups, gold_spans, with_gold

ROOT = Path(__file__).resolve().parents[1]
QUESTION_FILES = [ROOT / "evals" / "questions.jsonl", ROOT / "evals" / "questions_new.jsonl"]
REPO = ROOT / "data" / "fastapi"

# [path:line] or [path:start-end]
CITATION = re.compile(r"\[([^\[\]:\s]+):(\d+)(?:-(\d+))?\]")


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path: Path, records: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)  # atomic swap: a crash never leaves a half-written file


def overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start <= b_end and b_start <= a_end


def show_citations(record: dict, gold: list[dict]) -> None:
    """Print each citation with the cited line, and whether it was shown / is gold."""
    citations = CITATION.findall(record["answer"] or "")
    if not citations:
        print("  (no citations)")
        return
    shown = record["snippets"] or []
    for path, start, end in citations:
        start = int(start)
        end = int(end) if end else start
        in_shown = any(
            s["path"] == path and overlaps(start, end, s["start_line"], s["end_line"])
            for s in shown
        )
        in_gold = any(
            g["path"] == path and overlaps(start, end, g["start_line"], g["end_line"]) for g in gold
        )
        print(
            f"  [{path}:{start}{'-' + str(end) if end != start else ''}]"
            f"  shown={'yes' if in_shown else 'NO'}  gold={'yes' if in_gold else 'no'}"
        )
        file = REPO / path
        if file.is_file():
            lines = file.read_text(encoding="utf-8").splitlines()
            for n in range(start, min(end, start + 4) + 1):
                if 1 <= n <= len(lines):
                    print(f"      {n}: {lines[n - 1].strip()[:110]}")
        else:
            print("      (file not found)")


def ask(prompt: str, allowed: set[str]) -> str:
    while True:
        answer = input(prompt).strip().lower()
        if answer in allowed:
            return answer
        print(f"  type one of: {', '.join(sorted(allowed))}")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run_path = Path(sys.argv[1])
    records = load_jsonl(run_path)
    questions = with_gold({q["id"]: q for path in QUESTION_FILES for q in load_jsonl(path)})

    todo = [r for r in records if r["correct"] is None]
    print(f"{run_path.name}: {len(records) - len(todo)}/{len(records)} graded, {len(todo)} to go\n")

    for i, r in enumerate(todo, 1):
        q = questions[r["id"]]
        print("=" * 100)
        print(f"[{i}/{len(todo)}] {r['id']} · {r['mode']} · {q['category']}")
        print(f"Q: {q['question']}")
        print(f"REFERENCE: {q['reference_answer']}")
        print(f"MUST INCLUDE: {q['must_include']}")
        if r["mode"] in ("ripgrep", "hybrid"):
            print(f"PATTERNS: {r['patterns']}")
            shown = [f"{s['path']}:{s['start_line']}-{s['end_line']}" for s in r["snippets"] or []]
            print(f"SNIPPETS: {shown}")
            groups = [
                [f"{g['path']}:{g['start_line']}-{g['end_line']}" for g in grp]
                for grp in gold_groups(q)
                if grp
            ]
            print(f"GOLD {q['gold_version']} (any one group): {groups}")
        print("-" * 100)
        if r["error"]:
            print(f"ERROR: {r['error']}")
        else:
            print(r["answer"])
        print("-" * 100)

        verdict = ask("correct? (y/n, s=skip, q=quit) ", {"y", "n", "s", "q"})
        if verdict == "q":
            break
        if verdict == "s":
            continue
        r["correct"] = verdict == "y"

        if r["mode"] in ("ripgrep", "hybrid") and r["answer"]:
            show_citations(r, gold_spans(q))
            support = ask("citations supported? (y/n, -=no claims to cite) ", {"y", "n", "-"})
            r["citations_supported"] = None if support == "-" else support == "y"

        note = input("note (why it failed / anything odd; Enter to skip): ").strip()
        r["note"] = note or None
        save_jsonl(run_path, records)
        print("saved.\n")

    graded = sum(r["correct"] is not None for r in records)
    print(f"{graded}/{len(records)} graded.")


if __name__ == "__main__":
    main()
