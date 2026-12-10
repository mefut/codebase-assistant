"""Append or replace one reading-audit verdict in evals/audit/gold_reading_audit.jsonl.

Input is one JSON object on stdin with: id, verdict (keep | change | uncertain),
gold_v2 (list of "path:start-end"), gold_alternatives_v2 (list of lists), relation
(why AND / OR), decisions (list of {span, action, reason}), checks (code run to settle
disputes), notes. Spans are validated against the pinned corpus before saving.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "data" / "fastapi"
OUT = ROOT / "evals" / "audit" / "gold_reading_audit.jsonl"


def parse(span: str) -> dict:
    path, rng = span.rsplit(":", 1)
    start, _, end = rng.partition("-")
    g = {"path": path, "start_line": int(start), "end_line": int(end or start)}
    lines = (REPO / path).read_text(encoding="utf-8").splitlines()
    if not 1 <= g["start_line"] <= g["end_line"] <= len(lines):
        sys.exit(f"span out of range: {span}")
    if not any(x.strip() for x in lines[g["start_line"] - 1 : g["end_line"]]):
        sys.exit(f"blank span: {span}")
    return g


def main() -> None:
    rec = json.loads(sys.stdin.read())
    assert rec["verdict"] in ("keep", "change", "uncertain"), rec["verdict"]
    rec["gold_v2"] = [parse(s) for s in rec["gold_v2"]]
    rec["gold_alternatives_v2"] = [
        [parse(s) for s in grp] for grp in rec.get("gold_alternatives_v2", [])
    ]
    rows = []
    if OUT.exists():
        rows = [json.loads(x) for x in OUT.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if r["id"] != rec["id"]] + [rec]
    OUT.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    print(f"{rec['id']}: {rec['verdict']}, {len(rows)} audited")


if __name__ == "__main__":
    main()
