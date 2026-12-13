"""Build gold v2.1 from gold v2 plus a reviewed edits file (EVALS §3, D-031 to D-033).

Gold v2 (evals/audit/gold_reading_audit.jsonl) stays as it is, so the rule 7 sample drawn
from it can be reproduced. Every v2.1 change is written down in evals/audit/gold_v2_1_edits.json
with its category and reason, and this script applies the changes and checks every span:

    uv run python scripts/build_gold_v2_1.py          # writes evals/audit/gold_v2_1.jsonl

A change either edits spans or records a non-span fix (a test, a check, a wording fix):
    {"category": ..., "group": 0, "replace": ["path:s-e", ...], "with": ["path:s-e", ...],
     "reason": ...}
group 0 is the gold group, k >= 1 is alternative group k, "new" appends a new alternative
group made of "with". The "with" spans take the place of the first replaced span; with no
"replace", they are added at the end of the group. A record whose spans change gets a new
"relation", or "relation_unchanged": true when the old text names no changed line.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "data" / "fastapi"
AUDIT_DIR = ROOT / "evals" / "audit"
V2 = AUDIT_DIR / "gold_reading_audit.jsonl"
EDITS = AUDIT_DIR / "gold_v2_1_edits.json"
OUT = AUDIT_DIR / "gold_v2_1.jsonl"
CATEGORIES = {
    "reads_alone",  # rule 1 Reads alone: brackets, bodyless headers, branch headers, def lines
    "sufficiency",  # a fact or link no gold line named
    "non_an_twin",  # a docs_src *_non_an.py twin that states every MUST point
    "docs_alternative",  # a docs or release-notes group that states every MUST point
    "d029_test",  # a test now asserts every clause, or a check was documented (D-029, D-032)
    "record_fix",  # wording, notes or checks in the record, no span change
}


def parse(span: str) -> dict:
    """'path:s-e', or 'path:n' for one line."""
    path, lines = span.rsplit(":", 1)
    start, _, end = lines.partition("-")
    return {"path": path, "start_line": int(start), "end_line": int(end or start)}


def name(g: dict) -> str:
    return f"{g['path']}:{g['start_line']}-{g['end_line']}"


def check(g: dict, where: str) -> None:
    file = REPO / g["path"]
    if not file.is_file():
        raise SystemExit(f"{where}: no file {g['path']}")
    lines = file.read_text(encoding="utf-8").splitlines()
    s, e = g["start_line"], g["end_line"]
    if not 1 <= s <= e <= len(lines):
        raise SystemExit(f"{where}: {name(g)} outside 1-{len(lines)}")
    if not any(line.strip() for line in lines[s - 1 : e]):
        raise SystemExit(f"{where}: {name(g)} is blank")


def apply(groups: list[list[dict]], change: dict, where: str) -> None:
    if "group" not in change:
        if change.get("replace") or change.get("with"):
            raise SystemExit(f"{where}: span change without a group")
        return
    new = [parse(s) for s in change.get("with", [])]
    if change["group"] == "new":
        if not new or change.get("replace"):
            raise SystemExit(f"{where}: a new group needs 'with' and no 'replace'")
        groups.append(new)
        return
    group = groups[change["group"]]
    old = [parse(s) for s in change.get("replace", [])]
    for g in old:
        if g not in group:
            raise SystemExit(f"{where}: {name(g)} is not in group {change['group']}")
    at = group.index(old[0]) if old else len(group)
    kept = [g for g in group if g not in old]
    group[:] = kept[:at] + new + kept[at:]


def main() -> None:
    v2 = [json.loads(x) for x in V2.read_text(encoding="utf-8").splitlines() if x.strip()]
    edits = json.loads(EDITS.read_text(encoding="utf-8"))["records"]
    unknown = set(edits) - {r["id"] for r in v2}
    if unknown:
        raise SystemExit(f"edits for unknown ids: {sorted(unknown)}")
    out, counts = [], {}
    for r in v2:
        e = edits.get(r["id"], {})
        groups = [[dict(g) for g in r["gold_v2"]]]
        groups += [[dict(g) for g in grp] for grp in r["gold_alternatives_v2"]]
        for i, change in enumerate(e.get("changes", [])):
            where = f"{r['id']} change {i + 1}"
            if change.get("category") not in CATEGORIES or not change.get("reason"):
                raise SystemExit(f"{where}: needs a known category and a reason")
            apply(groups, change, where)
            counts.setdefault(change["category"], set()).add(r["id"])
        for k, group in enumerate(groups):
            if not group:
                raise SystemExit(f"{r['id']}: group {k} is empty")
            if len({name(g) for g in group}) != len(group):
                raise SystemExit(f"{r['id']}: group {k} repeats a span")
            for g in group:
                check(g, f"{r['id']} group {k}")
        spans_changed = any("group" in c for c in e.get("changes", []))
        if spans_changed and not (e.get("relation") or e.get("relation_unchanged")):
            raise SystemExit(f"{r['id']}: spans changed but the relation was not rewritten")
        out.append(
            {
                "id": r["id"],
                "mech_status": r["mech_status"],
                "verdict": r["verdict"],
                "gold_v2_1": groups[0],
                "gold_alternatives_v2_1": groups[1:],
                "relation": e.get("relation", r["relation"]),
                "changes": e.get("changes", []),
                "checks": r["checks"] + e.get("checks", []),
                "notes": " ".join(x for x in [r["notes"], e.get("notes", "")] if x),
                "decisions_v2": r["decisions"],
            }
        )
    OUT.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), "utf-8")
    changed = sum(1 for x in out if x["changes"])
    print(f"wrote {OUT.relative_to(ROOT)}: {len(out)} records, {changed} changed")
    for category in sorted(counts):
        print(f"  {category:17} {len(counts[category]):3}  {' '.join(sorted(counts[category]))}")


if __name__ == "__main__":
    main()
