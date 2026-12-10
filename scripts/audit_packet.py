"""Print or write the audit packet for questions: everything needed to judge the gold, and
nothing from retrieval (no runs, ranks, snippets or answers), per EVALS §3 rule 3.

Shows the question, reference answer, required points, each gold span with 2 lines of
context on each side (gold lines marked '>'), the verification test's source, the
upstream test path, and the mechanical result from the latest gold mutation audit.

By default the gold is v1 (from the question files). With --v2 it is the audited gold from
evals/audit/gold_reading_audit.jsonl: gold_v2, gold_alternatives_v2, and the audit's
verdict, relation, decisions, checks and notes.

    uv run python scripts/audit_packet.py n022 n025              # v1, terminal
    uv run python scripts/audit_packet.py --v2 n022 n025         # v2, terminal
    uv run python scripts/audit_packet.py --sample               # v2 Markdown review packet
                                                                 # for the rule 7 sample
"""

import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "data" / "fastapi"
QUESTION_FILES = [ROOT / "evals" / "questions.jsonl", ROOT / "evals" / "questions_new.jsonl"]
AUDIT_DIR = ROOT / "evals" / "audit"
READING_AUDIT = AUDIT_DIR / "gold_reading_audit.jsonl"
SAMPLE = AUDIT_DIR / "sample_rule7.json"
SAMPLE_PACKET = AUDIT_DIR / "rule7_review_packet.md"
CONTEXT = 2

CHECKLIST = [
    "Sufficient: reading only the gold lines (best group), every MUST point is supported.",
    "Minimal: no span or line could be dropped and still keep the group sufficient.",
    "Reads alone: each span is understandable without guessing its signature or branch.",
    "Alternatives: no other place in the corpus states the points as fully (spot check).",
    "MUST points: each one is confirmed by the test and backed by a gold line (D-029).",
]


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def test_sources(ref: str) -> str:
    """Source of each test in ref; ref may join several names with ' + '."""
    file, names = ref.split("::", 1)
    src = (ROOT / file).read_text(encoding="utf-8")
    found = {
        node.name: ast.get_source_segment(src, node) or ""
        for node in ast.walk(ast.parse(src))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    parts = [n.strip() for n in names.split("+")]
    return "\n\n".join(found.get(n, f"(test {n} not found in {file})") for n in parts)


def span_name(g: dict) -> str:
    return f"{g['path']}:{g['start_line']}-{g['end_line']}"


def span_view(g: dict) -> str:
    lines = (REPO / g["path"]).read_text(encoding="utf-8").splitlines()
    lo = max(1, g["start_line"] - CONTEXT)
    hi = min(len(lines), g["end_line"] + CONTEXT)
    out = []
    for n in range(lo, hi + 1):
        mark = ">" if g["start_line"] <= n <= g["end_line"] else " "
        # rstrip: blank source lines would leave trailing spaces (pre-commit rejects them).
        out.append(f"{mark}{n:5}: {lines[n - 1][:160]}".rstrip())
    return "\n".join(out)


def mechanical_lines(m: dict | None) -> list[str]:
    if not m:
        return []
    out = []
    for s in m["spans"]:
        ours = (s["ours"] or {}).get("outcome")
        up = (s["upstream"] or {}).get("outcome")
        out.append(f"{s['span']}: mutations={s['mutations']} ours={ours} upstream={up}")
    for c in m["coverage"]:
        out.append(f"coverage {c['span']}: {c['executed']}/{c['executable']} executed")
    if m["not_mutated"]:
        out.append(f"not mutated (docs/examples): {', '.join(m['not_mutated'])}")
    return out


def gold_groups(q: dict, audit: dict | None) -> tuple[list[dict], list[list[dict]]]:
    if audit is not None:
        return audit["gold_v2"], audit["gold_alternatives_v2"]
    return q["gold"], q.get("gold_alternatives", [])


def print_packet(q: dict, audit: dict | None, mech: dict | None) -> None:
    print("=" * 100)
    print(f"{q['id']}  [{q['source']}]  {q['question']}")
    print(f"REFERENCE: {q['reference_answer']}")
    for i, p in enumerate(q.get("must_include", []), 1):
        print(f"MUST {i}: {p}")
    gold, alts = gold_groups(q, audit)
    label = "gold v2" if audit is not None else "gold"
    for i, g in enumerate(gold, 1):
        print(f"\n--- {label} {i}: {span_name(g)}")
        print(span_view(g))
    for k, group in enumerate(alts, 1):
        for g in group:
            print(f"\n--- alternative {k}: {span_name(g)}")
            print(span_view(g))
    if audit is not None:
        print(f"\nAUDIT verdict={audit['verdict']}  mechanical={audit['mech_status']}")
        print(f"RELATION: {audit['relation']}")
        for d in audit["decisions"]:
            print(f"  {d['action']}: {d['span']} ({d['reason']})")
        for c in audit["checks"]:
            print(f"  check: {c}")
        if audit["notes"]:
            print(f"NOTES: {audit['notes']}")
    v = q["verification"]
    print(f"\nTEST {v['ref']}  (upstream: {v.get('upstream_test')})")
    print(test_sources(v["ref"]))
    lines = mechanical_lines(mech)
    if lines:
        print("\nMECHANICAL:")
        print("\n".join(f"  {x}" for x in lines))


def fence(text: str) -> str:
    # Four backticks, so ``` inside docs spans does not close the block.
    return f"````text\n{text}\n````"


def markdown_packet(q: dict, audit: dict, mech: dict | None, stratum: str, n: int) -> str:
    out = [f"## {n}. {q['id']} ({stratum}, {q['source']})", "", f"**Question:** {q['question']}"]
    out += ["", f"**Reference:** {q['reference_answer']}", "", "**MUST points:**"]
    out += [f"{i}. {p}" for i, p in enumerate(q.get("must_include", []), 1)]
    out += [
        "",
        f"**Audit:** verdict `{audit['verdict']}`, mechanical status `{audit['mech_status']}`",
    ]
    out += ["", f"**Relation:** {audit['relation']}", "", "**Gold v2:**", ""]
    for g in audit["gold_v2"]:
        out += [f"`{span_name(g)}`", "", fence(span_view(g)), ""]
    for k, group in enumerate(audit["gold_alternatives_v2"], 1):
        out += [f"**Alternative group {k}** (any one group is enough):", ""]
        for g in group:
            out += [f"`{span_name(g)}`", "", fence(span_view(g)), ""]
    out += ["**Decisions:**"]
    out += [f"- {d['action']} `{d['span']}`: {d['reason']}" for d in audit["decisions"]]
    if audit["checks"]:
        out += ["", "**Checks run:**"] + [f"- {c}" for c in audit["checks"]]
    if audit["notes"]:
        out += ["", f"**Notes:** {audit['notes']}"]
    v = q["verification"]
    out += ["", f"**Test** `{v['ref']}` (upstream: `{v.get('upstream_test')}`)", ""]
    out += ["```python", test_sources(v["ref"]), "```"]
    lines = mechanical_lines(mech)
    if lines:
        out += ["", "**Mechanical:**"] + [f"- {x}" for x in lines]
    out += ["", "**Checklist** (write yes or no after each):", ""]
    out += [f"- [ ] {c} yes/no:" for c in CHECKLIST]
    out += ["- Overall: agree with the audit? yes/no:", "- If no, what is wrong:", "", "---", ""]
    return "\n".join(out)


def write_sample_packet(questions: dict, audits: dict, mech: dict) -> None:
    sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
    head = [
        "# Rule 7 review packet: gold v2 sample",
        "",
        f"Seed {sample['seed']}, 6 questions per stratum (EVALS §3 rule 7). Generated by "
        "`uv run python scripts/audit_packet.py --sample`; regenerate after any audit change.",
        "No retrieval data (runs, ranks, snippets or answers) is in this file (rule 3).",
        "",
        "Gold lines are marked `>`; the 2 lines around each span are context only. A question "
        "passes when every checklist item is yes. Report failures as count/18 with the "
        "upper bound from EVALS §3.",
        "",
        "Strata: " + ", ".join(f"{k} {v}" for k, v in sample["strata_sizes"].items()),
        "",
        "---",
        "",
    ]
    body, n = [], 0
    for stratum, ids in sample["sample"].items():
        for qid in ids:
            n += 1
            body.append(markdown_packet(questions[qid], audits[qid], mech.get(qid), stratum, n))
    SAMPLE_PACKET.write_text("\n".join(head) + "\n".join(body), encoding="utf-8")
    print(f"wrote {SAMPLE_PACKET.relative_to(ROOT)} ({n} questions)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--v2", action="store_true", help="show the audited gold v2")
    ap.add_argument("--sample", action="store_true", help="write the rule 7 Markdown packet")
    args = ap.parse_args()
    questions = {q["id"]: q for f in QUESTION_FILES for q in load(f)}
    runs = sorted(AUDIT_DIR.glob("*_gold_mutation.jsonl"))
    mech = {r["id"]: r for r in load(runs[-1])} if runs else {}
    audits = {r["id"]: r for r in load(READING_AUDIT)} if (args.v2 or args.sample) else {}
    if args.sample:
        write_sample_packet(questions, audits, mech)
        return
    for qid in sorted(set(args.ids)):
        if args.v2 and qid not in audits:
            raise SystemExit(f"{qid} has no reading-audit record")
        print_packet(questions[qid], audits.get(qid), mech.get(qid))


if __name__ == "__main__":
    main()
