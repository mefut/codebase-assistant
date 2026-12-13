"""Print or write the audit packet for questions: everything needed to judge the gold, and
nothing from retrieval (no runs, ranks, snippets or answers), per EVALS §3 rule 3.

Shows the question, reference answer, required points, each gold span with 2 lines of
context on each side (gold lines marked '>', long lines in full), the verification test's
source, the upstream test path, and the mechanical result from the latest gold mutation audit
(which ran on gold v1 spans).

Each span also gets an enclosing label from chunk.py (top-level function, Class.method,
class header or Markdown section; no vector index). The label is reference only: it is not
gold, not written to any audit file and not scored. In the Markdown packet it comes after the
Reads-alone checklist item, so it cannot supply a signature that item asks the gold to show
(D-033).

By default the gold is v1 (from the question files). With --v2 it is the audited gold v2
(evals/audit/gold_reading_audit.jsonl: gold_v2, gold_alternatives_v2, and the audit's
verdict, relation, decisions, checks and notes). With --v2-1 it is gold v2.1
(evals/audit/gold_v2_1.jsonl, D-034), whose v2.1 changes are listed before the v2 decisions.

Rule 7 sample (EVALS §3 rule 7): --draw SEED draws 6 questions per mechanical stratum with one
random.Random(SEED), strata in the order ambiguous, docs_only, killed, each pool sorted by id.
Seed 20261210 on gold v2 reproduces evals/audit/sample_rule7.json. --sample writes the
Markdown packet for the drawn sample. Neither overwrites an existing file unless --force is
given, so filled-in answers are not lost (D-033).

v1, terminal:                     uv run python scripts/audit_packet.py n022 n025
v2, terminal:                     uv run python scripts/audit_packet.py --v2 n022 n025
v2.1, terminal:                   uv run python scripts/audit_packet.py --v2-1 n022 n025
v2.1, draw and write the packet:  uv run python scripts/audit_packet.py --v2-1 --draw SEED --sample
"""

import argparse
import ast
import datetime
import json
import random
from functools import cache
from pathlib import Path

from codebase_assistant.chunk import Chunk, chunk_file, chunk_label

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "data" / "fastapi"
QUESTION_FILES = [ROOT / "evals" / "questions.jsonl", ROOT / "evals" / "questions_new.jsonl"]
AUDIT_DIR = ROOT / "evals" / "audit"
VERSIONS = {
    "2": {
        "audit": AUDIT_DIR / "gold_reading_audit.jsonl",
        "gold": "gold_v2",
        "alts": "gold_alternatives_v2",
        "sample": AUDIT_DIR / "sample_rule7.json",
        "packet": AUDIT_DIR / "rule7_review_packet.md",
    },
    "2.1": {
        "audit": AUDIT_DIR / "gold_v2_1.jsonl",
        "gold": "gold_v2_1",
        "alts": "gold_alternatives_v2_1",
        "sample": AUDIT_DIR / "sample_rule7_v2_1.json",
        "packet": AUDIT_DIR / "rule7_review_packet_v2_1.md",
    },
}
STRATA = ("ambiguous", "docs_only", "killed")
STRATUM_OF = {"killed": "killed", "docs only": "docs_only"}
PER_STRATUM = 6
CONTEXT = 2

CHECKLIST = [
    "Sufficient: the gold lines (best group) name every fact and link each MUST point needs.",
    "Minimal: no whole span, and no block unrelated to every MUST point, can be dropped.",
    "Reads alone: no span ends inside a bracket it opened (a 20+ line signature may close "
    "in a later span of the group) or on a header without its body (a def may, if the group "
    "shows its body); a called function body keeps its def; elif/else, bare and catch-all "
    "except keep their if/try or a sibling (an except naming its error reads alone).",
    "Alternatives: no other corpus place or group (docs, code, _non_an twin) states every "
    "MUST point as fully.",
    "MUST points: each is confirmed by a qualifying check and supported by the corpus "
    "(D-029, D-032), whatever the Reads-alone answer.",
]
READS_ALONE = 2


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def write_new(path: Path, text: str, force: bool) -> None:
    if path.exists() and not force:
        raise SystemExit(f"{path.relative_to(ROOT)} exists; pass --force to overwrite it")
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}")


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
        out.append(f"{mark}{n:5}: {lines[n - 1]}".rstrip())
    return "\n".join(out)


@cache
def file_chunks(path: str) -> tuple[Chunk, ...]:
    return tuple(chunk_file(REPO, path))


def enclosing(g: dict) -> str:
    """Reference-only label: every chunk.py chunk the span overlaps.
    Code inside a nested function is labelled with its top-level function, because chunk.py
    only splits top-level functions and class methods.
    """
    hits = [
        c
        for c in file_chunks(g["path"])
        if c.start_line <= g["end_line"] and g["start_line"] <= c.end_line
    ]
    labels = [
        f"{chunk_label(c).removeprefix(c.path + ' | ')} ({c.start_line}-{c.end_line})" for c in hits
    ]
    return f"{span_name(g)} -> " + ("; ".join(labels) or "no chunk")


def all_spans(gold: list[dict], alts: list[list[dict]]) -> list[dict]:
    return [*gold, *(g for group in alts for g in group)]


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


def audit_lines(audit: dict) -> list[str]:
    """v2.1 changes first, then the v2 decisions (spans as they were in v2)."""
    out = []
    for c in audit.get("changes", []):
        where = {0: "gold", "new": "new alternative"}.get(
            c.get("group"), f"alternative {c.get('group')}"
        )
        spans = ""
        if "with" in c:
            old = ", ".join(c.get("replace", [])) or "(none)"
            spans = f" [{where}] {old} -> {', '.join(c['with'])}"
        out.append(f"v2.1 {c['category']}{spans}: {c['reason']}")
    prefix = "v2 " if "decisions_v2" in audit else ""
    for d in audit.get("decisions", audit.get("decisions_v2", [])):
        out.append(f"{prefix}{d['action']} {d['span']}: {d['reason']}")
    return out


def stratum(record: dict) -> str:
    return STRATUM_OF.get(record["mech_status"], "ambiguous")


def draw_sample(audits: dict, seed: int, version: str) -> dict:
    pools = {s: sorted(qid for qid, r in audits.items() if stratum(r) == s) for s in STRATA}
    rng = random.Random(seed)
    return {
        "seed": seed,
        "rule": "EVALS §3 rule 7: 6 per stratum, strata by mechanical status",
        "gold": str(VERSIONS[version]["audit"].relative_to(ROOT).as_posix()),
        "drawn": datetime.date.today().isoformat(),
        "method": "one random.Random(seed); strata in order ambiguous, docs_only, killed; "
        "each pool sorted by id; rng.sample(pool, 6)",
        "strata_sizes": {s: len(pools[s]) for s in STRATA},
        "sample": {s: sorted(rng.sample(pools[s], PER_STRATUM)) for s in STRATA},
    }


def gold_groups(q: dict, audit: dict | None, version: str) -> tuple[list[dict], list[list[dict]]]:
    if audit is not None:
        v = VERSIONS[version]
        return audit[v["gold"]], audit[v["alts"]]
    return q["gold"], q.get("gold_alternatives", [])


def print_packet(q: dict, audit: dict | None, mech: dict | None, version: str) -> None:
    print("=" * 100)
    print(f"{q['id']}  [{q['source']}]  {q['question']}")
    print(f"REFERENCE: {q['reference_answer']}")
    for i, p in enumerate(q.get("must_include", []), 1):
        print(f"MUST {i}: {p}")
    gold, alts = gold_groups(q, audit, version)
    label = f"gold v{version}" if audit is not None else "gold"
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
        for line in audit_lines(audit):
            print(f"  {line}")
        for c in audit["checks"]:
            print(f"  check: {c}")
        if audit["notes"]:
            print(f"NOTES: {audit['notes']}")
    v = q["verification"]
    print(f"\nTEST {v['ref']}  (upstream: {v.get('upstream_test')})")
    print(test_sources(v["ref"]))
    lines = mechanical_lines(mech)
    if lines:
        print("\nMECHANICAL (mutation audit on gold v1 spans):")
        print("\n".join(f"  {x}" for x in lines))
    print("\nENCLOSING (reference only: not gold, not scored):")
    print("\n".join(f"  {enclosing(g)}" for g in all_spans(gold, alts)))


def fence(text: str) -> str:
    return f"````text\n{text}\n````"


def markdown_packet(
    q: dict, audit: dict, version: str, mech: dict | None, group: str, n: int
) -> str:
    gold, alts = gold_groups(q, audit, version)
    out = [f"## {n}. {q['id']} ({group}, {q['source']})", "", f"**Question:** {q['question']}"]
    out += ["", f"**Reference:** {q['reference_answer']}", "", "**MUST points:**"]
    out += [f"{i}. {p}" for i, p in enumerate(q.get("must_include", []), 1)]
    out += [
        "",
        f"**Audit:** verdict `{audit['verdict']}`, mechanical status `{audit['mech_status']}`",
    ]
    out += ["", f"**Relation:** {audit['relation']}", "", f"**Gold v{version}:**", ""]
    for g in gold:
        out += [f"`{span_name(g)}`", "", fence(span_view(g)), ""]
    for k, alt in enumerate(alts, 1):
        out += [f"**Alternative group {k}** (any one group is enough):", ""]
        for g in alt:
            out += [f"`{span_name(g)}`", "", fence(span_view(g)), ""]
    out += ["**Changes and decisions:**"]
    out += [f"- {x}" for x in audit_lines(audit)]
    if audit["checks"]:
        out += ["", "**Checks run:**"] + [f"- {c}" for c in audit["checks"]]
    if audit["notes"]:
        out += ["", f"**Notes:** {audit['notes']}"]
    v = q["verification"]
    out += ["", f"**Test** `{v['ref']}` (upstream: `{v.get('upstream_test')}`)", ""]
    out += ["```python", test_sources(v["ref"]), "```"]
    lines = mechanical_lines(mech)
    if lines:
        out += ["", "**Mechanical** (mutation audit on gold v1 spans):"]
        out += [f"- {x}" for x in lines]
    out += ["", "**Checklist** (write yes or no after each, in order):", ""]
    for i, c in enumerate(CHECKLIST):
        out.append(f"- [ ] {c} yes/no:")
        if i == READS_ALONE:
            out += ["", "  *Enclosing code or section (reference only, not gold, not scored;"]
            out += ["  read after answering Reads alone):*", ""]
            out += [f"  - `{enclosing(g)}`" for g in all_spans(gold, alts)]
            out.append("")
    out += ["- Overall: agree with the audit? yes/no:", "- If no, what is wrong:", "", "---", ""]
    return "\n".join(out)


def sample_packet(questions: dict, audits: dict, mech: dict, version: str) -> str:
    sample = json.loads(VERSIONS[version]["sample"].read_text(encoding="utf-8"))
    flag = " --v2-1" if version == "2.1" else ""
    head = [
        f"# Rule 7 review packet: gold v{version} sample",
        "",
        f"Seed {sample['seed']}, 6 questions per stratum (EVALS §3 rule 7). Generated by "
        f"`uv run python scripts/audit_packet.py{flag} --sample`.",
        "No retrieval data (runs, ranks, snippets or answers) is in this file (rule 3).",
        "",
        "Gold lines are marked `>` and shown in full; the 2 lines around each span are context "
        "only. The enclosing labels after the Reads-alone item come from `chunk.py` and are "
        "reference only (not gold, not scored). A question passes when every checklist item is "
        "yes; the items are judged independently (EVALS §3 rule 1). Report failures as count/18 "
        "with the one-sided 95% Clopper–Pearson upper bound (EVALS §3 rule 7).",
        "",
        "Strata: " + ", ".join(f"{k} {v}" for k, v in sample["strata_sizes"].items()),
        "",
        "---",
        "",
    ]
    body, n = [], 0
    for group, ids in sample["sample"].items():
        for qid in ids:
            n += 1
            body.append(
                markdown_packet(questions[qid], audits[qid], version, mech.get(qid), group, n)
            )
    return "\n".join(head) + "\n".join(body)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--v2", action="store_true", help="show the audited gold v2")
    ap.add_argument("--v2-1", action="store_true", help="show gold v2.1 (D-034)")
    ap.add_argument("--draw", type=int, metavar="SEED", help="draw the rule 7 sample")
    ap.add_argument("--sample", action="store_true", help="write the rule 7 Markdown packet")
    ap.add_argument("--force", action="store_true", help="overwrite an existing sample/packet")
    args = ap.parse_args()
    version = "2.1" if args.v2_1 else "2"
    audited = args.v2 or args.v2_1 or args.sample or args.draw is not None
    questions = {q["id"]: q for f in QUESTION_FILES for q in load(f)}
    runs = sorted(AUDIT_DIR.glob("*_gold_mutation.jsonl"))
    mech = {r["id"]: r for r in load(runs[-1])} if runs else {}
    audits = {r["id"]: r for r in load(VERSIONS[version]["audit"])} if audited else {}
    if args.draw is not None:
        sample = draw_sample(audits, args.draw, version)
        text = json.dumps(sample, indent=2, ensure_ascii=False) + "\n"
        write_new(VERSIONS[version]["sample"], text, args.force)
    if args.sample:
        text = sample_packet(questions, audits, mech, version)
        write_new(VERSIONS[version]["packet"], text, args.force)
    if args.draw is not None or args.sample:
        return
    for qid in sorted(set(args.ids)):
        if audited and qid not in audits:
            raise SystemExit(f"{qid} has no gold v{version} record")
        print_packet(questions[qid], audits.get(qid), mech.get(qid), version if audited else "1")


if __name__ == "__main__":
    main()
