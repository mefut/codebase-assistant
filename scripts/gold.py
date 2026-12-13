"""Benchmark gold: which gold version the evals score against (EVALS §3 rules 2 and 8).

v1 is the gold written in the question files. v2 (evals/audit/gold_reading_audit.jsonl) and
v2.1 (evals/audit/gold_v2_1.jsonl) are the audited versions; their files are read as they
are and never rewritten here, so v1 and v2 stay reproducible.

v2.1 is the active, frozen benchmark gold (rule 8, frozen 2026-12-14). Its file must match
the SHA-256 recorded in FROZEN (computed with CRLF read as LF, so a Windows checkout and the
git blob hash the same), so any edit to it fails loudly instead of silently changing the
benchmark.

with_gold(questions, version) returns the questions with gold and gold_alternatives taken
from that version. Unanswerable questions (empty v1 gold) keep empty gold. A question
scores its best group; the overlap hit takes any span of any group (gold_spans).
"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "evals" / "audit"
ACTIVE = "v2.1"
VERSIONS = {
    "v2": (AUDIT_DIR / "gold_reading_audit.jsonl", "gold_v2", "gold_alternatives_v2"),
    "v2.1": (AUDIT_DIR / "gold_v2_1.jsonl", "gold_v2_1", "gold_alternatives_v2_1"),
}
CHOICES = ["v1", *VERSIONS]
FROZEN = {"v2.1": "b49fb4b6108126aef70348c888857fc0041f327aab332ebe86b3401f2f0acdd0"}


class GoldChangedError(ValueError):
    """A frozen gold file no longer matches the hash recorded at the freeze."""


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_audited(version: str) -> dict[str, tuple[list[dict], list[list[dict]]]]:
    path, gold_key, alts_key = VERSIONS[version]
    pinned = FROZEN.get(version)
    if pinned is not None and file_sha256(path) != pinned:
        raise GoldChangedError(
            f"{path.relative_to(ROOT).as_posix()} differs from gold {version} as frozen "
            f"(EVALS §3 rule 8); restore it or record a new version"
        )
    records = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return {r["id"]: (r[gold_key], r[alts_key]) for r in records}


def with_gold(questions: dict[str, dict], version: str = ACTIVE) -> dict[str, dict]:
    if version == "v1":
        return {i: {**q, "gold_version": "v1"} for i, q in questions.items()}
    audited = load_audited(version)
    out = {}
    for qid, q in questions.items():
        if bool(q["gold"]) != (qid in audited):
            raise ValueError(
                f"{qid}: answerable in v1 = {bool(q['gold'])}, in gold {version} = {qid in audited}"
            )
        if qid in audited:
            gold, alts = audited[qid]
            q = {**q, "gold": gold, "gold_alternatives": alts}
        out[qid] = {**q, "gold_version": version}
    return out


def gold_groups(q: dict) -> list[list[dict]]:
    return [q["gold"], *q.get("gold_alternatives", [])]


def gold_spans(q: dict) -> list[dict]:
    return [g for group in gold_groups(q) for g in group]
