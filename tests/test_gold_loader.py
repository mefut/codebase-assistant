"""The eval loaders score against frozen gold v2.1 and keep v1 and v2 reproducible."""

import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import gold  # noqa: E402
from gold import GoldChangedError, gold_groups, gold_spans, with_gold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
QUESTION_FILES = [ROOT / "evals" / "questions.jsonl", ROOT / "evals" / "questions_new.jsonl"]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


@pytest.fixture
def raw() -> dict[str, dict]:
    return {q["id"]: q for f in QUESTION_FILES for q in load_jsonl(f)}


def test_active_gold_is_v2_1():
    assert gold.ACTIVE == "v2.1"


def test_v2_1_replaces_gold_of_all_85_answerable(raw):
    audited = {r["id"]: r for r in load_jsonl(ROOT / "evals" / "audit" / "gold_v2_1.jsonl")}
    questions = with_gold(raw)
    answerable = [q for q in questions.values() if q["gold"]]
    assert len(questions) == 95 and len(answerable) == 85
    for q in answerable:
        assert q["gold"] == audited[q["id"]]["gold_v2_1"]
        assert q["gold_alternatives"] == audited[q["id"]]["gold_alternatives_v2_1"]
        assert q["gold_version"] == "v2.1"
    assert all(q["gold"] == [] for q in questions.values() if q["id"] not in audited)


def test_v1_is_the_question_files_gold(raw):
    v1 = with_gold(raw, "v1")
    assert all(v1[i]["gold"] == q["gold"] for i, q in raw.items())


def test_v2_still_loads_unchanged(raw):
    audited = {
        r["id"]: r for r in load_jsonl(ROOT / "evals" / "audit" / "gold_reading_audit.jsonl")
    }
    v2 = with_gold(raw, "v2")
    assert all(v2[i]["gold"] == r["gold_v2"] for i, r in audited.items())


def test_any_span_of_any_group_counts(raw):
    q = with_gold(raw)["n038"]
    assert len(gold_groups(q)) == 3
    assert len(gold_spans(q)) == sum(len(g) for g in gold_groups(q))


def test_changed_frozen_file_is_refused(raw, tmp_path, monkeypatch):
    copy = tmp_path / "gold_v2_1.jsonl"
    shutil.copy(gold.VERSIONS["v2.1"][0], copy)
    copy.write_text(
        copy.read_text(encoding="utf-8").replace('"n001"', '"n001x"', 1), encoding="utf-8"
    )
    monkeypatch.setitem(gold.VERSIONS, "v2.1", (copy, "gold_v2_1", "gold_alternatives_v2_1"))
    monkeypatch.setattr(gold, "ROOT", tmp_path)
    with pytest.raises(GoldChangedError):
        with_gold(raw)
