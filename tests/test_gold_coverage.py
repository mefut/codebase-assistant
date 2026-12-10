"""Expected behaviour of the full-coverage metrics in scripts/eval_common.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from eval_common import full_gold_rank, gold_line_coverage  # noqa: E402

from codebase_assistant.search import Snippet  # noqa: E402


def snip(path: str, start: int, end: int) -> Snippet:
    return Snippet(path, start, end, start, "")


GOLD = [{"path": "fastapi/openapi/utils.py", "start_line": 509, "end_line": 515}]


def test_partial_overlap_is_partial_coverage():
    # item 12 / n024: the snippet starts at 513, the deciding lines 509-512 are missing
    assert gold_line_coverage([snip("fastapi/openapi/utils.py", 513, 523)], GOLD) == 3 / 7


def test_two_snippets_together_cover_everything():
    s = [snip("fastapi/openapi/utils.py", 505, 511), snip("fastapi/openapi/utils.py", 510, 520)]
    assert gold_line_coverage(s, GOLD) == 1.0


def test_same_lines_in_another_file_do_not_count():
    assert gold_line_coverage([snip("fastapi/routing.py", 500, 520)], GOLD) == 0.0


def test_multiple_gold_spans_count_lines_across_spans():
    gold = GOLD + [{"path": "fastapi/routing.py", "start_line": 1, "end_line": 3}]
    s = [snip("fastapi/routing.py", 1, 10)]  # 3 of 10 gold lines
    assert gold_line_coverage(s, gold) == 3 / 10


def test_empty_gold_is_not_scored():
    with pytest.raises(ValueError):
        gold_line_coverage([snip("fastapi/routing.py", 1, 2)], [])


def test_full_rank_is_where_the_last_gold_line_arrives():
    s = [
        snip("fastapi/openapi/utils.py", 513, 523),  # rank 1: partial
        snip("fastapi/routing.py", 1, 10),  # rank 2: unrelated
        snip("fastapi/openapi/utils.py", 500, 512),  # rank 3: completes 509-512
    ]
    assert full_gold_rank(s, GOLD) == 3


def test_full_rank_none_when_never_complete():
    assert full_gold_rank([snip("fastapi/openapi/utils.py", 513, 523)], GOLD) is None
