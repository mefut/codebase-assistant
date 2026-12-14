"""dedupe_ranked drops a snippet only when a higher-ranked kept snippet fully contains it."""

from codebase_assistant.retrieve import dedupe_ranked
from codebase_assistant.search import Snippet


def snip(path: str, start: int, end: int) -> Snippet:
    return Snippet(path, start, end, start, "")


def spans(snippets: list[Snippet]) -> list[tuple[str, int, int]]:
    return [(s.path, s.start_line, s.end_line) for s in snippets]


def test_contained_snippet_is_dropped():
    ranked = [snip("a.py", 10, 50), snip("a.py", 20, 30)]
    assert spans(dedupe_ranked(ranked)) == [("a.py", 10, 50)]


def test_identical_span_is_dropped():
    ranked = [snip("a.py", 10, 20), snip("a.py", 10, 20)]
    assert spans(dedupe_ranked(ranked)) == [("a.py", 10, 20)]


def test_partial_overlap_is_kept():
    ranked = [snip("a.py", 1, 7), snip("a.py", 1, 8)]
    assert spans(dedupe_ranked(ranked)) == [("a.py", 1, 7), ("a.py", 1, 8)]


def test_wider_enclosing_chunk_after_narrow_snippet_is_kept():
    ranked = [snip("routing.py", 3410, 3420), snip("routing.py", 3415, 3628)]
    assert spans(dedupe_ranked(ranked)) == [
        ("routing.py", 3410, 3420),
        ("routing.py", 3415, 3628),
    ]


def test_same_lines_in_another_file_are_kept():
    ranked = [snip("a.py", 1, 50), snip("b.py", 10, 20)]
    assert spans(dedupe_ranked(ranked)) == [("a.py", 1, 50), ("b.py", 10, 20)]


def test_stops_at_top_k():
    ranked = [snip("a.py", n, n) for n in range(1, 11)]
    assert len(dedupe_ranked(ranked, top_k=3)) == 3
