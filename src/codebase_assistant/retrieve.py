"""Hybrid candidates: rg snippets + vector chunks -> one list for the reranker (ROADMAP 1.8)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from codebase_assistant.search import Snippet

if TYPE_CHECKING:
    from codebase_assistant.chunk import Chunk


def chunk_to_snippet(c: Chunk) -> Snippet:
    """A vector chunk in the Snippet shape the reranker takes (match_line = first line)."""
    return Snippet(c.path, c.start_line, c.end_line, c.start_line, c.text)


def merge_candidates(rg_snippets: list[Snippet], vector_chunks: list[Chunk]) -> list[Snippet]:
    """[H] One candidate list from both sources, without showing the same lines twice.

    Decide and document:
    - order (it matters only for ties and for debugging, since the reranker re-sorts);
    - what counts as a duplicate: same path and overlapping lines? fully contained?
      An rg snippet is ±5 lines; a chunk is a whole function or section, so a chunk often
      contains several rg snippets. Which one do you keep, and why?
    """
    merged: list[Snippet] = list(rg_snippets)

    for c in vector_chunks:
        s = chunk_to_snippet(c)

        is_already_contained = any(
            existing.path == s.path
            and existing.start_line <= s.start_line
            and existing.end_line >= s.end_line
            for existing in merged
        )
        if is_already_contained:
            continue

        merged = [
            existing
            for existing in merged
            if not (
                existing.path == s.path
                and s.start_line <= existing.start_line
                and s.end_line >= existing.end_line
            )
        ]

        merged.append(s)

    return merged
