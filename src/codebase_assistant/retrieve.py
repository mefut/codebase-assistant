"""Hybrid candidates: rg snippets + vector chunks -> one list for the reranker (ROADMAP 1.8)."""

from __future__ import annotations

from dataclasses import replace

from codebase_assistant.chunk import Chunk, chunk_label
from codebase_assistant.search import Snippet


def chunk_to_snippet(c: Chunk) -> Snippet:
    """A vector chunk in the Snippet shape the reranker takes (match_line = first line)."""
    return Snippet(c.path, c.start_line, c.end_line, c.start_line, c.text, label=chunk_label(c))


def label_snippets(
    snippets: list[Snippet], chunks_by_path: dict[str, list[Chunk]]
) -> list[Snippet]:
    """Gİve each rg snippet the label of the chunk that contains its match line"""
    out = []
    for s in snippets:
        label = s.path
        for c in chunks_by_path.get(s.path, ()):
            if c.start_line <= s.match_line <= c.end_line:
                label = chunk_label(c)
                break
        out.append(replace(s, label=label))
    return out


def merge_candidates(rg_snippets: list[Snippet], vector_chunks: list[Chunk]) -> list[Snippet]:
    """keep both rg snippets and vector chunks (deduped only on exact span match).
    Overlap deduplication happens after reranking in dedupe_ranked().
    """
    merged: list[Snippet] = list(rg_snippets)
    seen_spans = {(s.path, s.start_line, s.end_line) for s in merged}

    for c in vector_chunks:
        span = (c.path, c.start_line, c.end_line)
        if span not in seen_spans:
            seen_spans.add(span)
            merged.append(chunk_to_snippet(c))

    return merged


def dedupe_ranked(ranked: list[Snippet], top_k: int = 8) -> list[Snippet]:
    """Walk the reranked list best-first, keep a snippet unless an already kept one
    overlaps it (same path, any shared line), stop at top_k.
    """
    kept: list[Snippet] = []
    for s in ranked:
        overlaps = any(
            k.path == s.path and not (s.end_line < k.start_line or s.start_line > k.end_line)
            for k in kept
        )
        if not overlaps:
            kept.append(s)
            if len(kept) == top_k:
                break
    return kept
