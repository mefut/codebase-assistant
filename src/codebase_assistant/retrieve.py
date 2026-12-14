"""Hybrid candidates: rg snippets + vector chunks -> one list for the reranker (ROADMAP 1.8)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from codebase_assistant.chunk import Chunk, chunk_label
from codebase_assistant.index import VectorIndex
from codebase_assistant.rerank import format_document
from codebase_assistant.search import Snippet, build_snippets


@dataclass
class Retrieved:
    """Every stage's output for one question, so a caller can trace where gold went."""

    rg: list[Snippet]  # labelled rg snippets kept, in rg order (≤ rg_k)
    vector: list[tuple[float, Chunk]]  # (cosine score, chunk), best first (≤ vec_k)
    pool: list[Snippet]  # merge_candidates(rg, vector chunks)
    scores: list[float]  # reranker score per pool item, same order as pool
    ranked: list[Snippet]  # pool sorted by score, after dedupe_ranked, best first


class HybridRetriever:
    def __init__(self, index: VectorIndex, reranker, repo_root: Path, embedder=None) -> None:
        self.index = index
        self.reranker = reranker
        self.repo_root = repo_root
        self.embedder = embedder
        # Group the index's chunks by file path once, when the retriever is created
        self.chunks_by_path: dict[str, list[Chunk]] = {}
        for chunk in self.index.chunks:
            self.chunks_by_path.setdefault(chunk.path, []).append(chunk)

    def rg_candidates(
        self, patterns: list[str], k: int, *, stats: dict[str, int] | None = None
    ) -> list[Snippet]:
        """ripgrep search with LLM generated patterns"""
        if k <= 0:
            return []
        # run ripgrep with (SVG/base64) filter and generate +-5 snippets
        snippets = build_snippets(patterns, self.repo_root, k=k, stats=stats)
        # add AST function/class label to each piece
        return label_snippets(snippets, self.chunks_by_path)

    def vector_candidates(self, query_vector, k: int) -> list[tuple[float, Chunk]]:
        # Retrieves the top k chunks that are closest to the query vector in terms of cos similarity
        return self.index.search(query_vector, k)

    def rank(self, question: str, pool: list[Snippet]) -> tuple[list[float], list[Snippet]]:
        """ranks merged pool via rerank"""
        # pool object contains merged pieces
        documents = [format_document(snippet) for snippet in pool]
        scores = self.reranker.score(question, documents)
        score_and_snippet = zip(scores, pool, strict=True)
        ordered = sorted(score_and_snippet, key=lambda pair: pair[0], reverse=True)
        ranked_snippets = [snippet for _, snippet in ordered]
        ranked = dedupe_ranked(ranked_snippets, top_k=len(pool))
        return scores, ranked

    def retrieve(
        self,
        question: str,
        patterns: list[str],
        rg_k: int = 32,
        vec_k: int = 8,
        query_vector=None,
    ) -> Retrieved:
        """Runs whole hybrit Retrieval((R)AG) pipeline end-to-end"""
        if query_vector is None:  # if question vector is not calculated before(not cached)
            if self.embedder is None:
                raise ValueError("Provide query_vector or configure an embedder!")
            query_vector = self.embedder.embed_query(question)
        # step 1: gather rg candidates
        rg = self.rg_candidates(patterns, rg_k)
        # step 2: gather vector search candidates
        vector = self.vector_candidates(query_vector, vec_k)
        # Only get Chunk, not skore
        vector_chunks = [chunk for _, chunk in vector]
        # step 3: merge both to pool
        pool = merge_candidates(rg, vector_chunks)
        # step 4,5: score pool, list via reranker and clean duplicates
        scores, ranked = self.rank(question, pool)

        return Retrieved(rg=rg, vector=vector, pool=pool, scores=scores, ranked=ranked)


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
    fully contains it (same path, every line already shown), stop at top_k.
    A partial overlap is kept: dropping it lost gold that the kept snippet did not show (n041).
    """
    kept: list[Snippet] = []
    for s in ranked:
        contained = any(
            k.path == s.path and k.start_line <= s.start_line and k.end_line >= s.end_line
            for k in kept
        )
        if not contained:
            kept.append(s)
            if len(kept) == top_k:
                break
    return kept
