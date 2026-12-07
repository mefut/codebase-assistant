"""Rerank through a hosted /rerank API with a disk cache.

Same rerank(query, snippets, top_k) interface as rerank.Reranker, so eval scripts can swap them.
Provider and model come from config.py (RERANK_PROVIDER, RERANK_MODEL).

Both providers use the same request and response shape (measured 2026-12-06/07):
    POST {"model", "query", "documents": [str, ...]}
    ->   {"results": [{"index": i, "relevance_score": float}, ...], "usage": {"total_tokens"}}
"index" points back into the documents we sent.

Disk cache: every successful request is saved under data/cache/rerank/<sha256>.json, keyed by
sha256 of (model, query, documents). A repeated request returns the saved scores and costs no
API call. Changing the model, the query or any document text gives a new key.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import TYPE_CHECKING

import httpx

from codebase_assistant.config import CACHE_DIR, RERANK_MODEL, RERANK_PROVIDER, RERANK_PROVIDERS
from codebase_assistant.rerank import format_document

if TYPE_CHECKING:
    from pathlib import Path

    from codebase_assistant.search import Snippet

MAX_RETRIES = 6


class SplitAndRetry(Exception):
    """HTTP 422 that a smaller request avoids: OpenRouter's "input rejected by content safety
    screening" or Jina's 200,000-token request limit"""


def cache_key(model: str, query: str, documents: list[str]) -> str:
    blob = json.dumps([model, query, documents], ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ApiReranker:
    def __init__(
        self,
        provider: str = RERANK_PROVIDER,
        model_name: str = RERANK_MODEL,
        cache_dir: Path | None = CACHE_DIR / "rerank",
        timeout_s: float = 120,
    ) -> None:
        cfg = RERANK_PROVIDERS[provider]
        self.provider = provider
        self.model = model_name
        self.url = cfg["url"]
        self.cache_dir = cache_dir
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
        self.client = httpx.Client(
            timeout=timeout_s,
            headers={"Authorization": f"Bearer {os.environ[cfg['key_env']]}"},
        )
        self.calls = 0  # HTTP requests sent, retries and splits included
        self.cache_hits = 0  # score() calls answered from disk
        self.tokens = 0
        self.splits = 0  # times a request was split in half (safety screen or size limit)
        self.unscored = 0  # single documents still rejected alone -> scored 0.0

    def _post(self, query: str, documents: list[str]) -> list[float]:
        body = {"model": self.model, "query": query, "documents": documents}
        if self.provider == "jina":
            body["return_documents"] = False  # we only need index + score back
        for attempt in range(MAX_RETRIES):
            try:
                r = self.client.post(self.url, json=body)
            except httpx.TransportError:
                self.calls += 1
                time.sleep(min(60, 5 * 2**attempt))
                continue
            self.calls += 1
            if r.status_code == 422 and ("safety" in r.text or "too large" in r.text):
                # Jina: "Request too large; estimated total tokens exceed the maximum limit
                # of 200,000"
                raise SplitAndRetry(r.text[:200])
            if r.status_code == 429 or r.status_code >= 500:
                wait = float(r.headers.get("retry-after", 0)) or min(60, 5 * 2**attempt)
                time.sleep(wait)
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"rerank API {r.status_code}: {r.text[:300]}")
            data = r.json()
            self.tokens += data.get("usage", {}).get("total_tokens", 0)
            scores = [0.0] * len(documents)
            for item in data["results"]:
                scores[item["index"]] = item["relevance_score"]
            return scores
        raise RuntimeError(f"rerank API failed after {MAX_RETRIES} tries")

    def _score_uncached(self, query: str, documents: list[str]) -> list[float]:
        """A reranker scores each (query, document) pair on its own, so a rejected request can
        be split in half and sent again without changing any score."""
        try:
            return self._post(query, documents)
        except SplitAndRetry:
            if len(documents) == 1:
                self.unscored += 1
                return [0.0]
            self.splits += 1
            mid = len(documents) // 2
            return self._score_uncached(query, documents[:mid]) + self._score_uncached(
                query, documents[mid:]
            )

    def score(self, query: str, documents: list[str]) -> list[float]:
        """One relevance score per document, same order as `documents`."""
        if not documents:
            return []
        path = None
        if self.cache_dir is not None:
            path = self.cache_dir / f"{cache_key(self.model, query, documents)}.json"
            if path.exists():
                self.cache_hits += 1
                return json.loads(path.read_text(encoding="utf-8"))["scores"]
        unscored0 = self.unscored
        scores = self._score_uncached(query, documents)
        if path is not None and self.unscored == unscored0:  # never cache a forced 0.0
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"model": self.model, "scores": scores}), encoding="utf-8")
            tmp.replace(path)
        return scores

    def rerank(self, query: str, snippets: list[Snippet], top_k: int = 8) -> list[Snippet]:
        """The top_k snippets, most relevant first."""
        scores = self.score(query, [format_document(s) for s in snippets])
        ranked = sorted(zip(scores, snippets, strict=True), key=lambda x: x[0], reverse=True)
        return [s for _, s in ranked[:top_k]]

    def close(self) -> None:
        self.client.close()
