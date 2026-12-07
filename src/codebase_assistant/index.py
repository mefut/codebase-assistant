"""On-disk vector index over corpus chunks.

Storage (decision: NumPy brute force first; FAISS/LanceDB only if search gets slow):
    data/index/vectors.npy   float32 (n_chunks, dim), L2-normalized rows
    data/index/chunks.jsonl  one Chunk per line, same order as the rows
    data/index/files.json    {path: sha256 of the file text}  -> re-embed only changed files
    data/index/meta.json     what the vectors were made from (embed format, model, max_length);
                             if it differs from the current settings, nothing is reused

The embedder sees embed_text(chunk): the chunk's lines WITHOUT the "N: " prefixes
(measured: prefixes were 26% of all embedded tokens). Chunk.text keeps the prefixes,
because the reranker and the answering LLM need line numbers to cite.

data/ is gitignored, so the index is rebuilt locally with scripts/build_index.py.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from codebase_assistant.chunk import Chunk, chunk_file, corpus_files

INDEX_DIR = Path(__file__).resolve().parents[2] / "data" / "index"
EMBED_FORMAT = "plain-v1"  # bump when embed_text changes, so old vectors are not reused


def embed_text(c: Chunk) -> str:
    """The chunk's source lines without the "N: " prefixes that Chunk.text carries."""
    out = []
    for i, line in enumerate(c.text.split("\n")):
        prefix = f"{c.start_line + i}: "
        assert line.startswith(prefix), (c.path, c.start_line, i)
        out.append(line[len(prefix) :])
    return "\n".join(out)


def current_meta() -> dict:
    from codebase_assistant.embed import MAX_LENGTH, MODEL_NAME

    return {"embed_format": EMBED_FORMAT, "model": MODEL_NAME, "max_length": MAX_LENGTH}


def file_hash(repo_root: Path, path: str) -> str:
    return hashlib.sha256((repo_root / path).read_bytes()).hexdigest()


class VectorIndex:
    def __init__(
        self,
        chunks: list[Chunk],
        vectors: np.ndarray,
        hashes: dict[str, str],
        meta: dict | None = None,
    ) -> None:
        assert len(chunks) == len(vectors)
        self.chunks = chunks
        self.vectors = vectors
        self.hashes = hashes
        self.meta = meta or {}

    def save(self, index_dir: Path = INDEX_DIR) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(index_dir / "vectors.npy", self.vectors)
        with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
        (index_dir / "files.json").write_text(json.dumps(self.hashes, indent=0), encoding="utf-8")
        (index_dir / "meta.json").write_text(json.dumps(self.meta, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, index_dir: Path = INDEX_DIR) -> VectorIndex:
        vectors = np.load(index_dir / "vectors.npy")
        with (index_dir / "chunks.jsonl").open(encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
        hashes = json.loads((index_dir / "files.json").read_text(encoding="utf-8"))
        meta_path = index_dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        return cls(chunks, vectors, hashes, meta)

    @classmethod
    def build(
        cls, repo_root: Path, embedder, old: VectorIndex | None = None
    ) -> tuple[VectorIndex, dict]:
        """Chunk every corpus file; reuse old vectors for files whose hash is unchanged,
        but only if the old index was made with the same meta (format, model, max_length)."""
        paths = corpus_files(repo_root)
        hashes = {p: file_hash(repo_root, p) for p in paths}
        meta = current_meta()
        reuse = {}
        if old is not None and old.meta == meta:
            for c, v in zip(old.chunks, old.vectors, strict=False):
                if old.hashes.get(c.path) == hashes.get(c.path):
                    reuse.setdefault(c.path, []).append((c, v))

        chunks, vectors, to_embed = [], [], []
        for p in paths:
            if p in reuse:
                for c, v in reuse[p]:
                    chunks.append(c)
                    vectors.append(v)
            else:
                for c in chunk_file(repo_root, p):
                    to_embed.append(len(chunks))
                    chunks.append(c)
                    vectors.append(None)

        if to_embed:
            new = embedder.embed_documents([embed_text(chunks[i]) for i in to_embed])
            for i, v in zip(to_embed, new, strict=False):
                vectors[i] = v
        stats = {
            "files": len(paths),
            "chunks": len(chunks),
            "embedded": len(to_embed),
            "reused": len(chunks) - len(to_embed),
        }
        return cls(chunks, np.stack(vectors).astype(np.float32), hashes, meta), stats

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[float, Chunk]]:
        """The k chunks most similar to query_vector, best first, as (score, chunk).

        Rows and the query are L2-normalized, so cosine similarity = dot product.
        """
        if k <= 0 or len(self.chunks) == 0:
            return []

        scores = self.vectors @ query_vector  # dot product = cosine similarity
        k = min(k, len(scores))
        top_k_unsorted = np.argpartition(scores, -k)[-k:]
        top = top_k_unsorted[np.argsort(scores[top_k_unsorted])[::-1]]

        return [(float(scores[i]), self.chunks[i]) for i in top]
