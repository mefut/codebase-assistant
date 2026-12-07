"""Build (or update) the vector index over the corpus, and measure the chunks.

    uv run python scripts/build_index.py --stats-only   # chunk + token stats, no GPU
    uv run python scripts/build_index.py                # embed, save to data/index/

--stats-only is the first thing to run after writing chunk.py: it tells you how many
chunks there are and how long they are, which sets embed.MAX_LENGTH
"""

import argparse
import time
from collections import Counter
from pathlib import Path

from codebase_assistant.chunk import chunk_corpus
from codebase_assistant.index import INDEX_DIR, VectorIndex, embed_text

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "data" / "fastapi"


def pct(values: list[int], p: float) -> int:
    s = sorted(values)
    return s[min(len(s) - 1, int(p * len(s)))]


def stats(repo: Path) -> None:
    from transformers import AutoTokenizer

    from codebase_assistant.embed import MODEL_NAME

    t = time.perf_counter()
    chunks = chunk_corpus(repo)
    print(f"{len(chunks)} chunks in {time.perf_counter() - t:.1f} s")
    print("by kind:", dict(Counter(c.kind for c in chunks)))
    print("by top folder:", dict(Counter(c.path.split("/")[0] for c in chunks)))

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    lengths = [len(tok(embed_text(c), add_special_tokens=False)["input_ids"]) for c in chunks]
    print(
        f"tokens: median {pct(lengths, 0.5)}, p90 {pct(lengths, 0.9)}, p95 {pct(lengths, 0.95)}, "
        f"p99 {pct(lengths, 0.99)}, max {max(lengths)}"
    )
    for cap in (256, 512, 1024, 2048, 4096):
        print(f"  over {cap}: {sum(n > cap for n in lengths)}")
    longest = sorted(zip(lengths, chunks, strict=False), key=lambda x: -x[0])[:5]
    for n, c in longest:
        print(f"  {n:6} {c.path}:{c.start_line}-{c.end_line} ({c.kind} {c.name})")


def build(repo: Path) -> None:
    import torch

    from codebase_assistant.embed import BATCH_SIZE, MAX_LENGTH, Embedder

    old = VectorIndex.load() if (INDEX_DIR / "vectors.npy").exists() else None
    t = time.perf_counter()
    embedder = Embedder()
    secs = time.perf_counter() - t
    print(f"Embedder loaded in {secs:.1f} s (max_length {MAX_LENGTH}, batch {BATCH_SIZE})")
    t = time.perf_counter()
    index, info = VectorIndex.build(repo, embedder, old=old)
    secs = time.perf_counter() - t
    index.save()
    print(f"{info} in {secs:.1f} s -> {INDEX_DIR}")
    if torch.cuda.is_available():
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stats-only", action="store_true")
    args = parser.parse_args()
    stats(REPO) if args.stats_only else build(REPO)


if __name__ == "__main__":
    main()
