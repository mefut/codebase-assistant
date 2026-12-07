"""Retrieval eval with a per-stage trace: rg + vector search -> merge -> reranker -> top 8.

Retrieval only: it reuses the saved search patterns (eval_common.PATTERN_RUNS, reasoning on)
and never calls the answering LLM. One setting (rg k, vector k) per
run, always on all 85 answerable questions (--only for a one-question smoke test).

Each question writes one trace row to evals/runs/<stamp>_hybrid_<model>_rg<k>_vec<k>.jsonl
with every stage's output, timing and cost, and where the gold lines sit after each stage:
    rg      all snippets the patterns find, in rg's order; gold rank in that full list
    vector  top 100 chunks by cosine score; gold rank and score
    merge   the pool that goes to the reranker; what the merge dropped; pool tokens
    rerank  every pool document's score; gold rank after reranking; requests, cache, tokens
The summary then says, per question, at which stage gold was lost.

--grid prints the recall grid instead: gold-in-pool for 16 (rg k, vector k) pairs, no
reranker, no API. Use it once after a change to chunking, filtering or the index.

    uv run python scripts/eval_hybrid.py --rg 32 --vec 8
    uv run python scripts/eval_hybrid.py --only q02          # smoke test
    uv run python scripts/eval_hybrid.py --grid              # grid only, no reranking
"""

import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from eval_common import (
    REAL_USER_SOURCES,
    REPO,
    ROOT,
    RUNS,
    gold_rank,
    load_jsonl,
    load_pattern_records,
    load_questions,
)

from codebase_assistant.embed import MAX_LENGTH, format_query
from codebase_assistant.embed import MODEL_NAME as EMBED_MODEL
from codebase_assistant.index import INDEX_DIR
from codebase_assistant.rerank import format_document
from codebase_assistant.search import MAX_LINE_CHARS, MAX_SNIPPET_CHARS, build_snippets

RG_GRID = [16, 32, 64, 128]
VEC_GRID = [8, 16, 32, 64]
VEC_TRACE = 100  # how deep to look for gold in the vector ranking (only the first k are used)
HIT_AT = [4, 8, 12, 16]  # gold within the first n after reranking
QUERY_VECTORS = ROOT / "data" / "eval_query_vectors.npy"  # row i belongs to key i in the .json


def median(xs: list[float]) -> float:
    return sorted(xs)[len(xs) // 2] if xs else float("nan")


def span(s) -> list:
    return [s.path, s.start_line, s.end_line]


def query_key(question: str) -> str:
    """Changes when the embedding model, its max length or the query format changes."""
    blob = json.dumps([EMBED_MODEL, MAX_LENGTH, format_query(question)], ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def query_vectors(questions: list[str]) -> tuple[list[np.ndarray], list[bool], float]:
    """Vectors in question order, embedding only those not yet on disk.
    Returns (vectors, was_cached per question, seconds spent embedding)."""
    keys_path = QUERY_VECTORS.with_suffix(".json")
    cached: dict[str, np.ndarray] = {}
    if QUERY_VECTORS.exists() and keys_path.exists():
        keys = json.loads(keys_path.read_text(encoding="utf-8"))
        matrix = np.load(QUERY_VECTORS)
        if len(keys) == len(matrix):
            cached = dict(zip(keys, matrix, strict=True))
    was_cached = [query_key(q) in cached for q in questions]
    missing = [q for q in dict.fromkeys(questions) if query_key(q) not in cached]
    seconds = 0.0
    if missing:
        from codebase_assistant.embed import Embedder

        embedder = Embedder()
        t = time.perf_counter()
        for q in missing:
            cached[query_key(q)] = embedder.embed_query(q)
        seconds = time.perf_counter() - t
        embedder.close()
        QUERY_VECTORS.parent.mkdir(parents=True, exist_ok=True)
        np.save(QUERY_VECTORS, np.stack(list(cached.values())).astype(np.float32))
        keys_path.write_text(json.dumps(list(cached)), encoding="utf-8")
    return [cached[query_key(q)] for q in questions], was_cached, seconds


def git_commit() -> str:
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
    return r.stdout.strip() + ("+uncommitted" if dirty.stdout.strip() else "")


def lost_at(row: dict) -> str:
    """The stage where gold dropped out of the top 8."""
    if row["rerank"]["gold_rank"] is not None and row["rerank"]["gold_rank"] <= 8:
        return "in top 8"
    if row["merge"]["gold_rank"] is not None:
        return "in pool, reranked below 8"
    if row["rg"]["gold_rank"] is None and row["vector"]["gold_rank"] is None:
        return "neither source found it"
    return "found, but cut by rg k / vector k / merge"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--rg", type=int, default=32, help="rg snippets kept (in rg order)")
    parser.add_argument("--vec", type=int, default=8, help="vector chunks kept (by score)")
    parser.add_argument("--grid", action="store_true", help="only the recall grid, no reranking")
    parser.add_argument("--only", nargs="+", help="question ids, e.g. a one-question smoke test")
    parser.add_argument("--resume", type=Path, help="trace file to continue")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    from codebase_assistant.index import VectorIndex
    from codebase_assistant.retrieve import dedupe_ranked, label_snippets, merge_candidates

    questions = load_questions()
    records = load_pattern_records(questions)
    if args.only:
        records = [r for r in records if r["id"] in set(args.only)]
    n = len(records)
    real = {r["id"] for r in records if questions[r["id"]].get("source") in REAL_USER_SOURCES}
    print(f"{n} questions ({len(real)} from real users), index {args.index_dir}")

    vectors, was_cached, embed_s = query_vectors([r["question"] for r in records])
    print(f"query vectors: {sum(was_cached)} cached, {n - sum(was_cached)} embedded now")
    index = VectorIndex.load(args.index_dir)
    chunks_by_path: dict[str, list] = {}  # for label_snippets: rg snippet -> its chunk's label
    for c in index.chunks:
        chunks_by_path.setdefault(c.path, []).append(c)
    tok = AutoTokenizer.from_pretrained(EMBED_MODEL)  # Qwen tokenizer as a token-count proxy
    n_tokens: dict[tuple, int] = {}

    def tokens(s) -> int:
        key = (s.path, s.start_line, s.end_line)
        if key not in n_tokens:
            n_tokens[key] = len(tok(format_document(s), add_special_tokens=False)["input_ids"])
        return n_tokens[key]

    # ---- stages that need no API: rg (all snippets) and vector search (top 100) ----
    rg_all, rg_s, rg_filter, vec_all, vec_s = {}, {}, {}, {}, {}
    for r, v in zip(records, vectors, strict=True):
        t = time.perf_counter()
        rg_filter[r["id"]] = {}  # long-line filter counts, over all rg matches
        found = build_snippets(r["patterns"], REPO, k=10_000, stats=rg_filter[r["id"]])
        rg_all[r["id"]] = label_snippets(found, chunks_by_path)
        rg_s[r["id"]] = time.perf_counter() - t
        t = time.perf_counter()
        vec_all[r["id"]] = index.search(v, VEC_TRACE)  # [(score, chunk)], best first
        vec_s[r["id"]] = time.perf_counter() - t

    print(
        f"long-line filter (> {MAX_LINE_CHARS} chars), all rg matches: "
        f"{sum(s.get('match_too_long', 0) for s in rg_filter.values())} matches skipped, "
        f"{sum(s.get('context_lines_omitted', 0) for s in rg_filter.values())} context lines "
        f"omitted; snippet cap (> {MAX_SNIPPET_CHARS} chars): "
        f"{sum(s.get('snippet_too_long', 0) for s in rg_filter.values())} snippets dropped, "
        f"{sum(s.get('match_in_dropped_range', 0) for s in rg_filter.values())} later matches "
        f"inside dropped ranges skipped; "
        f"in {sum(bool(s) for s in rg_filter.values())} of {n} questions"
    )

    def pool(rid: str, rg: int, vec: int):
        return merge_candidates(rg_all[rid][:rg], [c for _, c in vec_all[rid][:vec]])

    if args.grid:
        print("\nrecall grid: gold anywhere in the pool, all / real users; median size; tokens")
        print(f"{'rg k':>5} {'vec k':>5} {'recall':>8} {'real':>6} {'size':>5} {'tokens':>7}")
        for rg in RG_GRID:
            for vec in VEC_GRID:
                got, got_real, sizes, toks = 0, 0, [], []
                for r in records:
                    p = pool(r["id"], rg, vec)
                    found = gold_rank(p, questions[r["id"]]["gold"]) is not None
                    got += found
                    got_real += found and r["id"] in real
                    sizes.append(len(p))
                    toks.append(sum(tokens(s) for s in p))
                print(
                    f"{rg:>5} {vec:>5} {got:>5}/{n} {got_real:>3}/{len(real)} "
                    f"{median(sizes):>5.0f} {median(toks):>7.0f}"
                )
        return

    # ---- merge + rerank, one trace row per question ----
    from codebase_assistant.rerank_api import ApiReranker

    reranker = ApiReranker()
    run_config = {
        "reranker": f"{reranker.provider}/{reranker.model}",
        "embedder": EMBED_MODEL,
        "index_dir": str(args.index_dir),
        "index_meta": index.meta,
        "max_line_chars": MAX_LINE_CHARS,
        "max_snippet_chars": MAX_SNIPPET_CHARS,
        "merge": "keep both, dedupe overlaps after rerank",
        "labels": True,
        "rg_k": args.rg,
        "vec_k": args.vec,
        "git": git_commit(),
    }
    tag = f"{reranker.model.replace('/', '_').replace(':', '_')}_rg{args.rg}_vec{args.vec}"
    out_path = args.resume or RUNS / f"{datetime.now():%Y%m%d-%H%M%S}_hybrid_{tag}.jsonl"
    rows = load_jsonl(args.resume) if args.resume else []
    done = {d["id"] for d in rows}
    print(f"reranker {run_config['reranker']}, rg {args.rg} + vector {args.vec}")
    print("gold rank after each stage ('.' = absent)")
    print(f"{'id':5} {'rg':>5} {'vec':>5} {'pool':>5} {'rerank':>6}  result")

    with out_path.open("a", encoding="utf-8") as f:
        for r, cached in zip(records, was_cached, strict=True):
            rid, gold = r["id"], questions[r["id"]]["gold"]
            if rid in done:
                continue
            rg_kept = rg_all[rid][: args.rg]
            vec_kept = vec_all[rid][: args.vec]
            t = time.perf_counter()
            p = pool(rid, args.rg, args.vec)
            merge_s = time.perf_counter() - t
            in_pool = {tuple(span(s)) for s in p}

            calls0, hits0, tokens0 = reranker.calls, reranker.cache_hits, reranker.tokens
            splits0 = reranker.splits
            error = None
            t = time.perf_counter()
            try:
                scores = reranker.score(r["question"], [format_document(s) for s in p])
            except Exception as e:  # keep the trace; the summary counts errors
                scores, error = [float("nan")] * len(p), f"{type(e).__name__}: {e}"[:300]
            rerank_s = time.perf_counter() - t
            ranked = sorted(zip(scores, p, strict=True), key=lambda x: x[0], reverse=True)
            # keep the best-scoring of overlapping texts (merge keeps rg snippet + its chunk)
            ranked_snips = dedupe_ranked([s for _, s in ranked], top_k=len(ranked))
            g_rerank = None if error else gold_rank(ranked_snips, gold)
            g_vec = gold_rank([c for _, c in vec_all[rid]], gold)

            row = {
                "id": rid,
                "source": questions[rid].get("source"),
                "question": r["question"],
                "patterns": r["patterns"],
                "config": run_config,
                "rg": {
                    "seconds": round(rg_s[rid], 3),
                    "snippets_found": len(rg_all[rid]),
                    "match_too_long": rg_filter[rid].get("match_too_long", 0),
                    "context_lines_omitted": rg_filter[rid].get("context_lines_omitted", 0),
                    "snippet_too_long": rg_filter[rid].get("snippet_too_long", 0),
                    "match_in_dropped_range": rg_filter[rid].get("match_in_dropped_range", 0),
                    "kept": len(rg_kept),
                    "gold_rank": gold_rank(rg_all[rid], gold),  # in the full rg list
                },
                "vector": {
                    "query_vector_cached": cached,
                    "seconds": round(vec_s[rid], 4),
                    "kept": len(vec_kept),
                    "top": [[*span(c), round(float(sc), 4)] for sc, c in vec_kept],
                    "gold_rank": g_vec,  # in the top VEC_TRACE
                    "gold_score": round(float(vec_all[rid][g_vec - 1][0]), 4) if g_vec else None,
                },
                "merge": {
                    "seconds": round(merge_s, 4),
                    "pool_size": len(p),
                    "rg_snippets_replaced": sum(tuple(span(s)) not in in_pool for s in rg_kept),
                    "vector_chunks_dropped": sum(
                        tuple(span(c)) not in in_pool for _, c in vec_kept
                    ),
                    "pool_tokens": sum(tokens(s) for s in p),
                    "gold_rank": gold_rank(p, gold),  # before reranking
                },
                "rerank": {
                    "seconds": round(rerank_s, 2),
                    "requests": reranker.calls - calls0,  # retries and splits included
                    "cache_hit": reranker.cache_hits > hits0,
                    "splits": reranker.splits - splits0,
                    "api_tokens": reranker.tokens - tokens0,
                    "gold_rank": g_rerank,
                    "dropped_as_overlap": len(ranked) - len(ranked_snips),
                    "scores": [[*span(s), round(sc, 6)] for sc, s in ranked],
                },
                "hit_at": {str(k): g_rerank is not None and g_rerank <= k for k in HIT_AT},
                "top8": [span(s) for s in ranked_snips[:8]],
                "error": error,
            }
            row["lost_at"] = "error" if error else lost_at(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
            print(
                f"{rid:5} {row['rg']['gold_rank'] or '.':>5} {g_vec or '.':>5} "
                f"{row['merge']['gold_rank'] or '.':>5} {g_rerank or '.':>6}  {row['lost_at']}",
                flush=True,
            )
    reranker.close()

    # ---- summary ----
    ids = {r["id"] for r in records}
    rows = [x for x in rows if x["id"] in ids]
    print("\ncolumns: rg = rank in all rg snippets, vec = rank in vector top 100,")
    print("         pool = rank before reranking, rerank = rank after reranking")
    for k in HIT_AT:
        hits = [x for x in rows if x["hit_at"][str(k)]]
        n_real = sum(x["id"] in real for x in hits)
        print(f"gold in top {k:>2}: {len(hits)}/{len(rows)} (real users {n_real}/{len(real)})")
    print(f"pool recall: {sum(x['merge']['gold_rank'] is not None for x in rows)}/{len(rows)}")
    stages: dict[str, int] = {}
    for x in rows:
        stages[x["lost_at"]] = stages.get(x["lost_at"], 0) + 1
    for stage, count in sorted(stages.items(), key=lambda kv: -kv[1]):
        print(f"  {count:>3}  {stage}")
    for name in ("rg", "vector", "merge", "rerank"):
        s = [x[name]["seconds"] for x in rows]
        print(f"seconds {name:6}: median {median(s):.3f}, max {max(s):.3f}")
    if embed_s:
        print(f"seconds embed : {embed_s:.1f} total for {n - sum(was_cached)} questions")
    print(
        f"pool: median {median([x['merge']['pool_size'] for x in rows]):.0f} docs, "
        f"{median([x['merge']['pool_tokens'] for x in rows]):.0f} tokens (Qwen count)"
    )
    print(
        f"rerank API: {sum(x['rerank']['requests'] for x in rows)} requests, "
        f"{sum(x['rerank']['cache_hit'] for x in rows)} cache hits, "
        f"{sum(x['rerank']['api_tokens'] for x in rows)} tokens, "
        f"{sum(x['rerank']['splits'] for x in rows)} splits, "
        f"{sum(x['error'] is not None for x in rows)} errors"
    )
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
