"""Answer eval questions end to end with the hybrid pipeline.
uv run python scripts/pilot.py --top-k 8
uv run python scripts/pilot.py --top-k 8 --ids q02            # one-question smoke test
"""

import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime

from eval_common import REPO, RUNS, compact_snippet, load_patterns, load_questions, query_vectors

from codebase_assistant.llm import LLMClient, LLMError, RateLimitError

PROMPT_VERSION = "v1"
REASONING = {"enabled": True}
MAX_TOKENS = 16384
RG_K, VEC_K = 32, 8  # the retrieval setting eval_hybrid.py measured (65/85 gold in top 8)

PATTERNS_PROMPT = (
    "You write ripgrep search strings to find the answer to a question in the FastAPI 0.165.0 "
    "repository (source code, English docs, doc examples, pyproject.toml). "
    "Each string is matched as exact text, case-insensitive, so use words likely to appear "
    "verbatim: function names, parameter names, config keys, error messages. "
    'Most specific first. Return JSON: {{"patterns": [...]}} with 3 to 6 patterns.\n\n'
    "Question: {question}"
)

ANSWER_SYSTEM = (
    "You answer questions about FastAPI 0.165.0 using only the snippets you are given. "
    "Cite each claim as [path:line]. If the snippets do not contain the answer, say the "
    "repository does not cover it and add nothing else. Answer in at most 5 sentences."
)


def generate_with_retry(client: LLMClient, prompt: str, **kwargs):
    for attempt in range(3):
        try:
            return client.generate(prompt, max_tokens=MAX_TOKENS, **kwargs)
        except RateLimitError:
            if attempt == 2:
                raise
            time.sleep(30)


def parse_patterns(text: str) -> list[str]:
    data = json.loads(text)
    patterns = data["patterns"]

    if not isinstance(patterns, list) or not all(
        isinstance(p, str) and p.strip() for p in patterns
    ):
        raise ValueError(f"bad patterns: {patterns!r}")
    return patterns


def format_snippets(snippets) -> str:
    if not snippets:
        return "(no snippets found)"
    return "\n\n".join(f"--- {s.path}:{s.start_line}-{s.end_line} ---\n{s.text}" for s in snippets)


def answer_question(client: LLMClient, q: dict, ctx: dict) -> dict:
    """Patterns -> HybridRetriever -> top_k snippets -> cited answer. One record per question."""
    record = {
        "id": q["id"],
        "mode": "hybrid",
        "model": client.model,
        "prompt_version": PROMPT_VERSION,
        "reasoning": REASONING,
        "question": q["question"],
        "correct": None,
        "citations_supported": None,
        "retrieval": ctx["config"],
        "patterns": None,
        "patterns_source": None,  # "saved" or "live"
        "snippets": None,
        "rerank_scores": None,
        "answer": None,
        "error": None,
        "retrieval_s": None,
        "latency_s": None,  # LLM time: patterns (if live) + answer
        "prompt_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
        "cost_usd": None,
        "pattern_reasoning": None,
        "answer_reasoning": None,
    }
    calls = []  # LLM responses, summed into the cost fields
    try:
        saved = ctx["patterns"].get(q["id"])
        if saved and not ctx["live_patterns"]:
            record["patterns"], record["patterns_source"] = saved, "saved"
        else:
            p = generate_with_retry(
                client,
                PATTERNS_PROMPT.format(question=q["question"]),
                json_mode=True,
                reasoning=REASONING,
            )
            calls.append(p)
            record["pattern_reasoning"] = p.reasoning
            record["patterns"], record["patterns_source"] = parse_patterns(p.text), "live"

        t = time.perf_counter()
        got = ctx["retriever"].retrieve(
            q["question"],
            record["patterns"],
            rg_k=RG_K,
            vec_k=VEC_K,
            query_vector=ctx["vectors"][q["id"]],
        )
        record["retrieval_s"] = round(time.perf_counter() - t, 2)
        snippets = got.ranked[: ctx["top_k"]]
        score = {id(s): sc for sc, s in zip(got.scores, got.pool, strict=True)}
        record["snippets"] = [compact_snippet(asdict(s)) for s in snippets]  # spans + hash
        record["rerank_scores"] = [round(score[id(s)], 6) for s in snippets]

        prompt = f"Question: {q['question']}\n\nSnippets:\n{format_snippets(snippets)}"
        a = generate_with_retry(client, prompt, system=ANSWER_SYSTEM, reasoning=REASONING)
        calls.append(a)
        record["answer"] = a.text
        record["answer_reasoning"] = a.reasoning
    except (LLMError, ValueError, KeyError, TypeError, RuntimeError) as e:
        record["error"] = f"{type(e).__name__}: {e}"
    if calls:
        record.update(
            {
                "latency_s": round(sum(c.latency_ms for c in calls) / 1000, 2),
                "prompt_tokens": sum(c.prompt_tokens for c in calls),
                "completion_tokens": sum(c.completion_tokens for c in calls),
                "reasoning_tokens": sum(c.reasoning_tokens or 0 for c in calls),
                "cost_usd": sum(c.cost_usd or 0 for c in calls),
            }
        )
    return record


def load_context(questions: list[dict], top_k: int, live_patterns: bool) -> dict:
    """Load the index, reranker, saved patterns and cached question vectors once per run."""
    from codebase_assistant.index import VectorIndex
    from codebase_assistant.rerank_api import ApiReranker
    from codebase_assistant.retrieve import HybridRetriever

    index = VectorIndex.load()
    reranker = ApiReranker()
    vectors, _, _ = query_vectors([q["question"] for q in questions])
    return {
        "retriever": HybridRetriever(index, reranker, REPO),
        "reranker": reranker,
        "patterns": load_patterns(load_questions()),
        "live_patterns": live_patterns,
        "vectors": {q["id"]: v for q, v in zip(questions, vectors, strict=True)},
        "top_k": top_k,
        "config": {
            "rg_k": RG_K,
            "vec_k": VEC_K,
            "top_k": top_k,
            "reranker": f"{reranker.provider}/{reranker.model}",
            "index_meta": index.meta,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=8, help="snippets sent to the LLM")
    parser.add_argument("--ids", help="comma-separated, e.g. q13,n001")
    parser.add_argument(
        "--live-patterns", action="store_true", help="generate patterns now, ignore saved ones"
    )
    args = parser.parse_args()

    ids = set(args.ids.split(",")) if args.ids else None
    questions = [q for q in load_questions().values() if ids is None or q["id"] in ids]
    ctx = load_context(questions, args.top_k, args.live_patterns)

    RUNS.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    out_path = RUNS / f"{stamp}_hybrid-top{args.top_k}_reasoning-on.jsonl"

    with LLMClient(timeout_s=600) as client, out_path.open("w", encoding="utf-8") as f:
        for q in questions:
            record = answer_question(client, q, ctx)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            print(q["id"], "ok" if record["error"] is None else f"ERROR {record['error'][:80]}")

    r = ctx["reranker"]
    print(f"rerank API: {r.calls} requests, {r.cache_hits} cache hits, {r.tokens} tokens")
    r.close()
    print(f"Saved {len(questions)} records to {out_path}")


if __name__ == "__main__":
    main()
