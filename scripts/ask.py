"""Ask one question about FastAPI 0.165.0 and get an answer with [path:line] citations.

uv run python scripts/ask.py "How does redirect_slashes work?"
uv run python scripts/ask.py "..." --top-k 12

Needs the corpus in data/fastapi, the index from scripts/build_index.py in data/index,
ripgrep on PATH, and your own OPENROUTER_API_KEY and JINA_API_KEY in the environment or .env.
Writes nothing to evals/runs/.
"""

import argparse
import os
import re
import shutil
import sys
import time

from eval_common import REPO
from pilot import (
    ANSWER_SYSTEM,
    PATTERNS_PROMPT,
    REASONING,
    RG_K,
    VEC_K,
    format_snippets,
    generate_with_retry,
    parse_patterns,
)

from codebase_assistant.config import RERANK_PROVIDER, RERANK_PROVIDERS
from codebase_assistant.index import INDEX_DIR
from codebase_assistant.llm import LLMClient, LLMError

CITATION = re.compile(r"\[([^\[\]:\s]+):(\d+)(?:-(\d+))?\]")


def missing_prerequisites() -> list[str]:
    problems = []
    if not (REPO / "fastapi").is_dir():
        problems.append(
            f"corpus not found at {REPO}: "
            "git clone --branch 0.165.0 https://github.com/fastapi/fastapi.git data/fastapi"
        )
    if not (INDEX_DIR / "vectors.npy").exists():
        problems.append(f"index not found at {INDEX_DIR}: uv run python scripts/build_index.py")
    if shutil.which("rg") is None:
        problems.append("ripgrep (rg) is not on PATH")
    for key in ("OPENROUTER_API_KEY", RERANK_PROVIDERS[RERANK_PROVIDER]["key_env"]):
        if not os.environ.get(key):
            problems.append(f"{key} is not set (environment or .env)")
    return problems


def cited_lines(answer: str) -> list[tuple[str, int, int]]:
    return [(path, int(start), int(end or start)) for path, start, end in CITATION.findall(answer)]


def is_cited(snippet, citations: list[tuple[str, int, int]]) -> bool:
    return any(
        path == snippet.path and start <= snippet.end_line and end >= snippet.start_line
        for path, start, end in citations
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=8, help="snippets sent to the LLM")
    parser.add_argument("--show-patterns", action="store_true")
    args = parser.parse_args()

    problems = missing_prerequisites()
    if problems:
        print("Cannot answer yet:", *(f"  - {p}" for p in problems), sep="\n", file=sys.stderr)
        sys.exit(1)

    from codebase_assistant.embed import Embedder
    from codebase_assistant.index import VectorIndex
    from codebase_assistant.rerank_api import ApiReranker
    from codebase_assistant.retrieve import HybridRetriever

    t0 = time.perf_counter()
    reranker = ApiReranker()
    embedder = Embedder()
    retriever = HybridRetriever(VectorIndex.load(), reranker, REPO, embedder=embedder)
    try:
        with LLMClient(timeout_s=600) as client:
            p = generate_with_retry(
                client,
                PATTERNS_PROMPT.format(question=args.question),
                json_mode=True,
                reasoning=REASONING,
            )
            patterns = parse_patterns(p.text)
            if args.show_patterns:
                print("patterns:", patterns)
            got = retriever.retrieve(args.question, patterns, rg_k=RG_K, vec_k=VEC_K)
            snippets = got.ranked[: args.top_k]
            prompt = f"Question: {args.question}\n\nSnippets:\n{format_snippets(snippets)}"
            a = generate_with_retry(client, prompt, system=ANSWER_SYSTEM, reasoning=REASONING)
    except (LLMError, ValueError, KeyError) as e:
        print(f"Error: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
    finally:
        reranker.close()
        embedder.close()

    citations = cited_lines(a.text)
    print(a.text.strip())
    print(f"\nRetrieved (top {len(snippets)} after reranking; * = cited):")
    for s in snippets:
        mark = "*" if is_cited(s, citations) else " "
        print(f" {mark} {s.path}:{s.start_line}-{s.end_line}")
    print(f"\n{time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
