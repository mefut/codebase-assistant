<div align="center">

# codebase-assistant

**Ask questions about a code repository and get answers that cite `[path:line]`.**<br>.

[![ci](https://github.com/mefut/codebase-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/mefut/codebase-assistant/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12-3776ab?style=flat-square)
![uv](https://img.shields.io/badge/packaged%20with-uv-de5fe9?style=flat-square)
![ruff](https://img.shields.io/badge/lint-ruff-d7ff64?style=flat-square)
![status](https://img.shields.io/badge/status-layer%201%20of%208-orange?style=flat-square)

[What it is](#what-it-is) · [Current state](#current-state) · [Results](#results-so-far) · [Evaluation](#evaluation-and-limits) · [Reproduce](#reproduce) · [Roadmap](#roadmap)

</div>

## What it is

A question-answering assistant for code repositories. You ask how something in a repo works; it finds the relevant lines, answers from them, and cites each claim as `[path:line]`. If the lines it found don't answer the question, it says so instead of guessing.

When it's finished, you'll be able to point it at any repository, local or on GitHub, and ask questions:
- from the command line;
- from an editor, through an MCP server;
- on GitHub, through a GitHub App.

Underneath, a code agent will search the repo step by step with grep-style tools and an index of the code, and an evaluation platform will check every change. The [Roadmap](#roadmap) lists the layers.

## Current state

Layer 1 (repository Q&A) is in progress. The retrieval pipeline below works end to end on a fixed evaluation set of 95 questions about FastAPI 0.165.0, and `scripts/ask.py` answers your own question about the same version. FastAPI is only the test corpus. One thing doesn't work yet: pointing it at another repository, because the corpus path and the prompts still name FastAPI. That's planned for Layer 2.

Why FastAPI 0.165.0 chosen for L1: It combines source code, prose documentation, and runnable examples in one repository, has active Stack Overflow and GitHub Discussions threads for real-user phrasing, and allows every reference answer to be verified by a pytest test against the pinned tag. It also contains realistic retrieval noise—duplicate method docstrings, long release notes, and SVG files—that forces the pipeline to handle crowding and filtering before moving to unseen repositories in Layer 2.

### The pipeline

```mermaid
flowchart LR
  Q(["Question"])

  subgraph LEX["Keyword path"]
    direction LR
    P["<b>1. Search patterns</b><br/>LLM writes 3–6 exact strings"]
    RG["<b>2. ripgrep</b><br/>match line ±5 · long-line and size filters<br/>labelled with its function / section<br/>keep first 32"]
  end

  subgraph DENSE["Semantic path"]
    direction LR
    E["<b>1. Query embedding</b><br/>Qwen3-Embedding-0.6B, local, cached"]
    V["<b>3. Vector search</b><br/>chunks (Python by ast, Markdown by section)<br/>cosine similarity · keep top 8/12"]
  end

  M["<b>4. Merge</b><br/>one pool, only exact duplicates removed"]
  R["<b>5. Rerank</b><br/>jina-reranker-m0 scores each candidate · cached on disk"]
  D["<b>6. Dedupe + select</b><br/>drop candidates fully inside a better one · keep top k (8 or 12)"]
  A["<b>7. Answer</b><br/>LLM answers from these lines only<br/>cites [path:line] · says so when the lines don't cover it"]

  Q --> P --> RG --> M
  Q --> E --> V --> M
  M --> R --> D --> A
```

1. **Search patterns.** The answer model (`nvidia/nemotron-3.5-super-vl` via OpenRouter, reasoning on, temperature 0) turns the question into 3–6 exact-text search strings: identifiers and phrases likely to appear in the code.
2. **Keyword candidates.**
   - `ripgrep` runs each pattern (fixed string, case-insensitive), and each match becomes the match line ±5 lines.
   - Lines over 1,000 characters (SVG paths, base64, minified code) are skipped or masked, and snippets over 3,000 characters are dropped.
   - Each snippet is labelled with the function, class or section it sits in, e.g. `fastapi/routing.py | method APIRouter.get`.
   - The first 32 snippets are kept.
3. **Vector candidates.**
   - Python files are split with `ast` into functions, methods and classes, Markdown files by heading section, and other text files are kept whole.
   - Each chunk is embedded locally with `Qwen3-Embedding-0.6B` as its label line followed by its code.
   - The 8 chunks closest to the question are kept.
4. **Merge.** Both lists go into one pool, and only exact duplicates are removed. Overlapping candidates stay in, and the reranker chooses between them.
5. **Rerank.** `jina-reranker-m0` (API) scores each candidate against the question. Responses are cached on disk, so a repeated run makes no API calls.
6. **Dedupe and select.** The list is walked best first, and a candidate whose lines all sit inside one already kept is dropped. A partial overlap stays in. The first k go to the model.
7. **Answer.** The model answers from those lines only, in at most 5 sentences, citing `[path:line]`. If the lines don't contain the answer, it says the repository doesn't cover it and adds nothing else.

For every question, `scripts/eval_hybrid.py` records where the gold lines rank after each stage, plus timings, token counts and API calls. A wrong answer can then be traced to the stage that lost the evidence.

## Results so far

**Retrieval:** where the gold lines (the lines that prove the answer) end up, across 85 answerable questions.

| Stage | Baseline | Dedupe fix |
|---|---|---|
| In the reranker's candidate pool | 75 / 85 | 75 / 85 |
| In the top 8 sent to the model | 65 / 85 (real users: 10 / 20) | 66 / 85 (real users: 10 / 20) |
| In the top 12 | 68 / 85 | 69 / 85 |

Scored against the frozen, audited gold (v2.1). Retrieval: ripgrep 32 + vector 8, `jina-reranker-m0`.

The dedupe fix addresses one measured failure. The old rule dropped any candidate sharing a single line with a better one. On one question (n041), that threw away the only chunk holding the gold lines. Keeping partial overlaps recovers it. One question is within noise, and the fix costs about 10% more lines in the top 8.

On the original, unaudited gold (v1), the baseline scored pool 76 / 85, top 8 66 / 85 (real users 12 / 20) and top 12 69 / 85. These are reported once for comparison.

These are development numbers: all 85 questions were used while tuning, so they are optimistic. There is no FastAPI holdout set; generalisation will be tested on unseen repositories in Layer 2. A gold-line overlap also doesn't guarantee the snippet contains enough to answer the question; the end-to-end grades measure that.

**End to end:** not graded yet.

**Example output** (ungraded illustrations). One cited answer from `scripts/ask.py`:

```text
$ uv run python scripts/ask.py "How does redirect_slashes work?"
When `redirect_slashes` is enabled and an HTTP request targets a non-root path, FastAPI toggles the trailing slash: it removes a trailing `/` if present, or appends one if absent [fastapi/routing.py:2945-2951]. The FastAPI application passes the `redirect_slashes` setting to its internal `APIRouter` [fastapi/applications.py:1008-1010], which forwards it to the parent router class [fastapi/routing.py:2714-2716]. This allows slash redirection to be disabled globally at the app level.

Retrieved (top 8 after reranking; * = cited):
 * fastapi/routing.py:2941-2951
 * fastapi/routing.py:2711-2721
 * fastapi/applications.py:1005-1015
   (5 uncited snippets not shown)
```

The citations hold, but the answer leaves out that the redirect happens only when the toggled path matches a route (`fastapi/routing.py:2952-2954`). That is the kind of gap the end-to-end grades check.

One refusal on a question that is unanswerable by design (q15, run `20261208-180552`): *"How do I enable FastAPI's built-in admin panel for managing my database models?"* gets `The repository does not cover it.`

**Pilot** (15 questions, earlier one-shot keyword-search version, reasoning on):
- Correct: 11 of 15 with retrieval, 10 of 15 answering from memory.
- Retrieval fixed 4 of the 5 questions the model got wrong from memory.
- Citations were supported in 8 of 11 answers that made claims.
- Neither mode invented an answer to an unanswerable question.

## Evaluation and limits

**Questions.** 95 questions about FastAPI 0.165.0: 85 answerable and 10 unanswerable by design. They come from:
- FastAPI's own tests: 32;
- release notes: 20;
- Stack Overflow: 14;
- GitHub Discussions: 6;
- hand-written: 23, including the 10 unanswerable.

**Answer key.** Each question has a reference answer, required points and gold lines. Each reference answer is checked by a test that runs against the pinned FastAPI: 98 tests in `evals/verify/`, run in CI.

**Grading.**
- An answer is correct only if it states every required point and contradicts none.
- On an unanswerable question, it must refuse and add nothing.
- A citation counts only if the cited lines say what the answer claims.
- Each grade carries a written reason.
- Before the full runs are graded, a human calibration round checks the rubric.

**Limits.**
- No holdout split for FastAPI: every number is a development number.
- The answer model is free, and its outputs vary slightly between runs.
- Differences of 1–3 questions out of 85 are within noise.
- One corpus so far.

## Reproduce

You need:
- [uv](https://docs.astral.sh/uv/) and [ripgrep](https://github.com/BurntSushi/ripgrep);
- your own `OPENROUTER_API_KEY` and `JINA_API_KEY`, in the environment or in `.env` (see `.env.example`);
- the FastAPI 0.165.0 clone and a local index, both built by the commands below.

A GPU speeds up building the embedding index. `uv.lock` pins CUDA PyTorch (`torch 2.11.0+cu128`) with wheels for Linux and Windows only, none for macOS.

```bash
git clone --branch 0.165.0 --depth 1 https://github.com/fastapi/fastapi data/fastapi
uv sync
```

| Command | What it does |
|---|---|
| `uv run python scripts/build_index.py` | Build the vector index |
| `uv run python scripts/ask.py "your question"` | Answer one question about FastAPI 0.165.0 with citations; writes no files |
| `uv run python scripts/eval_hybrid.py` | Retrieval eval with a per-stage trace; `--grid` prints pool recall at 16 settings |
| `uv run python scripts/pilot.py --top-k 8` | Answer the 95 evaluation questions; `--ids q02` runs one |
| `uv run python scripts/grade.py evals/runs/<run>.jsonl` | Grade a run |
| `uv run --no-project --python 3.12 --with ./data/fastapi --with pytest --with httpx --with python-multipart pytest evals/verify -q` | Check the answer key against the pinned FastAPI |

## Roadmap

| Layer | Scope | Status |
|---|---|---|
| L1 | Repository Q&A: hybrid retrieval, reranker, cited answers, evaluation | in progress |
| L2 | Code-aware indexing (tree-sitter, symbol graph), configurable and multiple repos | planned |
| L3 | Code agent (hand-written loop, then LangGraph), compared against L1 | planned |
| L4 | Eval and observability platform (CI gate, dashboards) | planned |
| L5 | Integrations: MCP server, GitHub App, prompt-injection defense | planned |
| L6–L8 | Fine-tuned retrieval models, self-hosted inference, multimodal | planned |

The question running through the layers: on the same questions, how do hybrid RAG, whole-codebase-in-context, agentic grep-style search and an agent with an embedding index compare on correctness, citation support, latency and cost?
