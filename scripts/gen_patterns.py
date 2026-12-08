"""Run only the search-pattern LLM call of pilot.py for eval questions (reasoning on).

The retrieval eval (eval_hybrid.py) needs patterns per question, not answers,
so this costs one API call per question instead of two. Without --ids, unanswerable
questions are skipped (no gold, nothing to rank); with --ids they are included.
Add the new file to eval_common.PATTERN_RUNS so eval_hybrid.py and pilot.py use it.

    uv run python scripts/gen_patterns.py --questions evals/questions_new.jsonl
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from pilot import (
    PATTERNS_PROMPT,
    PROMPT_VERSION,
    REASONING,
    RUNS,
    generate_with_retry,
    parse_patterns,
)

from codebase_assistant.llm import LLMClient, LLMError


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--ids", help="comma-separated, e.g. n001,n002")
    args = parser.parse_args()

    ids = set(args.ids.split(",")) if args.ids else None
    with args.questions.open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    # all answerable questions, or exactly the --ids given (unanswerable ones included,
    # since pilot.py's hybrid mode needs patterns for those too)
    questions = [q for q in questions if (q["id"] in ids if ids else q["gold"])]

    out_path = RUNS / f"{datetime.now():%Y%m%d-%H%M%S}_patterns_reasoning-on.jsonl"
    with LLMClient(timeout_s=600) as client, out_path.open("w", encoding="utf-8") as f:
        for q in questions:
            record = {
                "id": q["id"],
                "mode": "patterns",
                "model": client.model,
                "prompt_version": PROMPT_VERSION,
                "reasoning": REASONING,
                "question": q["question"],
                "patterns": None,
                "pattern_reasoning": None,
                "latency_s": None,
                "error": None,
            }
            try:
                p = generate_with_retry(
                    client,
                    PATTERNS_PROMPT.format(question=q["question"]),
                    json_mode=True,
                    reasoning=REASONING,
                )
                record["pattern_reasoning"] = p.reasoning
                record["patterns"] = parse_patterns(p.text)
                record["latency_s"] = round(p.latency_ms / 1000, 2)
            except (LLMError, ValueError, KeyError, TypeError, RuntimeError) as e:
                record["error"] = f"{type(e).__name__}: {e}"
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            print(
                q["id"],
                record["patterns"] if record["error"] is None else f"ERROR {record['error'][:80]}",
            )

    print(f"Saved {len(questions)} records to {out_path}")


if __name__ == "__main__":
    main()
