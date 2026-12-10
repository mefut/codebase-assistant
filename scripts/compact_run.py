"""Rewrite an answer run with snippet spans + hashes instead of snippet text.

Writes <run>_compact.jsonl next to the input, then checks that expanding every record
gives back the original exactly. The input file is left untouched.

    uv run python scripts/compact_run.py evals/runs/<run>.jsonl [...]
"""

import json
import sys
from pathlib import Path

from eval_common import compact_record, expand_record, load_jsonl


def main() -> None:
    for arg in sys.argv[1:]:
        src = Path(arg)
        records = load_jsonl(src)
        compact = [compact_record(r) for r in records]
        dst = src.with_name(src.stem + "_compact.jsonl")
        with open(dst, "w", encoding="utf-8") as f:
            for r in compact:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        restored = [expand_record(r) for r in load_jsonl(dst)]
        if restored != records:
            bad = [a["id"] for a, b in zip(records, restored, strict=True) if a != b]
            dst.unlink()
            sys.exit(f"{src.name}: round trip FAILED for {bad}; nothing written")

        snips = [s for r in compact for s in r.get("snippets") or []]
        inline = sum("text" in s for s in snips)
        masked = sum(bool(s.get("masked")) for s in snips)
        print(
            f"{src.name}: {len(records)} records, {len(snips)} snippets "
            f"({masked} masked, {inline} kept inline); "
            f"{src.stat().st_size / 1024:,.0f} KB -> {dst.stat().st_size / 1024:,.0f} KB; "
            f"round trip exact"
        )


if __name__ == "__main__":
    main()
