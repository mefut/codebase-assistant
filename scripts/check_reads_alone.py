"""Check gold spans against the mechanical Reads-alone rules (EVALS §3 rule 1, D-031).

Every gold and alternative span in a Python file is checked inside its group:
- bracket: the span ends inside a bracket it opened. Approved exception: the head of a long
  function signature (20+ lines) whose closing line is in the same group (n022).
- header: the span's last statement is a block header (def, if, else, try, ...) whose body
  the span does not show. A def whose body another span of the group shows passes: that is
  the def line the def rule below asks for.
- branch: the span has an elif / else / finally, a bare `except:` or a catch-all
  `except Exception` / `except BaseException`, and the group has neither its if/try header
  nor a sibling condition. Approved exception: an `except` naming a specific error reads
  alone (q06).
- def: the span sits inside a function that another span of the group calls, and the group
  lacks that function's def line(s).
Markdown and other files have no syntax to check and are skipped.

    uv run python scripts/check_reads_alone.py               # gold v2.1, all questions
    uv run python scripts/check_reads_alone.py --v2 n022     # gold v2, some questions
    uv run python scripts/check_reads_alone.py --verbose     # also list approved exceptions

Exit status 1 if any span is flagged.
"""

import argparse
import ast
import io
import json
import re
import sys
import tokenize
from dataclasses import dataclass
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "data" / "fastapi"
AUDIT_DIR = ROOT / "evals" / "audit"
GOLD_FILES = {
    "2": (AUDIT_DIR / "gold_reading_audit.jsonl", "gold_v2", "gold_alternatives_v2"),
    "2.1": (AUDIT_DIR / "gold_v2_1.jsonl", "gold_v2_1", "gold_alternatives_v2_1"),
}
LONG_SIGNATURE = 20  # lines
HEADER_WORDS = {"def", "async", "class", "if", "elif", "else", "for", "while", "with", "try"}
HEADER_WORDS |= {"except", "finally", "match", "case"}
CATCH_ALL = re.compile(r"^except\s*(:|(Exception|BaseException)\b)")


@dataclass(frozen=True)
class Statement:
    """One logical line: a statement, which may cover several physical lines."""

    start: int
    end: int
    first: str
    last: str
    indent: int


@dataclass(frozen=True)
class Function:
    name: str
    start: int  # the def line
    signature_end: int  # line of the ":" that ends the signature
    end: int


@dataclass
class Source:
    lines: list[str]
    statements: list[Statement]
    depth_after: dict[int, int]  # bracket depth at the end of each line that has a token
    functions: list[Function]

    def depth(self, line: int) -> int:
        """Bracket depth at the end of a line (0 before line 1)."""
        while line > 0 and line not in self.depth_after:
            line -= 1
        return self.depth_after.get(line, 0)


@cache
def source(path: str) -> Source:
    text = (REPO / path).read_text(encoding="utf-8")
    statements, depth_after = [], {}
    depth, first, last, start, indent = 0, None, None, 0, 0
    skip = {tokenize.NL, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT}
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.OP and tok.string in "([{":
            depth += 1
        elif tok.type == tokenize.OP and tok.string in ")]}":
            depth -= 1
        depth_after[tok.end[0]] = depth
        if tok.type == tokenize.NEWLINE:
            if first is not None:
                statements.append(Statement(start, tok.start[0], first, last, indent))
            first = None
        elif tok.type not in skip and tok.type != tokenize.ENDMARKER:
            if first is None:
                first, start, indent = tok.string, tok.start[0], tok.start[1]
            last = tok.string
    by_start = {s.start: s for s in statements}
    functions = [
        Function(node.name, node.lineno, by_start[node.lineno].end, node.end_lineno)
        for node in ast.walk(ast.parse(text))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    return Source(text.splitlines(), statements, depth_after, functions)


def span_name(g: dict) -> str:
    return f"{g['path']}:{g['start_line']}-{g['end_line']}"


def check_span(g: dict, group: list[dict]) -> tuple[list[str], list[str]]:
    """(flags, approved exceptions used) for one span inside its group."""
    path, s, e = g["path"], g["start_line"], g["end_line"]
    src = source(path)
    covered = {
        n for o in group if o["path"] == path for n in range(o["start_line"], o["end_line"] + 1)
    }
    flags, approved = [], []

    # bracket: unclosed brackets opened inside the span
    lowest = min(src.depth(n) for n in range(s - 1, e + 1))
    opened = src.depth(e) - lowest
    if opened > 0:
        long_sig = [
            f
            for f in src.functions
            if s <= f.start <= e < f.signature_end
            and f.signature_end - f.start + 1 >= LONG_SIGNATURE
            and f.signature_end in covered
        ]
        if long_sig:
            f = long_sig[0]
            approved.append(
                f"long signature {f.name} ({f.start}-{f.signature_end}) closes in the group"
            )
        else:
            flags.append(f"bracket: ends inside {opened} bracket(s) opened in the span")

    in_span = [st for st in src.statements if s <= st.start <= e]

    ended = [st for st in src.statements if s <= st.end <= e]
    if ended:
        last = ended[-1]
        body_in_span = any(st.start > last.end for st in in_span)
        defs = [f for f in src.functions if f.start == last.start]
        body_in_group = bool(defs) and any(
            n in covered for n in range(defs[0].signature_end + 1, defs[0].end + 1)
        )
        if last.last == ":" and last.first in HEADER_WORDS and not body_in_span:
            if body_in_group:
                approved.append(f"def {defs[0].name}: its body is in another span of the group")
            else:
                flags.append(
                    f"header: ends on '{src.lines[last.start - 1].strip()}' without its body"
                )

    for st in in_span:
        text = src.lines[st.start - 1].strip()
        if st.first == "except" and not CATCH_ALL.match(text):
            approved.append(f"specific except reads alone: '{text}'")
            continue
        if st.first not in {"elif", "else", "finally", "except"}:
            continue
        before = [o for o in src.statements if o.end < st.start and o.indent == st.indent]
        chain = []
        for o in reversed(before):
            if o.first in {"elif", "else", "except", "finally"}:
                chain.append(o)
                continue
            if o.first in {"if", "try", "for", "while"}:
                chain.append(o)
            break
        if not any(o.start in covered for o in chain):
            head = chain[-1].start if chain else "?"
            flags.append(f"branch: '{text}' without its header (line {head}) or a sibling")

    inside = [f for f in src.functions if f.start < s and e <= f.end]
    if inside:
        f = max(inside, key=lambda f: f.start)
        others = "\n".join(
            "\n".join(source_lines(o)) for o in group if o is not g and o["path"].endswith(".py")
        )
        called = re.search(rf"(?<!def )\b{re.escape(f.name)}\s*\(", others)
        long = f.signature_end - f.start + 1 >= LONG_SIGNATURE
        needed = {f.start, f.signature_end} if long else set(range(f.start, f.signature_end + 1))
        if called and not needed <= covered:
            flags.append(
                f"def: body of {f.name} is called in another span but its def "
                f"({f.start}-{f.signature_end}) is not in the group"
            )
    return flags, approved


def source_lines(g: dict) -> list[str]:
    return source(g["path"]).lines[g["start_line"] - 1 : g["end_line"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--v2", action="store_true", help="check gold v2 instead of v2.1")
    ap.add_argument("--verbose", action="store_true", help="also list approved exceptions")
    args = ap.parse_args()
    path, gold_key, alt_key = GOLD_FILES["2" if args.v2 else "2.1"]
    records = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if args.ids:
        records = [r for r in records if r["id"] in set(args.ids)]
    n_flags = n_spans = 0
    for r in records:
        for k, group in enumerate([r[gold_key], *r[alt_key]]):
            label = "gold" if k == 0 else f"alt{k}"
            for g in group:
                if not g["path"].endswith(".py"):
                    continue
                n_spans += 1
                flags, approved = check_span(g, group)
                n_flags += len(flags)
                for f in flags:
                    print(f"FLAG {r['id']:5} {label:5} {span_name(g)}  {f}")
                if args.verbose:
                    for a in approved:
                        print(f"ok   {r['id']:5} {label:5} {span_name(g)}  approved: {a}")
    print(f"{path.name}: {len(records)} questions, {n_spans} Python spans, {n_flags} flags")
    sys.exit(1 if n_flags else 0)


if __name__ == "__main__":
    main()
