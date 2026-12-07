"""Split the D-002 corpus into chunks for vector search (ROADMAP 1.8).

One chunk = one unit a question can be about:
- .py   one chunk per top-level function and per class method / class body (ast)
- .md   one chunk per heading section (#, ##, ### ...)
- other text files (docs_src non-.py, .toml, .yml, .js, .css, .html): one chunk per file
- .svg  skipped

Chunk.text uses the same "N: line" format as search.Snippet.text, so the reranker sees
rg snippets and vector chunks the same way.
"""

from __future__ import annotations

import ast
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from codebase_assistant.search import CORPUS

SKIP_SUFFIXES = {
    ".svg",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".ico",
    ".webp",
}  # rg --files lists binaries too


@dataclass(frozen=True)
class Chunk:
    path: str
    start_line: int
    end_line: int
    kind: str  # "function" | "class" | "section" | "file"
    name: str  # function/class name, heading text, or file name
    text: str  # "N: line" per line


def corpus_files(repo_root: Path) -> list[str]:
    """Every corpus file rg would search (same CORPUS list and ignore rules), minus images."""
    cmd = ["rg", "--files", "--sort", "path", *CORPUS]
    result = subprocess.run(
        cmd, cwd=repo_root, capture_output=True, text=True, encoding="utf-8", check=True
    )
    paths = [p.replace("\\", "/") for p in result.stdout.splitlines()]
    return [p for p in paths if Path(p).suffix.lower() not in SKIP_SUFFIXES]


def numbered(lines: list[str], start: int, end: int) -> str:
    """Lines start..end (1-based, inclusive) in the "N: line" format."""
    return "\n".join(f"{n}: {lines[n - 1]}" for n in range(start, end + 1))


def chunk_python(path: str, source: str) -> list[Chunk]:
    lines = source.splitlines()

    if not lines:
        return []

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return [Chunk(path, 1, len(lines), "file", Path(path).name, numbered(lines, 1, len(lines)))]

    chunks: list[Chunk] = []
    covered: set[int] = set()

    def make(node: ast.AST, kind: str, name: str) -> Chunk:
        decorators = getattr(node, "decorator_list", [])
        start = min(d.lineno for d in decorators) if decorators else node.lineno
        end = node.end_lineno
        assert end is not None
        covered.update(range(start, end + 1))
        return Chunk(path, start, end, kind, name, numbered(lines, start, end))

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            chunks.append(make(node, "function", node.name))

        elif isinstance(node, ast.ClassDef):
            class_start = min((d.lineno for d in node.decorator_list), default=node.lineno)
            class_end = node.end_lineno
            assert class_end is not None

            methods = [
                item
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]

            if methods:
                first_m_decs = methods[0].decorator_list
                first_m_start = (
                    min(d.lineno for d in first_m_decs) if first_m_decs else methods[0].lineno
                )
                header_end = first_m_start - 1
            else:
                header_end = class_end

            if header_end >= class_start:
                covered.update(range(class_start, header_end + 1))
                chunks.append(
                    Chunk(
                        path,
                        class_start,
                        header_end,
                        "class",
                        node.name,
                        numbered(lines, class_start, header_end),
                    )
                )

            for item in methods:
                chunks.append(make(item, "function", f"{node.name}.{item.name}"))

    run_start: int | None = None

    for line_no in range(1, len(lines) + 2):
        is_uncovered = line_no <= len(lines) and line_no not in covered

        if is_uncovered:
            if run_start is None:
                run_start = line_no
        else:
            if run_start is not None:
                run_end = line_no - 1

                has_code = any(lines[i - 1].strip() for i in range(run_start, run_end + 1))
                if has_code:
                    chunks.append(
                        Chunk(
                            path,
                            run_start,
                            run_end,
                            "module",
                            Path(path).stem,
                            numbered(lines, run_start, run_end),
                        )
                    )

                run_start = None

    chunks.sort(key=lambda c: c.start_line)
    return chunks


HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
ANCHOR = re.compile(r"\s*\{\s*#[^}]*\}\s*$")  # the " { #some-anchor }" suffix the docs use


def chunk_markdown(path: str, text: str) -> list[Chunk]:
    lines = text.splitlines()

    if not lines:
        return []

    starts: list[tuple[int, str]] = []

    in_fence = False

    for n, line in enumerate(lines, 1):
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            continue

        m = HEADING.match(line)

        if m and not in_fence:
            name = ANCHOR.sub("", m.group(2)).strip()
            starts.append((n, name))

    chunks: list[Chunk] = []

    preamble_end = (starts[0][0] - 1) if starts else len(lines)

    if preamble_end >= 1 and any(lines[i - 1].strip() for i in range(1, preamble_end + 1)):
        chunks.append(
            Chunk(
                path,
                1,
                preamble_end,
                "section",
                Path(path).name,
                numbered(lines, 1, preamble_end),
            )
        )

    for i, (start, name) in enumerate(starts):
        end = (starts[i + 1][0] - 1) if (i + 1 < len(starts)) else len(lines)
        chunks.append(Chunk(path, start, end, "section", name, numbered(lines, start, end)))

    return chunks


def chunk_file(repo_root: Path, path: str) -> list[Chunk]:
    """Dispatch one corpus file to its chunker."""
    try:
        text = (repo_root / path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return []
    lines = text.splitlines()
    if not lines:
        return []
    suffix = Path(path).suffix.lower()
    if suffix == ".py":
        return chunk_python(path, text)
    if suffix == ".md":
        return chunk_markdown(path, text)
    return [Chunk(path, 1, len(lines), "file", Path(path).name, numbered(lines, 1, len(lines)))]


def chunk_label(c: Chunk) -> str:
    """One short line saying where this chunk sits, e.g."""
    if c.kind == "function":
        sub = "method" if "." in c.name else "function"
        detail = f"{sub} {c.name}"
    elif c.kind == "class":
        detail = f"class {c.name}"
    elif c.kind == "section":
        detail = f"section {c.name}"
    elif c.kind == "module":
        detail = "module-level code"
    else:  # "file"
        detail = "whole file"

    return f"{c.path} | {detail}"


def chunk_corpus(repo_root: Path) -> list[Chunk]:
    return [c for path in corpus_files(repo_root) for c in chunk_file(repo_root, path)]
