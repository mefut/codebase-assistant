import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Snippet:
    path: str
    start_line: int
    end_line: int
    match_line: int
    text: str
    label: str = ""  # where the lines sit, e.g. "fastapi/routing.py | method APIRouter.get"


CORPUS = ["fastapi", "docs/en", "docs_src", "pyproject.toml"]

MAX_LINE_CHARS = 1000  # ı am not sure if 1000 is the right choice for the generalization
MAX_SNIPPET_CHARS = 3000


def too_long(line: str, limit: int = MAX_LINE_CHARS) -> bool:
    """True if this line is machine data (SVG path data, base64, minified JS/CSS)
    rather than text a person wrote to be read.
    """
    return len(line) > limit


def shown_line(n: int, text: str) -> str:
    """One snippet line in "N: line" format; a too-long line is replaced by a short marker,
    so the snippet keeps its line numbers for citations but drops the blob.
    """
    if too_long(text):
        return f"{n}: [line of {len(text):,} chars omitted]"
    return f"{n}: {text}"


def rg_search(pattern: str, repo_root: Path) -> list[tuple[str, int]]:
    """Return (path, line_number) for every corpus line that contains pattern"""
    cmd = ["rg", "-n", "--no-heading", "-F", "-i", "--sort", "path", "-e", pattern, *CORPUS]
    result = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, encoding="utf-8")

    if result.returncode == 1:
        return []
    if result.returncode != 0:
        raise RuntimeError(f"rg failed: {result.stderr}")

    matches = []
    for line in result.stdout.splitlines():
        path, number, _ = line.split(":", 2)
        matches.append((path.replace("\\", "/"), int(number)))
    return matches


def build_snippets(
    patterns: list[str],
    repo_root: Path,
    k: int = 8,
    context: int = 5,
    stats: dict[str, int] | None = None,
) -> list[Snippet]:
    """Return up to k snippets in total, following the patterns in order."""

    if stats is None:
        stats = {}
    snippets: list[Snippet] = []
    # (path, start, end) of matches/snippets the filters dropped, so a later match inside
    # the same range is skipped without reading the file and dropping it again
    dropped_ranges: list[tuple[str, int, int]] = []

    for pattern in patterns:
        for path, line in rg_search(pattern, repo_root):
            # skip a match that an earlier snippet already shows
            already_shown = any(
                s.path == path and s.start_line <= line <= s.end_line for s in snippets
            )
            if already_shown:
                continue
            already_dropped = any(
                p == path and start <= line <= end for p, start, end in dropped_ranges
            )
            if already_dropped:
                stats["match_in_dropped_range"] = stats.get("match_in_dropped_range", 0) + 1
                continue

            lines = (repo_root / path).read_text(encoding="utf-8").splitlines()

            if too_long(lines[line - 1]):
                stats["match_too_long"] = stats.get("match_too_long", 0) + 1
                dropped_ranges.append((path, line, line))
                continue

            start = max(1, line - context)
            end = min(len(lines), line + context)

            shown = []
            for n in range(start, end + 1):
                if too_long(lines[n - 1]):
                    stats["context_lines_omitted"] = stats.get("context_lines_omitted", 0) + 1
                shown.append(shown_line(n, lines[n - 1]))
            text = "\n".join(shown)

            # A snippet this big is machine data spread over many lines (SVG): drop it;
            if len(text) > MAX_SNIPPET_CHARS:
                stats["snippet_too_long"] = stats.get("snippet_too_long", 0) + 1
                dropped_ranges.append((path, start, end))
                continue

            snippets.append(Snippet(path, start, end, line, text))
            if len(snippets) == k:
                return snippets
    return snippets
