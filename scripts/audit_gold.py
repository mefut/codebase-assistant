"""Mechanical gold audit: does breaking the gold lines break the tests?

For every gold span in FastAPI's Python source (fastapi/*.py), the statements inside the
span are replaced with `pass` in an isolated copy of FastAPI, and two tests are run:
  - ours: the question's verification test (evals/verify)
  - upstream: the FastAPI test file the question came from, written by the maintainers

Outcomes per run:
  killed    a test failed with AssertionError: the behaviour the test checks depends on
            these lines (they are necessary; this does not prove they are sufficient)
  crashed   failed with another exception (ImportError, NameError, TypeError...): the
            lines matter, but the failure may be unrelated to what the test checks
  survived  every test still passed: the test does not depend on these lines
            (wrong gold, a weak test, or equivalent logic elsewhere)

Also records line coverage: which executable gold lines our test runs at all.
Spans in docs/ and docs_src/ are not mutated (no behaviour to break); they are listed
as n/a so the reading audit can cover them.

Setup (once): copies FastAPI's package, tests and examples to data/audit/fa and builds
data/audit/venv with FastAPI's dependencies, without FastAPI itself, so the copy is the
only fastapi on the path. A control run must pass before any mutation.

    uv run python scripts/audit_gold.py [--ids n024 q01]
"""

import argparse
import ast
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "fastapi"
WORK = ROOT / "data" / "audit"
COPY = WORK / "fa"
VENV = WORK / "venv"
PY = VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
OUT = ROOT / "evals" / "audit"
QUESTION_FILES = [ROOT / "evals" / "questions.jsonl", ROOT / "evals" / "questions_new.jsonl"]
DEPS = [
    "pytest>=9.0,<9.2", "pytest-xdist", "pytest-timeout", "httpx", "python-multipart",
    "dirty-equals", "inline-snapshot", "anyio[trio]", "coverage", "pyyaml", "sqlmodel",
    "pwdlib", "pyjwt", "email-validator", "jinja2",
]  # fmt: skip
JUNIT = WORK / "junit.xml"


def setup() -> None:
    if not COPY.exists():
        COPY.mkdir(parents=True)
        for name in ("fastapi", "tests", "docs_src"):
            shutil.copytree(SRC / name, COPY / name)
        shutil.copy2(SRC / "pyproject.toml", COPY / "pyproject.toml")
    if not PY.exists():
        subprocess.run(["uv", "venv", "-q", "--python", "3.12", str(VENV)], check=True)
        subprocess.run(
            ["uv", "pip", "install", "-q", "--python", str(VENV), str(SRC), *DEPS], check=True
        )
        # keep FastAPI's dependencies, drop FastAPI itself: the copy must be the only one
        subprocess.run(
            ["uv", "pip", "uninstall", "-q", "--python", str(VENV), "fastapi"], check=True
        )
    out = subprocess.run(
        [str(PY), "-c", "import fastapi; print(fastapi.__file__)"],
        cwd=COPY,
        env=env(),
        capture_output=True,
        text=True,
        check=True,
    )
    if not Path(out.stdout.strip()).is_relative_to(COPY):
        sys.exit(f"fastapi resolves to {out.stdout.strip()}, not the audit copy")


def env() -> dict:
    import os

    e = dict(os.environ)
    e["PYTHONPATH"] = str(COPY)
    e["PYTHONIOENCODING"] = "utf-8"
    return e


def run_tests(targets: list[str]) -> dict:
    """Run pytest on targets from inside the copy; classify the result."""
    cmd = [
        str(PY),
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "--tb=no",
        f"--junitxml={JUNIT}",
        "-o",
        "filterwarnings=",
        "--timeout=120",
        *targets,
    ]
    JUNIT.unlink(missing_ok=True)
    t = time.perf_counter()
    p = subprocess.run(
        cmd, cwd=COPY, env=env(), capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    found = junit_failures()
    excs = sorted(set(found))
    if p.returncode == 0:
        outcome = "survived"
    elif p.returncode == 1 and any(e == "AssertionError" for e in excs):
        outcome = "killed"
    elif p.returncode in (1, 2):
        outcome = "crashed"
    else:
        outcome = f"pytest_exit_{p.returncode}"
    return {
        "outcome": outcome,
        "exceptions": excs,
        "failed": len(found),
        "seconds": round(time.perf_counter() - t, 1),
    }


def junit_failures() -> list[str]:
    """Exception type of every failed or errored test in the last run ("Error" if unknown)."""
    import xml.etree.ElementTree as ET

    if not JUNIT.exists():
        return ["NoReport"]
    out = []
    for case in ET.parse(JUNIT).getroot().iter("testcase"):
        for tag in ("failure", "error"):
            for el in case.findall(tag):
                kind = el.get("type") or ""
                msg = el.get("message") or ""
                if not kind:  # pytest puts "ExcType: msg" or "assert ..." in the message
                    m = re.match(r"(\w+(?:Error|Exception|Exit))\b", msg)
                    kind = (
                        m.group(1)
                        if m
                        else ("AssertionError" if msg.startswith("assert") else "Error")
                    )
                out.append(kind.split(".")[-1])
    return out


def test_targets(q: dict) -> tuple[list[str], list[str]]:
    v = q["verification"]
    ours = [str(ROOT / v["ref"].split("::")[0]) + "::" + v["ref"].split("::", 1)[1]]
    up = v.get("upstream_test")
    upstream = [re.sub(r":\d+$", "", up)] if up else []
    return ours, upstream


class Blank(ast.NodeTransformer):
    """Disable the logic inside the given line spans, keeping the module importable.

    - if/while whose condition is in a span: the condition is negated
    - a simple statement in a span (call, return, raise, attribute/item assignment...)
      is replaced with `pass`
    - an assignment to a plain name is kept (deleting it only causes a NameError, which
      says nothing about the logic), except a literal set/list/dict/tuple, which is
      emptied (e.g. a constant such as METHODS_WITH_BODY)
    - compound statements (def, class, for, with, try...) keep their header and are entered
    A simple statement counts as in a span if any of its lines is in it.
    """

    def __init__(self, spans: list[tuple[int, int]]):
        self.spans = spans
        self.count = 0

    def hit(self, node: ast.AST) -> bool:
        return any(node.lineno <= e and s <= node.end_lineno for s, e in self.spans)

    def simple(self, s: ast.stmt) -> ast.stmt:
        if isinstance(s, (ast.Assign, ast.AnnAssign)):
            targets = s.targets if isinstance(s, ast.Assign) else [s.target]
            if all(isinstance(t, ast.Name) for t in targets):
                empty = {ast.Set: "set()", ast.List: "[]", ast.Dict: "{}", ast.Tuple: "()"}
                for kind, code in empty.items():
                    if isinstance(s.value, kind):
                        self.count += 1
                        s.value = ast.parse(code, mode="eval").body
                return s
        self.count += 1
        return ast.copy_location(ast.Pass(), s)

    def generic_visit(self, node):
        for field in ("body", "orelse", "finalbody", "handlers", "cases"):
            stmts = getattr(node, field, None)
            if not isinstance(stmts, list):
                continue
            new = []
            for s in stmts:
                if isinstance(s, (ast.If, ast.While)) and self.hit(s.test):
                    self.count += 1
                    s.test = ast.UnaryOp(op=ast.Not(), operand=s.test)
                compound = hasattr(s, "body") and isinstance(s.body, list)
                if compound or isinstance(s, (ast.ExceptHandler, ast.match_case)):
                    new.append(self.visit(s))
                elif isinstance(s, ast.stmt) and self.hit(s):
                    new.append(self.simple(s))
                else:
                    new.append(s)
            setattr(node, field, new)
        return node


def mutate(path: str, spans: list[tuple[int, int]]) -> tuple[str, int]:
    """Return (original text, number of statements blanked); writes the mutant."""
    target = COPY / path
    original = target.read_text(encoding="utf-8")
    tree = ast.parse(original)
    blank = Blank(spans)
    blank.visit(tree)
    target.write_text(ast.unparse(ast.fix_missing_locations(tree)), encoding="utf-8")
    return original, blank.count


def restore(path: str, original: str) -> None:
    (COPY / path).write_text(original, encoding="utf-8")


def mutated_run(q: dict, spans: list[dict]) -> dict:
    by_file: dict[str, list[tuple[int, int]]] = {}
    for g in spans:
        by_file.setdefault(g["path"], []).append((g["start_line"], g["end_line"]))
    originals, blanked = {}, 0
    try:
        for path, ss in by_file.items():
            originals[path], n = mutate(path, ss)
            blanked += n
        if blanked == 0:
            return {"mutations": 0, "ours": None, "upstream": None}
        ours, upstream = test_targets(q)
        return {
            "mutations": blanked,
            "ours": run_tests(ours),
            "upstream": run_tests(upstream) if upstream else None,
        }
    finally:
        for path, text in originals.items():
            restore(path, text)


def coverage_of(q: dict, code_spans: list[dict]) -> list[dict]:
    """Executable gold lines our test executes. Module-level lines run at import, so a
    span made only of module-level statements is reported as import_time (uninformative)."""
    data = WORK / ".coverage_q"
    ours, _ = test_targets(q)
    subprocess.run(
        [
            str(PY),
            "-m",
            "coverage",
            "run",
            f"--data-file={data}",
            "--include=fastapi/*",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--tb=no",
            "-o",
            "filterwarnings=",
            *ours,
        ],
        cwd=COPY,
        env=env(),
        capture_output=True,
    )
    js = WORK / "cov.json"
    subprocess.run(
        [str(PY), "-m", "coverage", "json", f"--data-file={data}", "-o", str(js)],
        cwd=COPY,
        env=env(),
        capture_output=True,
    )
    files = json.loads(js.read_text(encoding="utf-8"))["files"] if js.exists() else {}
    out = []
    for g in code_spans:
        f = files.get(g["path"]) or files.get(g["path"].replace("/", "\\")) or {}
        rng = set(range(g["start_line"], g["end_line"] + 1))
        executed = rng & set(f.get("executed_lines", []))
        executable = executed | (rng & set(f.get("missing_lines", [])))
        tree = ast.parse((COPY / g["path"]).read_text(encoding="utf-8"))
        top = {
            n
            for s in tree.body
            if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            for n in range(s.lineno, s.end_lineno + 1)
        }
        out.append(
            {
                "span": f"{g['path']}:{g['start_line']}-{g['end_line']}",
                "executable": len(executable),
                "executed": len(executed),
                "import_time": bool(executable) and executable <= top,
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", help="only these question ids")
    args = ap.parse_args()

    questions = [
        json.loads(line)
        for f in QUESTION_FILES
        for line in f.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    questions = [q for q in questions if q["gold"] and (not args.ids or q["id"] in args.ids)]

    setup()
    control = run_tests([str(ROOT / "evals" / "verify")])
    if control["outcome"] != "survived":
        sys.exit(f"control run failed on the unmutated copy: {control}")
    # ast.unparse rewrites formatting and drops comments: the round trip alone must not
    # change behaviour, or every mutation result is suspect
    files = sorted({g["path"] for q in questions for g in q["gold"] if is_code(g)})
    originals = {}
    for path in files:
        originals[path], _ = mutate(path, [])
    unparsed = run_tests([str(ROOT / "evals" / "verify")])
    for path, text in originals.items():
        restore(path, text)
    if unparsed["outcome"] != "survived":
        sys.exit(f"unparse round trip changes behaviour: {unparsed}")

    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = OUT / f"{stamp}_gold_mutation.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for i, q in enumerate(questions, 1):
            code = [g for g in q["gold"] if is_code(g)]
            rec = {
                "id": q["id"],
                "source": q["source"],
                "test": q["verification"]["ref"],
                "upstream_test": q["verification"].get("upstream_test"),
                "not_mutated": [
                    f"{g['path']}:{g['start_line']}-{g['end_line']}"
                    for g in q["gold"]
                    if not is_code(g)
                ],
                "spans": [],
                "all_code_spans": None,
                "coverage": coverage_of(q, code) if code else [],
            }
            for g in code:
                r = mutated_run(q, [g])
                rec["spans"].append({"span": f"{g['path']}:{g['start_line']}-{g['end_line']}", **r})
            if len(code) > 1:
                rec["all_code_spans"] = mutated_run(q, code)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(
                f"[{i}/{len(questions)}] {q['id']}: "
                + ", ".join(
                    f"{s['span'].split('/')[-1]} ours={(s['ours'] or {}).get('outcome')}"
                    f" up={(s['upstream'] or {}).get('outcome')}"
                    for s in rec["spans"]
                ),
                flush=True,
            )
    print(f"Saved {out_path}")


def is_code(g: dict) -> bool:
    return g["path"].startswith("fastapi/") and g["path"].endswith(".py")


if __name__ == "__main__":
    main()
