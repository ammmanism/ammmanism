"""Check that every headline claim in claims.yaml still matches its artifact.

Each claim names a repo, a committed CSV, a `where` filter, and an `assert`
expression. Expressions are evaluated by a restricted AST interpreter that
allows only comparisons, boolean/arithmetic operators, and a small set of
builtins -- no attribute access, imports, or arbitrary calls.

Available inside `assert`:
  rows      list of matched rows (dicts)
  n_rows    len(rows)
  col(name) list of one column across matched rows
  <column>  list of that column across matched rows

Artifacts are read from --local-root/<repo>/<artifact> when given (useful for
local runs), otherwise from raw.githubusercontent.com/<owner>/<repo>/<ref>.
Exit code 1 if any claim fails.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import csv
import io
import sys
import urllib.request
from pathlib import Path

import yaml

OWNER = "ammmanism"
ALLOWED_FUNCS = {"abs", "all", "any", "len", "max", "min", "round", "sum", "col"}
ALLOWED_NODES = (
    ast.Expression, ast.BoolOp, ast.UnaryOp, ast.BinOp, ast.Compare, ast.Call,
    ast.Name, ast.Constant, ast.Subscript, ast.List, ast.Tuple,
    ast.And, ast.Or, ast.Not, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    ast.In, ast.NotIn, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.Load,
)


def safe_eval(expr: str, context: dict) -> object:
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise ValueError(f"disallowed syntax {type(node).__name__} in: {expr}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCS:
                raise ValueError(f"disallowed call in: {expr}")
    env = {name: getattr(builtins, name) for name in ALLOWED_FUNCS - {"col"}}
    env.update(context)
    return eval(compile(tree, "<claim>", "eval"), {"__builtins__": {}}, env)


def parse_value(raw: str) -> object:
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            continue
    return raw


def read_artifact(repo: str, artifact: str, ref: str, local_root: Path | None) -> str:
    if local_root is not None:
        path = local_root / repo / artifact
        return path.read_text(encoding="utf-8")
    url = f"https://raw.githubusercontent.com/{OWNER}/{repo}/{ref}/{artifact}"
    request = urllib.request.Request(url, headers={"User-Agent": "claims-check"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8")


def check(claim: dict, local_root: Path | None) -> tuple[bool, str]:
    text = read_artifact(claim["repo"], claim["artifact"], claim.get("ref", "main"), local_root)
    rows = [{k: parse_value(v) for k, v in row.items()} for row in csv.DictReader(io.StringIO(text))]
    matched = [row for row in rows if safe_eval(claim["where"], row)]
    columns = {name: [row[name] for row in matched] for name in (matched[0] if matched else {})}
    context = {
        "rows": matched,
        "n_rows": len(matched),
        "col": lambda name: columns[name],
        **columns,
    }
    ok = bool(safe_eval(claim["assert"], context))
    detail = f"{claim['repo']}/{claim['artifact']} ({len(matched)}/{len(rows)} rows matched)"
    return ok, detail


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claims", type=Path, default=Path("claims.yaml"))
    parser.add_argument("--local-root", type=Path, help="read <repo>/<artifact> from here instead of GitHub")
    args = parser.parse_args()

    claims = yaml.safe_load(args.claims.read_text(encoding="utf-8"))["claims"]
    failures = 0
    for claim in claims:
        try:
            ok, detail = check(claim, args.local_root)
        except Exception as exc:  # noqa: BLE001 - report and keep checking the rest
            ok, detail = False, f"{claim['repo']}/{claim['artifact']} -> {exc}"
        failures += 0 if ok else 1
        print(f"{'PASS' if ok else 'FAIL'}  {claim['claim']}\n      {detail}")

    print(f"\n{len(claims) - failures} passed, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
