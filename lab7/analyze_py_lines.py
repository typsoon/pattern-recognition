"""Analyze line counts for other Python files in ``lab7/`` (docstrings/comments and call/def args).

Usage:
    python analyze_py_lines.py [directory]
"""

from __future__ import annotations

import ast
import io
import sys
import tokenize
from pathlib import Path

IGNORED_TOKENS = {
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.ENCODING,
    tokenize.ENDMARKER,
}
DOC_OWNER_NODES = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
FUNC_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)


def _docstring_lines(tree: ast.AST) -> set:
    """Return 1-based line numbers occupied by module, class, and function docstrings."""
    lines = set()
    for node in ast.walk(tree):
        if not isinstance(node, DOC_OWNER_NODES) or not node.body:
            continue
        first = node.body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            end = first.end_lineno or first.lineno
            lines.update(range(first.lineno, end + 1))
    return lines


def _comment_only_lines(source: str) -> set:
    """Return 1-based line numbers containing only comments (and optional whitespace)."""
    tokens_by_line: dict[int, set[int]] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type in IGNORED_TOKENS:
                continue
            tokens_by_line.setdefault(tok.start[0], set()).add(tok.type)
    except tokenize.TokenError:
        return set()
    return {lineno for lineno, types in tokens_by_line.items() if types == {tokenize.COMMENT}}


def _call_arg_lines(tree: ast.AST) -> set:
    """Return 1-based starting line numbers of multiline call arguments and keywords."""
    lines = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        header_end = node.func.end_lineno or node.func.lineno
        for arg in (*node.args, *node.keywords):
            if arg.lineno > header_end:
                lines.add(arg.lineno)
    return lines


def _def_arg_lines(tree: ast.AST, raw_lines: list) -> set:
    """Return 1-based line numbers of multiline function definition parameters."""
    lines = set()
    for node in ast.walk(tree):
        if not isinstance(node, FUNC_NODES):
            continue
        args_spec = node.args
        params = [
            *args_spec.posonlyargs,
            *args_spec.args,
            *args_spec.kwonlyargs,
        ]
        if args_spec.vararg is not None:
            params.append(args_spec.vararg)
        if args_spec.kwarg is not None:
            params.append(args_spec.kwarg)

        param_lines = [p.lineno for p in params if p.lineno > node.lineno]
        if not param_lines:
            continue
        lines.update(param_lines)

        max_param = max(param_lines)
        for lineno in range(node.lineno + 1, max_param):
            if raw_lines[lineno - 1].strip() in {"*", "*,", "/", "/,"}:
                lines.add(lineno)
    return lines


def analyze_file(path: Path) -> dict:
    """Classify every line in ``path`` into disjoint line-count buckets."""
    source = path.read_text(encoding="utf-8")
    raw_lines = source.splitlines()
    total = len(raw_lines)
    if total == 0:
        return {"file": path.name, "total": 0, "doc_cmt": 0, "call_args": 0, "def_args": 0, "blank": 0, "other": 0}

    tree = ast.parse(source, filename=str(path))
    doc_cmt = (_docstring_lines(tree) | _comment_only_lines(source)) & set(range(1, total + 1))
    blank = {i for i, line in enumerate(raw_lines, 1) if not line.strip()} - doc_cmt
    call_args = (_call_arg_lines(tree) & set(range(1, total + 1))) - doc_cmt - blank
    def_args = (_def_arg_lines(tree, raw_lines) & set(range(1, total + 1))) - doc_cmt - blank - call_args

    other = total - len(doc_cmt) - len(call_args) - len(def_args) - len(blank)
    return {
        "file": path.name,
        "total": total,
        "doc_cmt": len(doc_cmt),
        "call_args": len(call_args),
        "def_args": len(def_args),
        "blank": len(blank),
        "other": other,
    }


def _pct(part: int, whole: int) -> str:
    """Format percentage of ``whole`` with a zero-division guard."""
    return f"{(100.0 * part / whole) if whole else 0.0:.1f}%"


def main(argv: list | None = None) -> None:
    """Scan Python files in target directory (excluding self) and print line stats."""
    args = sys.argv[1:] if argv is None else argv
    target_dir = Path(args[0]).resolve() if args else Path(__file__).resolve().parent
    self_path = Path(__file__).resolve()

    paths = [p for p in sorted(target_dir.glob("*.py")) if p.resolve() != self_path]
    rows = [analyze_file(p) for p in paths]
    if not rows:
        print(f"No other .py files found in {target_dir}")
        return

    name_w = max(len("TOTAL"), *(len(r["file"]) for r in rows))
    header = (
        f"{'file':<{name_w}}  {'total':>6}  {'doc/cmt':>8}  "
        f"{'call_args':>9}  {'def_args':>8}  {'blank':>6}  {'other':>6}"
    )
    print(header)
    print("-" * len(header))

    totals = {k: sum(r[k] for r in rows) for k in ("total", "doc_cmt", "call_args", "def_args", "blank", "other")}
    for r in rows:
        print(
            f"{r['file']:<{name_w}}  {r['total']:>6}  {r['doc_cmt']:>8}  "
            f"{r['call_args']:>9}  {r['def_args']:>8}  {r['blank']:>6}  {r['other']:>6}"
        )

    print("-" * len(header))
    print(
        f"{'TOTAL':<{name_w}}  {totals['total']:>6}  {totals['doc_cmt']:>8}  "
        f"{totals['call_args']:>9}  {totals['def_args']:>8}  {totals['blank']:>6}  {totals['other']:>6}"
    )
    t = totals["total"]
    print(
        f"doc/cmt {_pct(totals['doc_cmt'], t)} | "
        f"call_args {_pct(totals['call_args'], t)} | "
        f"def_args {_pct(totals['def_args'], t)} | "
        f"blank {_pct(totals['blank'], t)} | "
        f"other {_pct(totals['other'], t)}"
    )


if __name__ == "__main__":
    main()
