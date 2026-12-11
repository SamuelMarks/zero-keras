"""AST-versus-``coverage.json`` validator enforcing 100% function execution coverage.

Cross-checks every ``ast.FunctionDef`` and ``ast.AsyncFunctionDef`` with an executable body
across ``src/zero_keras`` and ``scripts`` against ``coverage.json`` to guarantee that zero
functions remain unexecuted.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from pathlib import Path
import sys

from pydantic import BaseModel, ConfigDict


class _FileCoveragePayload(BaseModel):
    """Validated per-file execution record parsed from ``coverage.json``."""

    model_config = ConfigDict(extra="ignore")

    executed_lines: list[int] = []
    excluded_lines: list[int] = []


class _CoverageReportPayload(BaseModel):
    """Validated top-level ``coverage.json`` structure."""

    model_config = ConfigDict(extra="ignore")

    files: dict[str, _FileCoveragePayload] = {}


def _is_overload_or_protocol_stub(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return whether ``func_node`` is a non-executable ``@overload`` or protocol body stub.

    Args:
        func_node: AST function or method definition node.

    Returns:
        bool: ``True`` when ``func_node`` is decorated with ``@overload`` or has only a docstring/``...`` body.
    """
    for dec in func_node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "overload":
            return True
        if isinstance(dec, ast.Attribute) and dec.attr == "overload":
            return True

    executable_stmts: list[ast.stmt] = []
    for idx, stmt in enumerate(func_node.body):
        if (
            idx == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            continue
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and stmt.value.value is Ellipsis
        ):
            continue
        executable_stmts.append(stmt)
    return len(executable_stmts) == 0


def _executable_body_lines(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[int]:
    """Collect direct executable statement line numbers belonging to ``func_node`` (excluding nested defs).

    Args:
        func_node: AST function or method definition node.

    Returns:
        set[int]: Line numbers of executable statements inside ``func_node``'s own body.
    """
    lines: set[int] = set()
    stack: list[ast.AST] = []
    for idx, stmt in enumerate(func_node.body):
        if (
            idx == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            continue
        stack.append(stmt)

    while stack:
        curr = stack.pop()
        if isinstance(curr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(curr, ast.stmt):
            lines.add(curr.lineno)
        stack.extend(ast.iter_child_nodes(curr))
    return lines


def check_function_coverage(
    cov_json_path: str | Path = "coverage.json",
    target_dirs: Sequence[str] = ("src/zero_keras", "scripts"),
) -> list[str]:
    """Verify every executable function in ``target_dirs`` has at least one executed body line.

    Args:
        cov_json_path: Path to the ``coverage.json`` file produced by ``pytest --cov``.
        target_dirs: Directories or Python files to audit for 100% function coverage.

    Returns:
        list[str]: Human-readable violation messages for any unexecuted functions or missing report.
    """
    cov_path = Path(cov_json_path)
    if not cov_path.is_file():
        return [f"{cov_path}: coverage JSON file does not exist"]

    payload = _CoverageReportPayload.model_validate_json(cov_path.read_text(encoding="utf-8"))
    normalized_files: dict[str, _FileCoveragePayload] = {
        Path(k).as_posix(): v for k, v in payload.files.items()
    }

    violations: list[str] = []
    for entry in target_dirs:
        root = Path(entry)
        py_files = [root] if root.is_file() else sorted(root.rglob("*.py"))
        for py_file in py_files:
            rel_key = py_file.as_posix()
            file_cov = normalized_files.get(rel_key)
            if file_cov is None:
                for cand_key, cand_val in normalized_files.items():
                    if cand_key.endswith(rel_key):
                        file_cov = cand_val
                        break
            if file_cov is None:
                violations.append(f"{rel_key}:1: File missing from coverage report")
                continue

            covered = set(file_cov.executed_lines) | set(file_cov.excluded_lines)
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if _is_overload_or_protocol_stub(node):
                        continue
                    body_lines = _executable_body_lines(node)
                    if body_lines and not (body_lines & covered):
                        violations.append(
                            f"{rel_key}:{node.lineno}: Function '{node.name}' was never executed"
                        )
    return violations


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point validating 100% AST function coverage against ``coverage.json``.

    Args:
        argv: Optional command-line arguments ``[cov_json_path, *target_dirs]``.

    Returns:
        int: Exit code (``0`` when 100% of functions are covered, ``1`` otherwise).
    """
    args = list(argv) if argv is not None else sys.argv[1:]
    cov_json = args[0] if len(args) >= 1 else "coverage.json"
    targets: Sequence[str] = tuple(args[1:]) if len(args) >= 2 else ("src/zero_keras", "scripts")

    violations = check_function_coverage(cov_json_path=cov_json, target_dirs=targets)
    if violations:
        print(f"Function coverage check failed with {len(violations)} unexecuted function(s):")
        for v in violations[:50]:
            print(f"  {v}")
        return 1

    print("100% function coverage check passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
