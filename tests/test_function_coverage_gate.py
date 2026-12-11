"""Unit tests for ``scripts/check_function_coverage.py`` achieving 100% line, branch, and function coverage."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.check_function_coverage import (
    check_function_coverage,
    main,
)


def test_check_function_coverage_all_branches(tmp_path: Path) -> None:
    """Verify 100% of success, stub-exclusion, missing-file, and unexecuted-function branches.

    Args:
        tmp_path: Temporary directory fixture for synthetic source files and coverage JSON reports.
    """
    missing_cov = tmp_path / "missing_coverage.json"
    assert len(check_function_coverage(missing_cov, (str(tmp_path),))) == 1

    pkg_dir = tmp_path / "sample_pkg"
    pkg_dir.mkdir()
    mod_file = pkg_dir / "mod.py"
    mod_file.write_text(
        '"""Sample module."""\n'
        "import typing\n"
        "from typing import Protocol, overload\n\n"
        "class Proto(Protocol):\n"
        '    """Sample protocol."""\n'
        "    def stub_doc(self) -> int:\n"
        '        """Doc-only stub."""\n'
        "    def stub_ellipsis(self) -> int:\n"
        '        """Doc + ellipsis stub."""\n'
        "        ...\n\n"
        "@overload\n"
        "def ov(x: int) -> int: ...\n\n"
        "@typing.overload\n"
        "def ov(x: str) -> str: ...\n\n"
        "@typing.no_type_check\n"
        "def ov(x: int | str) -> int | str:\n"
        '    """Implementation."""\n'
        "    def inner() -> int:\n"
        '        """Nested function."""\n'
        "        return 1\n"
        "    class LocalCls:\n"
        '        """Nested class."""\n'
        "        pass\n"
        "    _ = inner(), LocalCls\n"
        "    return x\n\n"
        "def unexecuted_fn() -> int:\n"
        "    return 99\n",
        encoding="utf-8",
    )
    untracked_file = pkg_dir / "untracked.py"
    untracked_file.write_text('"""Untracked."""\ndef f() -> int:\n    return 1\n', encoding="utf-8")

    # 1. Partial coverage report: untracked_file missing & unexecuted_fn not covered
    cov_partial = tmp_path / "cov_partial.json"
    cov_partial.write_text(
        json.dumps(
            {
                "files": {
                    f"/prefix/{mod_file.as_posix()}": {
                        "executed_lines": [19, 22, 28, 29],
                        "excluded_lines": [],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert main([str(cov_partial), str(pkg_dir)]) == 1

    # 2. Full coverage report on mod_file alone -> exits 0
    cov_full = tmp_path / "cov_full.json"
    cov_full.write_text(
        json.dumps(
            {
                "files": {
                    mod_file.as_posix(): {
                        "executed_lines": [19, 22, 24, 28, 29, 32],
                        "excluded_lines": [],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert main([str(cov_full), str(mod_file)]) == 0
