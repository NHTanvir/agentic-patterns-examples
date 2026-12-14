from __future__ import annotations

from pathlib import Path

import pytest

from agentic_patterns_examples.tools import calculate, read_file_tool


def test_calculator_basic() -> None:
    assert calculate("(2 + 3) * 4") == "20"
    assert calculate("7 / 2") == "3.5"
    assert calculate("-2 ** 2") == "-4"


@pytest.mark.parametrize(
    "bad",
    [
        "__import__('os').system('ls')",
        "(1).__class__",
        "open('/etc/passwd')",
        "abs(-1)",
        "'a' * 3",
        "1; 2",
        "x + 1",
        "2 ** 100000",
        "1 / 0",
    ],
)
def test_calculator_rejects_non_arithmetic(bad: str) -> None:
    with pytest.raises(ValueError):
        calculate(bad)


def test_read_file_stays_in_sandbox(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("inside")
    outside = tmp_path.parent / "secret.txt"
    outside.write_text("outside")
    tool = read_file_tool(tmp_path)
    assert tool.fn("a.txt") == "inside"
    with pytest.raises(ValueError, match="outside"):
        tool.fn("../secret.txt")
    with pytest.raises(ValueError, match="outside"):
        tool.fn(str(outside))
    with pytest.raises(ValueError, match="no such file"):
        tool.fn("missing.txt")
