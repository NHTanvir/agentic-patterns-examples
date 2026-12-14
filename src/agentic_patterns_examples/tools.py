"""Tools for the loops: a sandboxed calculator and read-only file access in one folder."""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    fn: Callable[[str], str]
    side_effect: bool = False


_BINARY: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_MAX_EXPONENT = 1000


def _walk(node: ast.AST) -> float:
    """Walk the tree, allowing only number literals and the operators above."""
    if isinstance(node, ast.Constant):
        value = node.value
        if type(value) is int or type(value) is float:
            return float(value)
        raise ValueError("only numbers are allowed")
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _walk(node.left), _walk(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError("exponent too large")
        return _BINARY[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_walk(node.operand))
    raise ValueError("only numbers and + - * / // % ** are allowed")


def calculate(expression: str) -> str:
    """Compute an arithmetic expression; anything else raises ValueError."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"not an expression: {exc.msg}") from exc
    try:
        result = _walk(tree.body)
        return str(int(result)) if result.is_integer() else str(result)
    except (ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"cannot compute: {exc}") from exc


calculator = Tool("calculator", "Compute arithmetic, e.g. '(2 + 3) * 4'.", calculate)

_MAX_CHARS = 20_000


def read_file_tool(root: str | Path) -> Tool:
    """Read-only access to files inside `root`; paths that escape it are refused."""
    base = Path(root).resolve()

    def read_file(path: str) -> str:
        target = (base / path.strip()).resolve()
        if not target.is_relative_to(base):
            raise ValueError("path is outside the sandbox folder")
        if not target.is_file():
            raise ValueError(f"no such file: {path.strip()}")
        return target.read_text(encoding="utf-8", errors="replace")[:_MAX_CHARS]

    return Tool("read_file", "Read a text file by relative path.", read_file)
