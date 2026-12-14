"""Human approval: side-effect tools pause for a y/n before they run. Adds no LLM calls."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from ..tools import Tool


def guard(tools: Sequence[Tool], ask: Callable[[str], str] = input) -> list[Tool]:
    """Wrap every tool with `side_effect=True`; it runs only if `ask` returns y or yes."""

    def wrap(tool: Tool) -> Tool:
        def gated(text: str) -> str:
            answer = ask(f"Allow {tool.name}({text!r})? [y/N] ").strip().lower()
            if answer not in {"y", "yes"}:
                raise PermissionError("the user denied this tool call")
            return tool.fn(text)

        return Tool(tool.name, tool.description, gated, side_effect=True)

    return [wrap(tool) if tool.side_effect else tool for tool in tools]
