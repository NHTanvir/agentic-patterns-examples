from __future__ import annotations

import pytest

from agentic_patterns_examples.llm import ScriptedLLM
from agentic_patterns_examples.patterns import human_approval, react_loop
from agentic_patterns_examples.tools import Tool, calculator


def _writer(log: list[str]) -> Tool:
    def write(text: str) -> str:
        log.append(text)
        return "written"

    return Tool("write", "write a note", write, side_effect=True)


def test_human_approval_blocks_without_yes() -> None:
    log: list[str] = []
    tool = human_approval.guard([_writer(log)], ask=lambda _: "n")[0]
    with pytest.raises(PermissionError):
        tool.fn("secret")
    assert log == []


def test_human_approval_runs_on_yes() -> None:
    log: list[str] = []
    tool = human_approval.guard([_writer(log)], ask=lambda _: " Yes ")[0]
    assert tool.fn("note") == "written"
    assert log == ["note"]


def test_read_only_tools_are_not_gated() -> None:
    asked: list[str] = []

    def ask(question: str) -> str:
        asked.append(question)
        return "n"

    tools = human_approval.guard([calculator], ask=ask)
    assert tools[0].fn("1 + 1") == "2"
    assert asked == []


def test_denied_call_reaches_the_model_as_an_error() -> None:
    log: list[str] = []
    tools = human_approval.guard([_writer(log)], ask=lambda _: "")
    llm = ScriptedLLM(['{"tool": "write", "input": "x"}', '{"answer": "done"}'])
    react_loop.run(llm, "t", tools)
    assert "the user denied" in llm.calls[1][-1]["content"]
    assert log == []
