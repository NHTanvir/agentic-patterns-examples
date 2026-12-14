"""ReAct loop: JSON-in-text tool calls, observations fed back. Calls <= max_steps."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..llm import LLM, Message
from ..tools import Tool

SYSTEM = """Solve the task using tools. Reply with exactly one JSON object per turn:
{"tool": "<name>", "input": "<text>"}  to use a tool, or
{"answer": "<final answer>"}  when you are done.
Tools:
"""


@dataclass
class ReactResult:
    answer: str | None
    steps: int
    finished: bool


def _first_json(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char == "{":
            try:
                value, _ = decoder.raw_decode(text[index:])
            except ValueError:
                continue
            if isinstance(value, dict):
                return value
    return None


def _act(call: dict[str, Any], tools: dict[str, Tool]) -> str:
    name = str(call.get("tool", ""))
    tool = tools.get(name)
    if tool is None:
        return f"Error: unknown tool '{name}'. Available: {', '.join(tools)}"
    try:
        return tool.fn(str(call.get("input", "")))
    except Exception as exc:  # the error goes back to the model, not up the stack
        return f"Error: {exc}"


def run(llm: LLM, task: str, tools: Sequence[Tool], max_steps: int = 6) -> ReactResult:
    by_name = {tool.name: tool for tool in tools}
    listing = "\n".join(f"- {t.name}: {t.description}" for t in tools)
    messages: list[Message] = [
        {"role": "system", "content": SYSTEM + listing},
        {"role": "user", "content": task},
    ]
    for step in range(1, max_steps + 1):
        reply = llm.complete(messages)
        messages.append({"role": "assistant", "content": reply})
        call = _first_json(reply)
        if call is None:
            observation = "Error: reply with one JSON object."
        elif "answer" in call:
            return ReactResult(str(call["answer"]), step, finished=True)
        else:
            observation = _act(call, by_name)
        messages.append({"role": "user", "content": f"Observation: {observation}"})
    return ReactResult(None, max_steps, finished=False)
