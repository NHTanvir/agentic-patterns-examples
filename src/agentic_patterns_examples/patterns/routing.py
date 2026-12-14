"""Routing: classify the task, then hand it to the matching prompt. Calls = 2."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ..llm import LLM


@dataclass
class RouteResult:
    label: str
    output: str
    used_fallback: bool


def run(llm: LLM, task: str, routes: Mapping[str, str], fallback: str) -> RouteResult:
    """`routes` maps a label to the system prompt of its handler; unknown labels use `fallback`."""
    labels = ", ".join(routes)
    verdict = llm.complete(
        [
            {
                "role": "user",
                "content": f"Classify the task as exactly one of: {labels}.\n"
                f"Reply with the label only.\n\nTask: {task}",
            }
        ]
    )
    wanted = verdict.strip().strip(".\"'`").lower()
    label = next((name for name in routes if name.lower() == wanted), None)
    system = routes[label] if label else fallback
    output = llm.complete(
        [{"role": "system", "content": system}, {"role": "user", "content": task}]
    )
    return RouteResult(label or "fallback", output, used_fallback=label is None)
