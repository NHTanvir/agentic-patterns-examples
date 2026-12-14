"""Tree of thoughts: breadth-first search, `width` kept per level, `depth` levels.

Calls = (1 + width) + (depth - 1) * (width + width * width) when every proposal is full.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..llm import LLM


@dataclass
class TreeResult:
    path: list[str]
    score: float
    levels: int


def _score(text: str) -> float:
    match = re.search(r"\d+(?:\.\d+)?", text)
    return min(float(match.group()), 10.0) if match else 0.0


def _propose(llm: LLM, task: str, path: list[str], width: int) -> list[str]:
    so_far = "\n".join(f"{i}. {t}" for i, t in enumerate(path, 1)) or "(nothing yet)"
    reply = llm.complete(
        [
            {
                "role": "user",
                "content": f"Task: {task}\n\nThoughts so far:\n{so_far}\n\n"
                f"Propose {width} different next thoughts, one per line.",
            }
        ]
    )
    lines = (re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip() for line in reply.splitlines())
    return [line for line in lines if line][:width]


def run(llm: LLM, task: str, width: int = 2, depth: int = 2) -> TreeResult:
    frontier: list[tuple[float, list[str]]] = [(0.0, [])]
    levels = 0
    for _ in range(depth):
        scored: list[tuple[float, list[str]]] = []
        for _, path in frontier:
            for thought in _propose(llm, task, path, width):
                candidate = [*path, thought]
                rating = llm.complete(
                    [
                        {
                            "role": "user",
                            "content": f"Task: {task}\n\nReasoning path:\n"
                            + "\n".join(candidate)
                            + "\n\nRate how promising this path is, 0 to 10. Reply with a number.",
                        }
                    ]
                )
                scored.append((_score(rating), candidate))
        if not scored:
            break
        frontier = sorted(scored, key=lambda item: item[0], reverse=True)[:width]
        levels += 1
    best_score, best_path = frontier[0]
    return TreeResult(best_path, best_score, levels)
