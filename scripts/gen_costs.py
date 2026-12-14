"""Run scripted scenarios for every pattern and write docs/costs.md.

Usage: python scripts/gen_costs.py          (rewrite docs/costs.md)
       python scripts/gen_costs.py --check  (exit 1 if the file is out of date)
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from agentic_patterns_examples.llm import CallCounter, FnLLM, ScriptedLLM
from agentic_patterns_examples.patterns import (
    chain_of_verification,
    evaluator_optimizer,
    orchestrator_workers,
    parallelization,
    plan_and_execute,
    prompt_chaining,
    react_loop,
    reflection,
    reflexion,
    routing,
    tree_of_thoughts,
)
from agentic_patterns_examples.tools import calculator

DOC = Path(__file__).resolve().parent.parent / "docs" / "costs.md"


@dataclass
class Scenario:
    pattern: str
    formula: str
    scenario: str
    failure_modes: str
    run: Callable[[], int]


def _counted(script: list[str]) -> CallCounter:
    return CallCounter(ScriptedLLM(script))


def _chaining() -> int:
    llm = _counted(["outline", "draft", "final"])
    prompt_chaining.run(llm, "t", ["outline", "draft", "polish"])
    return llm.calls


def _routing() -> int:
    llm = _counted(["math", "42"])
    routing.run(llm, "t", {"math": "m", "code": "c"}, "general")
    return llm.calls


def _sectioning() -> int:
    llm = CallCounter(FnLLM(lambda _: "part"))
    parallelization.sectioning(llm, "t", ["intro", "body", "end"])
    return llm.calls


def _voting() -> int:
    llm = _counted(["a", "a", "b", "a", "b"])
    parallelization.voting(llm, "t", n=5)
    return llm.calls


def _orchestrator() -> int:
    llm = _counted(['["a", "b", "c"]', "ra", "rb", "rc", "final"])
    orchestrator_workers.run(llm, "t")
    return llm.calls


def _evaluator() -> int:
    llm = _counted(["v1", "FAIL: a", "v2", "FAIL: b", "v3", "PASS"])
    evaluator_optimizer.run(llm, "t", "c", max_rounds=3)
    return llm.calls


def _react() -> int:
    llm = _counted(
        ['{"tool": "calculator", "input": "2 * 3"}', '{"tool": "calculator", "input": "6 + 1"}']
        + ['{"answer": "7"}']
    )
    react_loop.run(llm, "t", [calculator], max_steps=6)
    return llm.calls


def _reflection() -> int:
    llm = _counted(["d1", "c1", "d2", "c2", "d3"])
    reflection.run(llm, "t", n=2)
    return llm.calls


def _reflexion() -> int:
    llm = _counted(["a1", "l1", "a2", "l2", "a3"])
    reflexion.run(llm, "t", lambda answer: (answer == "a3", "no"), max_attempts=3)
    return llm.calls


def _plan() -> int:
    llm = _counted(["- a\n- b\n- c", "ra", "ERROR b", "- b2\n- c2", "rb2", "rc2"])
    plan_and_execute.run(llm, "t")
    return llm.calls


def _verification() -> int:
    llm = _counted(["base", "q1\nq2\nq3", "c1", "c2", "c3", "final"])
    chain_of_verification.run(llm, "t", max_questions=3)
    return llm.calls


def _tree() -> int:
    def respond(messages: list[dict[str, str]]) -> str:
        return "x\ny" if "Propose" in messages[-1]["content"] else "6"

    llm = CallCounter(FnLLM(respond))
    tree_of_thoughts.run(llm, "t", width=2, depth=2)
    return llm.calls


SCENARIOS = [
    Scenario(
        "prompt_chaining",
        "steps run",
        "3 steps, gate passes",
        "A gate that is too strict stops the chain early; errors in step 1 are copied forward.",
        _chaining,
    ),
    Scenario(
        "routing",
        "2",
        "1 classification + 1 handler",
        "A wrong label sends the task to the wrong specialist; unknown labels use the fallback.",
        _routing,
    ),
    Scenario(
        "parallelization (sectioning)",
        "number of sections",
        "3 sections",
        "Sections cannot see each other, so parts may repeat or contradict.",
        _sectioning,
    ),
    Scenario(
        "parallelization (voting)",
        "n",
        "5 votes",
        "Exact-match tallying splits votes on free text; works best on short labelled answers.",
        _voting,
    ),
    Scenario(
        "orchestrator_workers",
        "2 + k (k subtasks)",
        "3 subtasks",
        "A bad plan misleads every worker; subtasks that are not independent drift apart.",
        _orchestrator,
    ),
    Scenario(
        "evaluator_optimizer",
        "best 2, worst 1 + 2n (n rounds)",
        "fails twice, passes on round 3",
        "A judge that never says PASS burns every round; a lenient judge passes weak output.",
        _evaluator,
    ),
    Scenario(
        "react_loop",
        "at most max_steps",
        "2 tool calls + final answer",
        "Loops on a failing tool until max_steps; malformed JSON wastes a step.",
        _react,
    ),
    Scenario(
        "reflection",
        "1 + 2n",
        "n = 2",
        "The model critiques its own work, so it can miss its own blind spots.",
        _reflection,
    ),
    Scenario(
        "reflexion",
        "best 1, worst 2a - 1 (a attempts)",
        "passes on attempt 3",
        "Needs an outside check; lessons can be wrong and then mislead later attempts.",
        _reflexion,
    ),
    Scenario(
        "plan_and_execute",
        "1 + steps run + re-plans",
        "3 steps, step 2 fails, 1 re-plan, 2 more steps",
        "A step that fails every time exhausts the re-plan budget.",
        _plan,
    ),
    Scenario(
        "chain_of_verification",
        "3 + q (q questions)",
        "3 verification questions",
        "Checks come from the same model, so a shared misconception passes verification.",
        _verification,
    ),
    Scenario(
        "tree_of_thoughts",
        "(1 + w) + (d - 1)(w + w^2)",
        "width 2, depth 2",
        "Cost grows with w^2 per level; weak scores prune the right branch.",
        _tree,
    ),
    Scenario(
        "human_approval",
        "0 (no LLM calls)",
        "gate around a side-effect tool",
        "Approval fatigue: users who press y without reading defeat the gate.",
        lambda: 0,
    ),
]


def build() -> str:
    lines = [
        "# LLM calls per pattern",
        "",
        "Generated by `scripts/gen_costs.py` from scripted scenarios. Do not edit by hand.",
        "Counts are calls, not tokens: later calls in a loop carry longer prompts.",
        "",
        "| Pattern | Calls (formula) | Scenario | Measured |",
        "|---|---|---|---|",
    ]
    measured = [(s, s.run()) for s in SCENARIOS]
    lines += [f"| `{s.pattern}` | {s.formula} | {s.scenario} | {n} |" for s, n in measured]
    lines += ["", "## Failure modes", ""]
    lines += [f"- **`{s.pattern}`** — {s.failure_modes}" for s, _ in measured]
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    text = build()
    if "--check" in argv:
        return 0 if DOC.exists() and DOC.read_text(encoding="utf-8") == text else 1
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
