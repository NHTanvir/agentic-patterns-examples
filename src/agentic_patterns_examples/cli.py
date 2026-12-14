"""Command line: `agentic-patterns-examples run <pattern> "<task>" --base-url ... --model ...`."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Sequence

from .llm import LLM, LLMError, OpenAICompatible
from .patterns import (
    chain_of_verification,
    evaluator_optimizer,
    human_approval,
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
from .tools import Tool, calculator, read_file_tool
from .trace import TracedLLM, Tracer

Runner = Callable[[LLM, str, argparse.Namespace], str]

ROUTES = {
    "code": "You are a careful software engineer. Answer with working code and a short note.",
    "math": "You are a mathematician. Show the steps, then the result.",
    "writing": "You are an editor. Produce clear, concise prose.",
}


def _tools(args: argparse.Namespace) -> list[Tool]:
    tools = [calculator]
    if args.sandbox:
        tools.append(read_file_tool(args.sandbox))
    return human_approval.guard(tools)


def _judge(llm: LLM, task: str) -> Callable[[str], tuple[bool, str]]:
    def check(answer: str) -> tuple[bool, str]:
        verdict = llm.complete(
            [
                {
                    "role": "user",
                    "content": f"Task: {task}\n\nAnswer:\n{answer}\n\n"
                    "Reply `PASS` if the answer is correct, else `FAIL: <why>`.",
                }
            ]
        ).strip()
        return verdict.upper().startswith("PASS"), verdict

    return check


def _run_react(llm: LLM, task: str, args: argparse.Namespace) -> str:
    result = react_loop.run(llm, task, _tools(args), max_steps=args.max_steps)
    return (
        result.answer
        if result.finished and result.answer
        else f"(no answer in {result.steps} steps)"
    )


def _run_plan(llm: LLM, task: str, args: argparse.Namespace) -> str:
    result = plan_and_execute.run(llm, task, max_steps=args.max_steps)
    return result.results[-1][1] if result.results else "(no steps completed)"


def _run_sectioning(llm: LLM, task: str, args: argparse.Namespace) -> str:
    parts = parallelization.sectioning(llm, task, ["introduction", "main points", "conclusion"])
    return "\n\n".join(f"## {name}\n{text}" for name, text in parts.items())


PATTERNS: dict[str, tuple[str, Runner]] = {
    "prompt_chaining": (
        "draft, then improve, with a gate between steps",
        lambda llm, task, a: (
            prompt_chaining.run(
                llm, task, ["Draft an answer.", "Improve the draft. Return only the final answer."]
            ).output
        ),
    ),
    "routing": (
        "classify the task, hand it to a specialist prompt",
        lambda llm, task, a: routing.run(llm, task, ROUTES, "You are a helpful assistant.").output,
    ),
    "sectioning": ("answer three sections in parallel", _run_sectioning),
    "voting": (
        "ask five times, return the majority answer",
        lambda llm, task, a: parallelization.voting(llm, task, n=5).answer,
    ),
    "orchestrator_workers": (
        "plan subtasks, run workers, synthesize",
        lambda llm, task, a: orchestrator_workers.run(llm, task).answer,
    ),
    "evaluator_optimizer": (
        "generate, judge, revise until PASS",
        lambda llm, task, a: (
            evaluator_optimizer.run(
                llm, task, "The answer is correct, complete and concise."
            ).output
        ),
    ),
    "react_loop": ("tool-using loop (calculator; read_file with --sandbox)", _run_react),
    "reflection": (
        "draft, critique, revise twice",
        lambda llm, task, a: reflection.run(llm, task).final,
    ),
    "reflexion": (
        "retry with lessons from failures (an LLM judge is the checker)",
        lambda llm, task, a: reflexion.run(llm, task, _judge(llm, task)).answer,
    ),
    "plan_and_execute": ("plan, run each step, re-plan on failure", _run_plan),
    "chain_of_verification": (
        "answer, check the facts independently, correct",
        lambda llm, task, a: chain_of_verification.run(llm, task).answer,
    ),
    "tree_of_thoughts": (
        "breadth-first search over reasoning steps",
        lambda llm, task, a: "\n".join(tree_of_thoughts.run(llm, task).path),
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentic-patterns-examples", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list the patterns")
    run = sub.add_parser("run", help="run a pattern against a model")
    run.add_argument("pattern", choices=sorted(PATTERNS))
    run.add_argument("task")
    run.add_argument(
        "--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    run.add_argument("--model", default=os.environ.get("APE_MODEL", ""))
    run.add_argument(
        "--max-steps", type=int, default=6, help="cap for react_loop and plan_and_execute"
    )
    run.add_argument("--sandbox", help="folder the read_file tool may read (off by default)")
    run.add_argument("--trace", help="write a JSONL trace of every LLM call to this path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "list":
        for name in sorted(PATTERNS):
            print(f"{name:24} {PATTERNS[name][0]}")
        return 0
    if not args.model:
        print("error: set --model or APE_MODEL", file=sys.stderr)
        return 2
    llm: LLM = OpenAICompatible(args.base_url, args.model, os.environ.get("OPENAI_API_KEY", ""))
    if args.trace:
        llm = TracedLLM(llm, Tracer(args.trace), args.pattern)
    try:
        print(PATTERNS[args.pattern][1](llm, args.task, args))
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
