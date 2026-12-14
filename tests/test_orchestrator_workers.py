from __future__ import annotations

from agentic_patterns_examples.llm import ScriptedLLM
from agentic_patterns_examples.patterns import orchestrator_workers


def test_orchestrator_runs_worker_per_subtask_then_synthesizes() -> None:
    llm = ScriptedLLM(['["a", "b"]', "ra", "rb", "final"])
    result = orchestrator_workers.run(llm, "task")
    assert result.subtasks == ["a", "b"]
    assert result.outputs == ["ra", "rb"]
    assert result.answer == "final"
    assert len(llm.calls) == 4


def test_orchestrator_caps_subtasks_and_accepts_plain_lines() -> None:
    llm = ScriptedLLM(["- one\n- two\n- three", "r1", "r2", "done"])
    result = orchestrator_workers.run(llm, "task", max_subtasks=2)
    assert result.subtasks == ["one", "two"]


def test_orchestrator_falls_back_to_the_task_itself() -> None:
    llm = ScriptedLLM(["", "r", "done"])
    assert orchestrator_workers.run(llm, "task").subtasks == ["task"]
