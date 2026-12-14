from __future__ import annotations

from agentic_patterns_examples.llm import ScriptedLLM
from agentic_patterns_examples.patterns import chain_of_verification


def test_chain_of_verification_checks_do_not_see_baseline() -> None:
    llm = ScriptedLLM(
        [
            "Paris is in Spain",
            "1. Where is Paris?\n2. Capital of France?",
            "France",
            "Paris",
            "final",
        ]
    )
    result = chain_of_verification.run(llm, "Where is Paris?")
    assert result.answer == "final"
    assert result.questions == ["Where is Paris?", "Capital of France?"]
    assert all("Spain" not in call[0]["content"] for call in llm.calls[2:4])
    assert "France" in llm.calls[4][0]["content"]
    assert len(llm.calls) == 5


def test_chain_of_verification_caps_questions() -> None:
    llm = ScriptedLLM(["b", "q1\nq2\nq3\nq4", "c1", "c2", "final"])
    result = chain_of_verification.run(llm, "t", max_questions=2)
    assert len(result.questions) == 2
