from __future__ import annotations

from agentic_patterns_examples.llm import ScriptedLLM
from agentic_patterns_examples.patterns import routing

ROUTES = {"code": "coder", "math": "mathematician"}


def test_routing_picks_handler() -> None:
    llm = ScriptedLLM(["Math.", "42"])
    result = routing.run(llm, "2*21", ROUTES, "generalist")
    assert (result.label, result.output, result.used_fallback) == ("math", "42", False)
    assert llm.calls[1][0] == {"role": "system", "content": "mathematician"}


def test_routing_unknown_label_uses_fallback() -> None:
    llm = ScriptedLLM(["poetry", "roses"])
    result = routing.run(llm, "write", ROUTES, "generalist")
    assert (result.label, result.used_fallback) == ("fallback", True)
    assert llm.calls[1][0]["content"] == "generalist"
