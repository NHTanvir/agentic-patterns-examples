from __future__ import annotations

import pytest

from agentic_patterns_examples.llm import (
    CallCounter,
    LLMError,
    OpenAICompatible,
    ScriptedLLM,
    ScriptExhausted,
)
from tests.conftest import _Handler


def test_openai_compatible_request_shape(server: str) -> None:
    llm = OpenAICompatible(server, "m1", api_key="k")
    out = llm.complete([{"role": "user", "content": "hi"}], temperature=0.3, max_tokens=5)
    assert out == "hello"
    seen = _Handler.seen[0]
    assert seen["path"] == "/v1/chat/completions"
    assert seen["auth"] == "Bearer k"
    assert seen["body"] == {
        "model": "m1",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.3,
        "max_tokens": 5,
    }


def test_retries_once_on_5xx(server: str) -> None:
    _Handler.fail_first = 1
    llm = OpenAICompatible(server, "m", retry_delay=0)
    assert llm.complete([{"role": "user", "content": "x"}]) == "hello"
    assert _Handler.hits == 2


def test_gives_up_after_one_retry(server: str) -> None:
    _Handler.fail_first = 5
    llm = OpenAICompatible(server, "m", retry_delay=0)
    with pytest.raises(LLMError, match="HTTP 503"):
        llm.complete([{"role": "user", "content": "x"}])
    assert _Handler.hits == 2


def test_connection_error_is_llm_error() -> None:
    llm = OpenAICompatible("http://127.0.0.1:1/v1", "m", timeout=2)
    with pytest.raises(LLMError):
        llm.complete([{"role": "user", "content": "x"}])


def test_scripted_llm_raises_when_exhausted() -> None:
    llm = ScriptedLLM(["only"])
    assert llm.complete([{"role": "user", "content": "a"}]) == "only"
    with pytest.raises(ScriptExhausted):
        llm.complete([{"role": "user", "content": "b"}])


def test_scripted_llm_records_calls_and_runs_callables() -> None:
    llm = ScriptedLLM([lambda m: m[-1]["content"].upper()])
    assert llm.complete([{"role": "user", "content": "abc"}]) == "ABC"
    assert llm.calls == [[{"role": "user", "content": "abc"}]]


def test_call_counter_counts() -> None:
    counter = CallCounter(ScriptedLLM(["a", "b"]))
    counter.complete([{"role": "user", "content": "x"}])
    counter.complete([{"role": "user", "content": "y"}])
    assert counter.calls == 2
