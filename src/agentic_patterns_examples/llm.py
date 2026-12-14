"""The LLM protocol, an OpenAI-compatible client, and test doubles."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any, Protocol

Message = dict[str, str]


class LLM(Protocol):
    def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str: ...


class LLMError(RuntimeError):
    """The model endpoint failed or returned something unusable."""


class ScriptExhausted(LLMError):
    """ScriptedLLM was called more times than it has outputs."""


class OpenAICompatible:
    """Talks to any `/chat/completions` endpoint: OpenAI, Ollama, vLLM, LM Studio, OpenRouter."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: float = 60.0,
        retry_delay: float = 1.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.retry_delay = retry_delay

    def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        data = self._post(body)
        try:
            return str(data["choices"][0]["message"]["content"] or "")
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected response shape: {str(data)[:200]}") from exc

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = json.dumps(body).encode()
        for attempt in (0, 1):
            request = urllib.request.Request(
                f"{self.base_url}/chat/completions", data=payload, headers=headers, method="POST"
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    result: dict[str, Any] = json.load(response)
                    return result
            except urllib.error.HTTPError as exc:
                if attempt == 0 and (exc.code == 429 or exc.code >= 500):
                    time.sleep(self.retry_delay)
                    continue
                raise LLMError(
                    f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:200]}"
                ) from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                raise LLMError(f"request failed: {exc}") from exc
        raise LLMError("unreachable")


Scripted = str | Callable[[list[Message]], str]


class ScriptedLLM:
    """Replays fixed outputs in order; records every call. For tests and cost scenarios."""

    def __init__(self, outputs: Sequence[Scripted]) -> None:
        self._outputs = list(outputs)
        self._lock = threading.Lock()
        self.calls: list[list[Message]] = []

    def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        with self._lock:
            self.calls.append([dict(m) for m in messages])
            if not self._outputs:
                raise ScriptExhausted(f"script ran out after {len(self.calls) - 1} calls")
            item = self._outputs.pop(0)
        return item(messages) if callable(item) else item


class FnLLM:
    """Answers every call with `fn(messages)`; use when call order is not deterministic."""

    def __init__(self, fn: Callable[[list[Message]], str]) -> None:
        self._fn = fn

    def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        return self._fn(messages)


class CallCounter:
    """Wraps an LLM and counts its calls (thread-safe)."""

    def __init__(self, llm: LLM) -> None:
        self._llm = llm
        self._lock = threading.Lock()
        self.calls = 0

    def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        with self._lock:
            self.calls += 1
        return self._llm.complete(messages, temperature=temperature, max_tokens=max_tokens)
