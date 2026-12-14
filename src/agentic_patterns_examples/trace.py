"""JSONL trace of every LLM call: pattern, step, prompt, output, ms."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from .llm import LLM, Message


class Tracer:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.records: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        if self.path:
            self.path.write_text("", encoding="utf-8")

    def record(
        self, pattern: str, step: int, prompt: list[Message], output: str, ms: float
    ) -> None:
        entry = {"pattern": pattern, "step": step, "prompt": prompt, "output": output, "ms": ms}
        with self._lock:
            self.records.append(entry)
            if self.path:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(entry) + "\n")


class TracedLLM:
    def __init__(self, llm: LLM, tracer: Tracer, pattern: str) -> None:
        self._llm = llm
        self._tracer = tracer
        self._pattern = pattern
        self._step = 0
        self._lock = threading.Lock()

    def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        with self._lock:
            self._step += 1
            step = self._step
        start = time.perf_counter()
        output = self._llm.complete(messages, temperature=temperature, max_tokens=max_tokens)
        ms = round((time.perf_counter() - start) * 1000, 2)
        self._tracer.record(self._pattern, step, messages, output, ms)
        return output
