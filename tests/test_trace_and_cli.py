from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_patterns_examples import cli
from agentic_patterns_examples.llm import ScriptedLLM
from agentic_patterns_examples.trace import TracedLLM, Tracer
from tests.conftest import _Handler


def test_trace_writes_one_jsonl_line_per_call(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    llm = TracedLLM(ScriptedLLM(["a", "b"]), Tracer(path), "demo")
    llm.complete([{"role": "user", "content": "x"}])
    llm.complete([{"role": "user", "content": "y"}])
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["step"] for r in rows] == [1, 2]
    assert rows[0]["pattern"] == "demo"
    assert rows[1]["output"] == "b"
    assert rows[0]["prompt"] == [{"role": "user", "content": "x"}]
    assert rows[0]["ms"] >= 0


def test_cli_list(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "react_loop" in out and "tree_of_thoughts" in out


def test_cli_requires_model(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("APE_MODEL", raising=False)
    assert cli.main(["run", "reflection", "t"]) == 2
    assert "APE_MODEL" in capsys.readouterr().err


def test_cli_runs_a_pattern_against_an_endpoint(
    server: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    trace = tmp_path / "trace.jsonl"
    code = cli.main(
        ["run", "prompt_chaining", "t", "--base-url", server, "--model", "m", "--trace", str(trace)]
    )
    assert code == 0
    assert capsys.readouterr().out.strip() == "hello"
    assert len(trace.read_text().splitlines()) == 2
    assert _Handler.seen[0]["body"]["model"] == "m"


def test_cli_reports_endpoint_errors(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(
        ["run", "reflection", "t", "--base-url", "http://127.0.0.1:1/v1", "--model", "m"]
    )
    assert code == 1
    assert "error:" in capsys.readouterr().err
