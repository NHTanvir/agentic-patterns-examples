from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gen_costs", ROOT / "scripts" / "gen_costs.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_costs_doc_matches_generated() -> None:
    expected = _load().build()
    assert (ROOT / "docs" / "costs.md").read_text(encoding="utf-8") == expected


def test_measured_counts_match_the_formulas() -> None:
    measured = {s.pattern: s.run() for s in _load().SCENARIOS}
    assert measured["reflection"] == 1 + 2 * 2
    assert measured["orchestrator_workers"] == 2 + 3
    assert measured["routing"] == 2
    assert measured["parallelization (voting)"] == 5
    assert measured["tree_of_thoughts"] == (1 + 2) + (2 - 1) * (2 + 2**2)
    assert measured["human_approval"] == 0
