from __future__ import annotations

import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "load_test", Path(__file__).parents[1] / "scripts/load_test.py"
)
assert SPEC and SPEC.loader
load_test = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(load_test)


def test_gate_passes_only_real_proxy_shape() -> None:
    results = [(429, 0.1), (200, 0.2), (200, 0.3)]
    assert load_test.run_gate(results, (200, 0.2), 3)[0]


def test_gate_rejects_missing_hook_provider_calls() -> None:
    results = [(429, 0.1), (200, 0.2), (200, 0.3)]
    assert not load_test.run_gate(results, (200, 0.2), 1)[0]


def test_gate_rejects_deadline_regression() -> None:
    results = [(429, 0.1), (200, 7.1), (200, 7.2)]
    assert not load_test.run_gate(results, (200, 0.2), 3)[0]


def test_gate_rejects_scripted_429_count() -> None:
    results = [(429, 0.1), (429, 0.1), (200, 0.2)]
    assert not load_test.run_gate(results, (200, 0.2), 3)[0]
