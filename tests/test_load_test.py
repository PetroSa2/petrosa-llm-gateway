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


def test_gate_allows_multiple_provider_throttles_before_recovery() -> None:
    results = [(429, 0.1), (429, 0.1), (200, 0.2)]
    assert load_test.run_gate(results, (200, 0.2), 3)[0]


def test_gate_rejects_failed_settled_request() -> None:
    results = [(429, 0.1), (200, 0.2)]
    assert not load_test.run_gate(results, (503, 0.2), 2)[0]


def test_gate_rejects_no_successful_proxy_requests() -> None:
    results = [(429, 0.1), (503, 0.2)]
    passed, p95, throttles = load_test.run_gate(results, (503, 0.2), 1)
    assert not passed
    assert p95 == float("inf")
    assert throttles == 1


def test_build_commands_wire_proxy_to_redis_and_mock(tmp_path: Path) -> None:
    redis, mock, gateway = load_test.build_commands(
        "net", "gw", "mock", "redis", "image:tag", tmp_path
    )
    assert redis[-1] == "redis:7-alpine"
    assert "/mock/mock_provider.py" in mock
    assert "REDIS_URL=redis://redis:6379/0" in gateway
    assert "PROVIDER_API_BASE=http://mock:8080/v1" in gateway


def test_build_commands_mounts_secrets_and_exposes_gateway_port(tmp_path: Path) -> None:
    _, _, gateway = load_test.build_commands(
        "net", "gw", "mock", "redis", "image:tag", tmp_path
    )
    assert "127.0.0.1:14001:4000" in gateway
    assert f"{tmp_path}:/var/run/secrets/llm-gateway:ro" in gateway


def test_gate_rejects_no_provider_calls() -> None:
    results = [(429, 0.1), (200, 0.2)]
    assert not load_test.run_gate(results, (200, 0.2), 0)[0]


def test_gate_uses_the_slowest_successful_call_for_p95() -> None:
    results = [(429, 0.1), *[(200, 0.1)] * 18, (200, 7.1), (200, 7.2)]
    passed, p95, _ = load_test.run_gate(results, (200, 0.1), 21)
    assert not passed
    assert p95 == 7.1
