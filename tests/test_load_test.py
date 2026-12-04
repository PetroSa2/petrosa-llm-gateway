from __future__ import annotations

import importlib.util
import sys
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path
from typing import cast

import pytest

SPEC = importlib.util.spec_from_file_location(
    "scripts.load_test", Path(__file__).parents[1] / "scripts/load_test.py"
)
assert SPEC and SPEC.loader
load_test = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = load_test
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


def test_run_executes_replay_and_cleans_up(monkeypatch: pytest.MonkeyPatch) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(load_test.os, "getpid", lambda: 123)
    monkeypatch.setattr(load_test.time, "sleep", lambda _: None)
    monkeypatch.setattr(load_test, "request", lambda *_: (200, 0.1))
    monkeypatch.setattr(load_test, "run_gate", lambda *_: (True, 0.1, 1))

    class Response:
        status = 200

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *_: object) -> None:
            return None

    def fake_run(command: list[str], **_: object) -> object:
        commands.append(command)
        return type("Result", (), {"stdout": "", "stderr": ""})()

    monkeypatch.setattr(load_test.subprocess, "run", fake_run)
    monkeypatch.setattr(
        load_test.subprocess, "check_output", lambda _: b'{"calls": {"x": 2}}'
    )
    monkeypatch.setattr(
        load_test.urllib.request, "urlopen", lambda *_args, **_kwargs: Response()
    )

    assert load_test.run(3, "image:tag") == 0
    assert ["docker", "network", "create", "gwload-123"] in commands
    assert ["docker", "network", "rm", "gwload-123"] in commands
    assert ["docker", "rm", "-f", "gwload-123-gateway"] in commands


def test_run_reports_unready_gateway_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(load_test.os, "getpid", lambda: 456)
    monkeypatch.setattr(load_test.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        load_test.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(urllib.error.URLError("down")),
    )

    def fake_run(command: list[str], **_: object) -> object:
        commands.append(command)
        return type("Result", (), {"stdout": "startup failed", "stderr": ""})()

    monkeypatch.setattr(load_test.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="gateway did not become ready"):
        load_test.run(2, "image:tag")
    assert ["docker", "rm", "-f", "gwload-456-gateway"] in commands
    assert ["docker", "network", "rm", "gwload-456"] in commands


def test_request_sends_deadline_header_and_returns_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class Response:
        status = 201

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *_: object) -> None:
            return None

    def fake_urlopen(request: object, **_: object) -> Response:
        captured["request"] = request
        return Response()

    monkeypatch.setattr(load_test.time, "monotonic", iter((1.0, 1.5)).__next__)
    monkeypatch.setattr(load_test.urllib.request, "urlopen", fake_urlopen)

    status, duration = load_test.request(
        "http://gateway", "key", {"model": "test"}, 3.5
    )
    request = cast(urllib.request.Request, captured["request"])
    assert status == 201
    assert duration == 0.5
    assert request.full_url == "http://gateway/v1/chat/completions"
    assert request.get_header("X-petrosa-deadline-ms") == "3500"


def test_request_returns_http_error_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(load_test.time, "monotonic", iter((1.0, 1.5)).__next__)
    monkeypatch.setattr(
        load_test.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            urllib.error.HTTPError("http://gateway", 429, "throttled", Message(), None)
        ),
    )

    assert load_test.request("http://gateway", "key", {"model": "test"}) == (429, 0.5)


def test_main_parses_arguments_and_returns_run_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        load_test.sys,
        "argv",
        ["load_test.py", "--calls", "9", "--image", "test:image"],
    )
    monkeypatch.setattr(
        load_test, "run", lambda calls, image: calls + (image == "test:image")
    )

    assert load_test.main() == 10
