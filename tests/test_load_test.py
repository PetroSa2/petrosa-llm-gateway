from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import sys
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path
from typing import cast

import pytest
import yaml

SPEC = importlib.util.spec_from_file_location(
    "scripts.load_test", Path(__file__).parents[1] / "scripts/load_test.py"
)
assert SPEC and SPEC.loader
load_test = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = load_test
SPEC.loader.exec_module(load_test)

CIO_FAST = [(0.1, 10), (2.5, 12), (math.inf, 12)]
HOLMES_SLOW = [(0.1, 0), (30.0, 10), (math.inf, 12)]


def good() -> object:
    return load_test.Replay(
        cio_waits=CIO_FAST,
        holmes_waits=HOLMES_SLOW,
        settled_statuses=[200] * 8,
        ok_responses=20,
        provider_calls=22,
        throttles=2,
        rpm_end=25.0,
    )


def failures(**change: object) -> list[str]:
    return load_test.run_gate(dataclasses.replace(good(), **change))


def test_gate_passes_a_replay_that_meets_every_criterion() -> None:
    assert failures() == []


def test_gate_rejects_cio_p95_queue_wait_over_budget() -> None:
    slow = [(0.1, 3), (30.0, 12), (math.inf, 12)]
    assert any("p95 queue wait" in f for f in failures(cio_waits=slow))


def test_gate_rejects_holmes_not_queued_behind_cio() -> None:
    assert any("behind" in f for f in failures(holmes_waits=CIO_FAST))


def test_gate_rejects_too_few_samples() -> None:
    assert any("too few" in f for f in failures(cio_waits=[(0.1, 2), (math.inf, 2)]))
    assert any("too few" in f for f in failures(holmes_waits=[]))


def test_gate_rejects_a_replay_that_never_throttled() -> None:
    assert failures(throttles=0)
    assert failures(rpm_end=load_test.SEED_RPM)


def test_gate_rejects_a_failed_request_after_settling() -> None:
    assert any("settling" in f for f in failures(settled_statuses=[200, 429, 200]))
    assert any("settling" in f for f in failures(settled_statuses=[200, 503]))
    assert any("settling" in f for f in failures(settled_statuses=[]))


def test_gate_rejects_calls_that_skipped_the_provider() -> None:
    assert any("provider" in f for f in failures(provider_calls=3))


def test_p95_is_the_bucket_holding_the_95th_percentile() -> None:
    assert load_test.p95([(1.0, 94), (5.0, 96), (math.inf, 100)]) == 5.0
    assert load_test.p95([]) == math.inf


METRICS = "\n".join(
    [
        'llm_gateway_wait_seconds_bucket{caller="cio",class="trading",le="0.5",outcome="started"} 7.0',
        'llm_gateway_wait_seconds_bucket{caller="cio",class="trading",le="+Inf",outcome="started"} 9.0',
        'llm_gateway_wait_seconds_bucket{caller="cio",class="trading",le="+Inf",outcome="account_throttled"} 4.0',
        'llm_gateway_wait_seconds_bucket{caller="holmes",class="ops",le="+Inf",outcome="started"} 3.0',
        'llm_gateway_provider_throttles_total{alias="petrosa-primary"} 2.0',
        "llm_gateway_rate_rpm 25.0",
    ]
)


def test_histogram_reads_started_buckets_of_one_caller() -> None:
    buckets = load_test.histogram(METRICS, "llm_gateway_wait_seconds", "cio")
    assert buckets == [(0.5, 7), (math.inf, 9)]


def test_metric_sums_a_series() -> None:
    assert load_test.metric(METRICS, "llm_gateway_provider_throttles_total") == 2.0
    assert load_test.metric(METRICS, "llm_gateway_rate_rpm") == 25.0
    assert load_test.metric(METRICS, "absent") == 0.0


def test_scheduling_yaml_compresses_only_the_window(tmp_path: Path) -> None:
    path = load_test.scheduling_yaml(tmp_path)
    shipped = yaml.safe_load((load_test.ROOT / "config/scheduling.yaml").read_text())
    written = yaml.safe_load(path.read_text())
    assert written["window_s"] == load_test.WINDOW_S
    assert written["classes"] == shipped["classes"]
    assert written["callers"] == shipped["callers"]


def test_build_commands_wire_proxy_to_redis_mock_and_metrics(tmp_path: Path) -> None:
    names = {"gateway": "gw", "mock": "mock", "redis": "redis"}
    redis, mock, gateway = load_test.build_commands(
        "net", names, "image:tag", tmp_path, tmp_path
    )
    assert redis[-1] == "redis:7-alpine"
    assert "/mock/mock_provider.py" in mock
    assert "REDIS_URL=redis://redis:6379/0" in gateway
    assert "PROVIDER_API_BASE=http://mock:8080/v1" in gateway
    assert "127.0.0.1:14001:4000" in gateway
    assert "127.0.0.1:19090:9090" in gateway
    assert f"{tmp_path}:/var/run/secrets/llm-gateway:ro" in gateway
    assert "GATEWAY_SCHEDULING=/etc/llm-load/scheduling.yaml" in gateway


class Response:
    status = 200

    def __init__(self, body: bytes = b"") -> None:
        self.body = body

    def __enter__(self) -> Response:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body


def test_run_builds_its_containers_from_build_commands_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[list[str]] = []
    built: list[tuple[object, ...]] = []
    real_build = load_test.build_commands
    monkeypatch.setattr(load_test.time, "time_ns", lambda: 123)
    monkeypatch.setattr(load_test.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        load_test,
        "build_commands",
        lambda *a: (built.append(a), real_build(*a))[1],
    )
    monkeypatch.setattr(load_test, "post_json", lambda *_: None)
    monkeypatch.setattr(load_test, "drive", lambda *_: ([200] * 8, 20))
    monkeypatch.setattr(load_test, "run_gate", lambda *_: [])
    seen = json.dumps({"calls": {"m": 22}}).encode()

    def fake_urlopen(url: object, **_: object) -> Response:
        return Response(seen if str(url).endswith("_seen") else METRICS.encode())

    monkeypatch.setattr(load_test.urllib.request, "urlopen", fake_urlopen)

    def fake_run(command: list[str], **_: object) -> object:
        commands.append(command)
        return type("Result", (), {"stdout": "", "stderr": "", "returncode": 0})()

    monkeypatch.setattr(load_test.subprocess, "run", fake_run)

    assert load_test.run(36.0, "image:tag") == 0
    assert len(built) == 1
    network = "gwload-123"
    assert ["docker", "network", "create", network] in commands
    assert any(c[:4] == ["docker", "run", "-d", "--network"] for c in commands)
    assert any(c[-2:] == ["llm-gateway:rate", mock_seed()] for c in commands)
    assert ["docker", "rm", "-f", f"{network}-gateway"] in commands
    assert ["docker", "network", "rm", network] in commands


def mock_seed() -> str:
    return json.dumps({"rpm": load_test.SEED_RPM, "tpm": load_test.SEED_RPM * 2000.0})


def test_run_fails_when_the_gate_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(load_test.time, "sleep", lambda _: None)
    monkeypatch.setattr(load_test, "post_json", lambda *_: None)
    monkeypatch.setattr(load_test, "drive", lambda *_: ([], 0))
    monkeypatch.setattr(load_test, "run_gate", lambda *_: ["nope"])
    monkeypatch.setattr(
        load_test.urllib.request,
        "urlopen",
        lambda *_a, **_k: Response(b'{"calls": {}}'),
    )
    monkeypatch.setattr(
        load_test.subprocess,
        "run",
        lambda *_a, **_k: type("R", (), {"returncode": 0})(),
    )
    assert load_test.run(1.0, "image:tag") == 1


def test_run_reports_unready_gateway_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(load_test.time, "time_ns", lambda: 456)
    monkeypatch.setattr(load_test.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        load_test.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(urllib.error.URLError("down")),
    )

    def fake_run(command: list[str], **_: object) -> object:
        commands.append(command)
        return type(
            "Result", (), {"stdout": "startup failed", "stderr": "", "returncode": 0}
        )()

    monkeypatch.setattr(load_test.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="gateway did not become ready"):
        load_test.run(2.0, "image:tag")
    assert ["docker", "rm", "-f", "gwload-456-gateway"] in commands
    assert ["docker", "network", "rm", "gwload-456"] in commands


def test_run_retries_the_rate_seed_and_reports_unready_mock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seeds: list[list[str]] = []
    monkeypatch.setattr(load_test.time, "sleep", lambda _: None)
    monkeypatch.setattr(load_test, "wait_for", lambda url, _tries: "liveliness" in url)

    def fake_run(command: list[str], **_: object) -> object:
        if "redis-cli" in command:
            seeds.append(command)
        code = 1 if "redis-cli" in command and len(seeds) == 1 else 0
        return type("R", (), {"returncode": code})()

    monkeypatch.setattr(load_test.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="mock provider did not become ready"):
        load_test.run(1.0, "image:tag")
    assert len(seeds) == 2


def test_drive_sends_both_callers_and_marks_settled_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[tuple[str, float | None]] = []

    def fake_request(_base: str, key: str, _body: dict, deadline: float | None):
        sent.append((key, deadline))
        return 200, 0.0

    monkeypatch.setattr(load_test, "request", fake_request)
    monkeypatch.setattr(load_test.time, "sleep", lambda _: None)
    settled, oks = load_test.drive("http://g", 36.0, {"cio": "c", "holmes": "h"})

    assert ("c", load_test.CIO_DEADLINE_S) in sent
    assert ("h", None) in sent
    assert oks == len(sent)
    assert 0 < len(settled) < len(sent)


def test_request_sends_deadline_header_and_returns_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_urlopen(request: object, **_: object) -> Response:
        captured["request"] = request
        return Response()

    monkeypatch.setattr(load_test.time, "monotonic", iter((1.0, 1.5)).__next__)
    monkeypatch.setattr(load_test.urllib.request, "urlopen", fake_urlopen)

    status, duration = load_test.request(
        "http://gateway", "key", {"model": "test"}, 3.5
    )
    request = cast(urllib.request.Request, captured["request"])
    assert status == 200
    assert duration == 0.5
    assert request.full_url == "http://gateway/v1/chat/completions"
    assert request.get_header("X-petrosa-deadline-ms") == "3500"


def test_request_without_a_deadline_sends_no_deadline_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_urlopen(request: object, **_: object) -> Response:
        captured["request"] = request
        return Response()

    monkeypatch.setattr(load_test.urllib.request, "urlopen", fake_urlopen)
    load_test.request("http://gateway", "key", {}, None)
    request = cast(urllib.request.Request, captured["request"])
    assert request.get_header("X-petrosa-deadline-ms") is None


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


def test_request_counts_a_lost_connection_as_status_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        load_test.urllib.request,
        "urlopen",
        lambda *_a, **_k: (_ for _ in ()).throw(ConnectionResetError()),
    )
    assert load_test.request("http://gateway", "key", {})[0] == 0


def test_post_json_and_wait_for(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[urllib.request.Request] = []

    def fake_urlopen(request: urllib.request.Request, **_: object) -> Response:
        captured.append(request)
        return Response()

    monkeypatch.setattr(load_test.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(load_test.time, "sleep", lambda _: None)
    load_test.post_json("http://m/_control", {"reset": True})
    assert json.loads(cast(bytes, captured[0].data)) == {"reset": True}
    assert load_test.wait_for("http://m", 1)
    monkeypatch.setattr(
        load_test.urllib.request,
        "urlopen",
        lambda *_a, **_k: (_ for _ in ()).throw(urllib.error.URLError("down")),
    )
    assert not load_test.wait_for("http://m", 2)


def test_main_parses_arguments_and_returns_run_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        load_test.sys,
        "argv",
        ["load_test.py", "--duration", "9", "--image", "test:image"],
    )
    monkeypatch.setattr(
        load_test,
        "run",
        lambda duration, image: int(duration) + (image == "test:image"),
    )

    assert load_test.main() == 10
