"""Run a bounded CIO/Holmes replay through the real LiteLLM proxy."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIME_SCALE = 0.02
CIO_DEADLINE_S = 7.0
HOLMES_INTERVAL_S = 60.0 * TIME_SCALE / 12.0
PRIMARY = "nvidia/nemotron-3.5-super-vl-120b-a12b"


def request(
    base: str, key: str, body: dict, deadline: float = CIO_DEADLINE_S
) -> tuple[int, float]:
    started = time.monotonic()
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "x-petrosa-deadline-ms": str(int(deadline * 1000)),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=deadline + 2) as response:  # noqa: S310 - local harness
            return response.status, time.monotonic() - started
    except urllib.error.HTTPError as error:
        return error.code, time.monotonic() - started


def run_gate(
    results: list[tuple[int, float]], settled: tuple[int, float], provider_calls: int
) -> tuple[bool, float, int]:
    """Return gate status and metrics; each failure mode is independently required."""
    durations = sorted(duration for status, duration in results if status == 200)
    p95 = (
        durations[max(0, int(len(durations) * 0.95) - 1)] if durations else float("inf")
    )
    throttles = sum(status == 429 for status, _ in results)
    passed = (
        bool(durations)
        and p95 <= CIO_DEADLINE_S
        and settled[0] == 200
        and throttles >= 1
        and provider_calls > throttles
    )
    return passed, p95, throttles


def run(calls: int, image: str) -> int:
    with tempfile.TemporaryDirectory(prefix="llm-gateway-load-") as directory:
        secrets = Path(directory)
        secrets.chmod(0o755)
        for name, value in {
            "provider-api-key": "load-test-provider",
            "master-key": "load-test-master",
        }.items():
            (secrets / name).write_text(value)
        callers = secrets / "callers"
        callers.mkdir()
        (callers / "cio").write_text("load-test-cio")
        (callers / "holmes").write_text("load-test-holmes")
        for path in secrets.rglob("*"):
            path.chmod(0o644 if path.is_file() else 0o755)

        run_id = f"gwload-{os.getpid()}"
        network = run_id
        gateway, mock, redis = (
            f"{run_id}-{name}" for name in ("gateway", "mock", "redis")
        )
        subprocess.run(
            ["docker", "network", "create", network],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        try:
            subprocess.run(
                [
                    "docker",
                    "run",
                    "-d",
                    "--name",
                    redis,
                    "--network",
                    network,
                    "redis:7-alpine",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            subprocess.run(
                [
                    "docker",
                    "run",
                    "-d",
                    "--name",
                    mock,
                    "--network",
                    network,
                    "-v",
                    f"{ROOT / 'tests'}:/mock:ro",
                    "--entrypoint",
                    "/app/.venv/bin/python",
                    image,
                    "/mock/mock_provider.py",
                    "--port",
                    "8080",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            subprocess.run(
                [
                    "docker",
                    "run",
                    "-d",
                    "--name",
                    gateway,
                    "--network",
                    network,
                    "-p",
                    "127.0.0.1:14001:4000",
                    "-v",
                    f"{secrets}:/var/run/secrets/llm-gateway:ro",
                    "-e",
                    f"PROVIDER_API_BASE=http://{mock}:8080/v1",
                    "-e",
                    f"REDIS_URL=redis://{redis}:6379/0",
                    image,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            base = "http://127.0.0.1:14001"
            for _ in range(90):
                try:
                    with urllib.request.urlopen(f"{base}/health/liveliness", timeout=1):  # noqa: S310
                        break
                except (OSError, urllib.error.URLError, TimeoutError):
                    time.sleep(1)
            else:
                logs = subprocess.run(
                    ["docker", "logs", gateway],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                raise RuntimeError(
                    f"gateway did not become ready:\n{logs.stdout[-4000:]}{logs.stderr[-4000:]}"
                )

            mock_python = "/app/.venv/bin/python"
            control_code = (
                "import json,sys,urllib.request; r=urllib.request.Request("
                "'http://127.0.0.1:8080/_control', data=sys.argv[1].encode(), "
                "headers={'Content-Type':'application/json'}, method='POST'); urllib.request.urlopen(r).read()"
            )
            seen_code = (
                "import urllib.request; print(urllib.request.urlopen("
                "'http://127.0.0.1:8080/_seen').read().decode())"
            )

            def set_rules(rules: dict) -> None:
                subprocess.run(
                    [
                        "docker",
                        "exec",
                        mock,
                        mock_python,
                        "-c",
                        control_code,
                        json.dumps({"reset": True, "rules": rules}),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )

            def provider_calls() -> int:
                output = subprocess.check_output(
                    ["docker", "exec", mock, mock_python, "-c", seen_code]
                )
                return sum(json.loads(output)["calls"].values())

            body = {
                "model": "petrosa-primary",
                "messages": [{"role": "user", "content": "load"}],
            }
            # The first provider call throttles. The real proxy must recover after
            # the cooldown while the burst continues through the scheduler.
            set_rules(
                {
                    PRIMARY: {
                        "status": 429,
                        "headers": {"retry-after": "0.01"},
                        "times": 1,
                    }
                }
            )
            results = [request(base, "load-test-cio", body)]
            time.sleep(1.0)
            set_rules({})
            settled = request(base, "load-test-cio", body)
            results.append(settled)
            for _ in range(max(0, calls - 2)):
                results.append(request(base, "load-test-cio", body))
                time.sleep(0.1)
            calls_seen = provider_calls()
            passed, p95, throttles = run_gate(results, settled, calls_seen)
            print(
                f"load-test calls={len(results)} provider_calls={calls_seen} "
                f"cio_p95_wait_s={p95:.3f} provider_429s={throttles} "
                f"settled_status={settled[0]} redis=enabled"
            )
            return int(not passed)
        finally:
            for container in (gateway, mock, redis):
                subprocess.run(
                    ["docker", "rm", "-f", container],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            subprocess.run(
                ["docker", "network", "rm", network],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )


def build_commands(
    network: str, gateway: str, mock: str, redis: str, image: str, secrets: Path
) -> tuple[list[str], list[str], list[str]]:
    """Build the Redis, provider, and gateway commands used by the integration harness."""
    redis_command = [
        "docker",
        "run",
        "-d",
        "--name",
        redis,
        "--network",
        network,
        "redis:7-alpine",
    ]
    mock_command = [
        "docker",
        "run",
        "-d",
        "--name",
        mock,
        "--network",
        network,
        "-v",
        f"{ROOT / 'tests'}:/mock:ro",
        "--entrypoint",
        "/app/.venv/bin/python",
        image,
        "/mock/mock_provider.py",
        "--port",
        "8080",
    ]
    gateway_command = [
        "docker",
        "run",
        "-d",
        "--name",
        gateway,
        "--network",
        network,
        "-p",
        "127.0.0.1:14001:4000",
        "-v",
        f"{secrets}:/var/run/secrets/llm-gateway:ro",
        "-e",
        f"PROVIDER_API_BASE=http://{mock}:8080/v1",
        "-e",
        f"REDIS_URL=redis://{redis}:6379/0",
        image,
    ]
    return redis_command, mock_command, gateway_command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=int, default=18)
    parser.add_argument("--image", default="petrosa-llm-gateway:load-test")
    args = parser.parse_args()
    return run(args.calls, args.image)


if __name__ == "__main__":  # pragma: no cover - process entrypoint
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    raise SystemExit(main())
