"""Replay a Holmes burst alongside CIO traffic through the real LiteLLM proxy.

The run is time-compressed (``TIME_SCALE``): the gateway's rate window is 6 s instead of 60 s,
its learned rate is seeded 10x higher so the per-window budget stays 10 calls, and the mock
provider enforces a ceiling below that budget. The replay then checks, from the gateway's own
metrics and the callers' responses, that CIO queue wait stays inside its budget while Holmes
is queued behind it, and that provider 429s stop once the adaptive rate has settled.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TIME_SCALE = 0.1
WINDOW_S = 60.0 * TIME_SCALE
#: Measured 2026-11-05: Holmes sends 11-12 calls a minute in a burst.
HOLMES_INTERVAL_S = 60.0 / 12.0 * TIME_SCALE
CIO_INTERVAL_S = 30.0 * TIME_SCALE
#: The gateway starts at 10 calls per window; the mock provider takes only 6 in 80% of a
#: window, so one halving (5 per window) settles it with margin for start-to-arrival skew.
SEED_RPM = 10.0 * 60.0 / WINDOW_S
CEILING = {"limit": 6, "window_s": 0.8 * WINDOW_S, "retry_after": 1}
#: The AIMD settles inside the warm-up; every request that arrives after it must succeed.
WARMUP_S = 2 * WINDOW_S
SETTLED_S = 4 * WINDOW_S
#: Stage budget for CIO queue wait (bucket upper bound of the gateway's own histogram).
CIO_WAIT_BUDGET_S = 5.0
MIN_SAMPLES = 10
CIO_DEADLINE_S = 7.0
METRICS_URL = "http://localhost:19090/metrics"
BASE_URL = "http://localhost:14001"
MOCK_URL = "http://localhost:18080"


@dataclass
class Replay:
    """What the replay observed."""

    cio_waits: list[tuple[float, int]] = field(default_factory=list)  # (le, cumulative)
    holmes_waits: list[tuple[float, int]] = field(default_factory=list)
    settled_statuses: list[int] = field(default_factory=list)
    ok_responses: int = 0
    provider_calls: int = 0
    throttles: int = 0
    rpm_end: float = SEED_RPM


def request(
    base: str, key: str, body: dict, deadline: float | None = CIO_DEADLINE_S
) -> tuple[int, float]:
    started = time.monotonic()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    if deadline is not None:
        headers["x-petrosa-deadline-ms"] = str(int(deadline * 1000))
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as response:  # noqa: S310 - local harness
            return response.status, time.monotonic() - started
    except urllib.error.HTTPError as error:
        return error.code, time.monotonic() - started
    except (OSError, http.client.HTTPException):
        return 0, time.monotonic() - started  # connection lost: never a success


def histogram(text: str, name: str, caller: str) -> list[tuple[float, int]]:
    """Cumulative (le, count) buckets of ``name`` for admitted requests of ``caller``."""
    buckets = []
    for line in text.splitlines():
        match = re.fullmatch(rf"{name}_bucket\{{(.*)\}} ([0-9.e+]+)", line)
        if not match:
            continue
        labels = dict(re.findall(r'(\w+)="([^"]*)"', match.group(1)))
        if labels["caller"] == caller and labels["outcome"] == "started":
            buckets.append((float(labels["le"]), int(float(match.group(2)))))
    return sorted(buckets)


def metric(text: str, name: str) -> float:
    """The sum of every series of ``name`` (0 when there is none)."""
    return sum(
        float(m.group(1))
        for m in re.finditer(rf"^{name}(?:\{{[^}}]*\}})? ([0-9.e+-]+)$", text, re.M)
    )


def p95(buckets: list[tuple[float, int]]) -> float:
    """Upper bound of the bucket holding the 95th percentile; inf when there is no data."""
    total = buckets[-1][1] if buckets else 0
    if not total:
        return math.inf
    return next(le for le, count in buckets if count >= 0.95 * total)


def run_gate(replay: Replay) -> list[str]:
    """Every failure of the acceptance bar; an empty list is a pass."""
    failures = []
    cio_n = replay.cio_waits[-1][1] if replay.cio_waits else 0
    holmes_n = replay.holmes_waits[-1][1] if replay.holmes_waits else 0
    if cio_n < MIN_SAMPLES or holmes_n < MIN_SAMPLES:
        failures.append(f"too few admitted calls: cio={cio_n} holmes={holmes_n}")
    cio_p95 = p95(replay.cio_waits)
    if cio_p95 > CIO_WAIT_BUDGET_S:
        failures.append(f"cio p95 queue wait {cio_p95}s > {CIO_WAIT_BUDGET_S}s")
    if not p95(replay.holmes_waits) > cio_p95:
        failures.append("holmes was not queued behind cio")
    if replay.throttles < 1 or replay.rpm_end >= SEED_RPM:
        failures.append("the provider ceiling never throttled the gateway rate")
    if not replay.settled_statuses or any(s != 200 for s in replay.settled_statuses):
        failures.append(
            f"requests after settling: {sorted(set(replay.settled_statuses))}"
        )
    if replay.provider_calls < replay.ok_responses + replay.throttles:
        failures.append("calls did not reach the provider through the proxy")
    return failures


def scheduling_yaml(directory: Path) -> Path:
    """The shipped scheduling config with the time-compressed rate window."""
    config = yaml.safe_load((ROOT / "config/scheduling.yaml").read_text())
    config["window_s"] = WINDOW_S
    path = directory / "scheduling.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def build_commands(
    network: str, names: dict[str, str], image: str, secrets: Path, config_dir: Path
) -> tuple[list[str], list[str], list[str]]:
    """Redis, mock provider and gateway commands (the gateway runs the real image)."""
    run = ["docker", "run", "-d", "--network", network]
    redis_command = [*run, "--name", names["redis"], "redis:7-alpine"]
    mock_command = [
        *run,
        "--name",
        names["mock"],
        "-p",
        "127.0.0.1:18080:8080",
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
        *run,
        "--name",
        names["gateway"],
        "-p",
        "127.0.0.1:14001:4000",
        "-p",
        "127.0.0.1:19090:9090",
        "-v",
        f"{secrets}:/var/run/secrets/llm-gateway:ro",
        "-v",
        f"{config_dir}:/etc/llm-load:ro",
        "-e",
        "GATEWAY_SCHEDULING=/etc/llm-load/scheduling.yaml",
        "-e",
        f"PROVIDER_API_BASE=http://{names['mock']}:8080/v1",
        "-e",
        f"REDIS_URL=redis://{names['redis']}:6379/0",
        image,
    ]
    return redis_command, mock_command, gateway_command


def drive(base: str, duration_s: float, keys: dict[str, str]) -> tuple[list[int], int]:
    """Send CIO and Holmes traffic for ``duration_s``; return settled statuses and 200s."""
    body = {
        "model": "petrosa-primary",
        "messages": [{"role": "user", "content": "load"}],
    }
    start = time.monotonic()
    lock = threading.Lock()
    settled: list[int] = []
    oks = [0]
    threads: list[threading.Thread] = []

    def one(caller: str, arrived: float) -> None:
        deadline = CIO_DEADLINE_S if caller == "cio" else None
        status, _ = request(base, keys[caller], body, deadline)
        with lock:
            oks[0] += status == 200
            if arrived >= WARMUP_S:
                settled.append(status)

    def source(caller: str, interval: float) -> None:
        index = 0
        while (arrived := index * interval) < duration_s:
            time.sleep(max(0.0, start + arrived - time.monotonic()))
            thread = threading.Thread(target=one, args=(caller, arrived), daemon=True)
            thread.start()
            if caller == "cio":
                threads.append(thread)
            index += 1

    sources = [
        threading.Thread(target=source, args=("cio", CIO_INTERVAL_S)),
        threading.Thread(target=source, args=("holmes", HOLMES_INTERVAL_S)),
    ]
    for thread in sources:
        thread.start()
    for thread in sources:
        thread.join()
    for thread in threads:  # CIO calls finish; queued Holmes calls are abandoned
        thread.join(timeout=CIO_DEADLINE_S + 2)
    return settled, oks[0]


def post_json(url: str, payload: dict) -> None:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    urllib.request.urlopen(req, timeout=5).read()  # noqa: S310 - local harness


def wait_for(url: str, tries: int) -> bool:
    for _ in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=1):  # noqa: S310 - local harness
                return True
        except (OSError, urllib.error.URLError, TimeoutError):
            time.sleep(1)
    return False


def run(duration_s: float, image: str) -> int:
    with tempfile.TemporaryDirectory(prefix="llm-gateway-load-") as directory:
        secrets = Path(directory) / "secrets"
        (secrets / "callers").mkdir(parents=True)
        config_dir = Path(directory) / "config"
        config_dir.mkdir()
        keys = {"cio": "load-test-cio", "holmes": "load-test-holmes"}
        (secrets / "provider-api-key").write_text("load-test-provider")
        (secrets / "master-key").write_text("load-test-master")
        for caller, key in keys.items():
            (secrets / "callers" / caller).write_text(key)
        scheduling_yaml(config_dir)
        for path in (secrets, config_dir, *secrets.rglob("*"), *config_dir.glob("*")):
            path.chmod(0o755 if path.is_dir() else 0o644)

        network = f"gwload-{time.time_ns()}"
        names = {n: f"{network}-{n}" for n in ("gateway", "mock", "redis")}
        redis_cmd, mock_cmd, gateway_cmd = build_commands(
            network, names, image, secrets, config_dir
        )
        subprocess.run(
            ["docker", "network", "create", network],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        try:
            subprocess.run(redis_cmd, check=True, stdout=subprocess.DEVNULL)
            subprocess.run(mock_cmd, check=True, stdout=subprocess.DEVNULL)
            # The shipped cold-start rate is per real minute; seed the compressed equivalent.
            seed = json.dumps({"rpm": SEED_RPM, "tpm": SEED_RPM * 2000.0})
            for _ in range(30):
                done = subprocess.run(
                    ["docker", "exec", names["redis"], "redis-cli", "SET"]
                    + ["llm-gateway:rate", seed],
                    check=False,
                    capture_output=True,
                )
                if done.returncode == 0:
                    break
                time.sleep(0.5)
            subprocess.run(gateway_cmd, check=True, stdout=subprocess.DEVNULL)
            if not wait_for(f"{BASE_URL}/health/liveliness", 90):
                logs = subprocess.run(
                    ["docker", "logs", names["gateway"]],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                raise RuntimeError(
                    f"gateway did not become ready:\n{logs.stdout[-4000:]}{logs.stderr[-4000:]}"
                )
            if not wait_for(f"{MOCK_URL}/_seen", 30):
                raise RuntimeError("mock provider did not become ready")

            post_json(
                f"{MOCK_URL}/_control",
                {
                    "reset": True,
                    "ceiling": CEILING,
                    "rules": {"*": {"delay_s": 0.05}},
                },
            )
            settled, oks = drive(BASE_URL, duration_s, keys)
            with urllib.request.urlopen(f"{MOCK_URL}/_seen", timeout=5) as response:  # noqa: S310
                seen = json.load(response)
            with urllib.request.urlopen(METRICS_URL, timeout=5) as response:  # noqa: S310
                text = response.read().decode()
            wait = "llm_gateway_wait_seconds"
            replay = Replay(
                cio_waits=histogram(text, wait, "cio"),
                holmes_waits=histogram(text, wait, "holmes"),
                settled_statuses=settled,
                ok_responses=oks,
                provider_calls=sum(seen["calls"].values()),
                throttles=int(metric(text, "llm_gateway_provider_throttles_total")),
                rpm_end=metric(text, "llm_gateway_rate_rpm"),
            )
            failures = run_gate(replay)
            print(
                f"load-test cio_p95_wait_s={p95(replay.cio_waits)} "
                f"holmes_p95_wait_s={p95(replay.holmes_waits)} "
                f"provider_calls={replay.provider_calls} provider_429s={replay.throttles} "
                f"rpm={SEED_RPM:g}->{replay.rpm_end:g} settled_requests={len(settled)} "
                f"settled_non_200={sum(s != 200 for s in settled)}"
            )
            for failure in failures:
                print(f"load-test FAIL: {failure}", file=sys.stderr)
            return int(bool(failures))
        finally:
            for name in names.values():
                subprocess.run(
                    ["docker", "rm", "-f", name],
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=WARMUP_S + SETTLED_S)
    parser.add_argument("--image", default="petrosa-llm-gateway:load-test")
    args = parser.parse_args()
    return run(args.duration, args.image)


if __name__ == "__main__":  # pragma: no cover - process entrypoint
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    raise SystemExit(main())
