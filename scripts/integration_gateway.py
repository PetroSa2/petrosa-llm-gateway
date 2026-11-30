#!/usr/bin/env python3
"""Bounded end-to-end evidence through the real pinned LiteLLM proxy (petrosa-llm-gateway#21).

Topology (all local containers, no production, no real provider):
    redis  <-  gw-a, gw-b (the gateway image: LiteLLM v1.106.2 + gateway.hooks.SchedulingHook)
    mock provider (tests/mock_provider.py, programmable 429 / latency, timed event log)

Time is scaled by SCALE (0.1: the 60 s rate window runs in 6 s, the 30 s trading max age
in 3 s, CIO's 7 s per-call budget in 0.7 s) by mounting a scaled copy of
config/scheduling.yaml; the code path is the shipped one. One scenario (cio_7s_fallback)
uses the unscaled 7 s budget. The learned rate is seeded in Redis per scenario.

Every assertion goes through ``check(claim, ...)``; the run fails unless every claim in
REQUIRED_CLAIMS recorded at least one passing check and none failed, so deleting a
scenario's assertions fails the gate. ``--mutant`` mounts a mutated copy of gateway/ (or
config) and is expected to FAIL (exit 1); ``make``-level wrappers invert that.

Run: .venv/bin/python scripts/integration_gateway.py [--image IMG] [--evidence out.json]
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from redis import Redis

ROOT = Path(__file__).resolve().parents[1]
SEED = 21
SCALE = 0.1
PREFIX = "inv21"
PRIMARY_UP = "nvidia/nemotron-3.5-super-vl-120b-a12b"
FALLBACK_UP = "nvidia/nemotron-3.5-lightning-30b-a3b"
#: petrosa-cio cio/clients/llm_client.py LLM_CALL_TIMEOUT_MS default and
#: cio/apps/nurse/enforcer.py AUDIT_TIMEOUT_DEFAULT_MS (checked at cio cc99874).
CIO_CALL_BUDGET_S = 7.0
CIO_AUDIT_UMBRELLA_S = 60.0
#: The shipped cold-start 10 rpm, scaled with the window: 10 starts per scaled window.
PROD_RPM_SCALED = 10.0 / SCALE
PORTS = {"gw-a": 14101, "gw-b": 14102, "mock": 18080, "redis": 16379}

REQUIRED_CLAIMS = (
    "hook_invoked_on_real_proxy",
    "provider_429_single_attempt",
    "shared_cooldown_cross_replica",
    "cooldown_refusal_fast_no_provider_call",
    "aimd_halved_in_shared_state",
    "recovery_after_cooldown",
    "caller_deadline_refused_fast",
    "caller_deadline_bounds_queue_wait",
    "queue_max_age_expires_without_header",
    "cio_7s_budget_fallback_within_budget",
    "workload_rate_never_exceeded",
    "workload_trading_reserve_and_deadlines",
    "workload_ops_bounded_and_complete",
    "workload_no_provider_call_for_refusals",
)

MUTANTS = {
    # name: (description, kind, payload)
    "no_hook": ("callbacks line removed from litellm_config.yaml", "config", None),
    "no_redis": ("gateways run without REDIS_URL (per-replica state)", "env", None),
    "no_429": (
        "is_throttle() always False",
        "src",
        (
            "hooks.py",
            "    if exception is None:\n        return False\n    return (",
            "    if True:\n        return False\n    return (",
        ),
    ),
    "no_cooldown": (
        "throttled() always False",
        "src",
        (
            "adaptive_rate.py",
            "    return now < state.cooldown_until",
            "    return False",
        ),
    ),
    "no_deadline": (
        "deadline admission check removed",
        "src",
        (
            "scheduler.py",
            "            if estimated_start(config, ticket, queue, window, now) > deadline:",
            "            if False:",
        ),
    ),
}
MUTANT_SCENARIOS = {
    "no_hook": ["hook", "throttle"],
    "no_redis": ["throttle"],
    "no_429": ["throttle"],
    "no_cooldown": ["throttle"],
    "no_deadline": ["deadlines"],
}


class Evidence:
    def __init__(self) -> None:
        self.checks: list[dict] = []
        self.observations: list[dict] = []
        self.requests: list[dict] = []

    def check(self, claim: str, ok: bool, detail: str) -> bool:
        self.checks.append({"claim": claim, "ok": bool(ok), "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {claim}: {detail}", flush=True)
        return bool(ok)

    def observe(self, name: str, value) -> None:
        self.observations.append({"name": name, "value": value})
        print(f"  [OBS ] {name}: {value}", flush=True)

    def gate(self, required) -> list[str]:
        problems = []
        for claim in required:
            mine = [c for c in self.checks if c["claim"] == claim]
            if not mine:
                problems.append(f"{claim}: no assertion recorded")
            elif not all(c["ok"] for c in mine):
                problems.append(f"{claim}: failed")
        return problems


def sh(*args: str, check: bool = True) -> str:
    out = subprocess.run(args, capture_output=True, text=True)
    if check and out.returncode != 0:
        raise RuntimeError(f"{' '.join(args)}: {out.stderr.strip()[-400:]}")
    return out.stdout.strip()


# ---------------------------------------------------------------------------- HTTP


def call(port: int, method: str, path: str, body=None, headers=None, timeout=10.0):
    """(status, json-or-text, headers, seconds); status 0 on a client-side timeout."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    started = time.monotonic()
    try:
        data = json.dumps(body).encode() if body is not None else None
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        conn.request(method, path, body=data, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = raw.decode(errors="replace")
        return resp.status, parsed, dict(resp.getheaders()), time.monotonic() - started
    except TimeoutError:
        return 0, "client_timeout", {}, time.monotonic() - started
    finally:
        conn.close()  # a timed-out caller disconnects, as CIO's asyncio.wait_for does


def error_code(body) -> str | None:
    """The gateway's refusal code from a LiteLLM error body, if any."""
    text = json.dumps(body) if not isinstance(body, str) else body
    for code in (
        "account_throttled",
        "deadline_unmeetable",
        "queue_expired",
        "queue_full",
    ):
        if code in text:
            return code
    return None


# ---------------------------------------------------------------------------- stack


class Stack:
    def __init__(self, image: str, mutant: str | None) -> None:
        self.image = image
        self.mutant = mutant
        self.run_id = f"inv21-{os.getpid()}"
        self.tmp = Path(tempfile.mkdtemp(prefix="inv21-"))
        self.keys = {
            "master": f"sk-inv21-{random.SystemRandom().getrandbits(64):x}",
            "provider": f"prov-inv21-{random.SystemRandom().getrandbits(64):x}",
            "cio": f"cio-inv21-{random.SystemRandom().getrandbits(64):x}",
            "holmes": f"holmes-inv21-{random.SystemRandom().getrandbits(64):x}",
        }
        self.redis: Redis | None = None
        self.config = None

    def _write_files(self) -> list[str]:
        secrets = self.tmp / "secrets"
        (secrets / "callers").mkdir(parents=True)
        (secrets / "master-key").write_text(self.keys["master"])
        (secrets / "provider-api-key").write_text(self.keys["provider"])
        (secrets / "callers" / "cio").write_text(self.keys["cio"])
        (secrets / "callers" / "holmes").write_text(self.keys["holmes"])
        raw = yaml.safe_load((ROOT / "config/scheduling.yaml").read_text())
        for spec in raw["classes"].values():
            spec["max_age_s"] = spec["max_age_s"] * SCALE
        raw["window_s"] *= SCALE
        raw["rank_gap_s"] *= SCALE
        raw["poll_s"] = min(raw["poll_s"], 0.05)
        self.config = raw
        conf = self.tmp / "conf"
        conf.mkdir()
        (conf / "scheduling.yaml").write_text(yaml.safe_dump(raw))
        mounts = [
            "-v",
            f"{secrets}:/var/run/secrets/llm-gateway:ro",
            "-v",
            f"{conf}/scheduling.yaml:/etc/llm-gateway-test/scheduling.yaml:ro",
        ]
        if self.mutant and MUTANTS[self.mutant][1] == "config":
            text = (ROOT / "config/litellm_config.yaml").read_text()
            text = text.replace(
                "  callbacks: gateway.hooks.proxy_handler_instance\n", ""
            )
            (conf / "litellm_config.yaml").write_text(text)
            mounts += [
                "-v",
                f"{conf}/litellm_config.yaml:/etc/llm-gateway/litellm_config.yaml:ro",
            ]
        if self.mutant and MUTANTS[self.mutant][1] == "src":
            src = self.tmp / "gateway"
            shutil.copytree(ROOT / "gateway", src)
            name, old, new = MUTANTS[self.mutant][2]
            text = (src / name).read_text()
            assert old in text, f"mutation anchor missing in {name}"
            (src / name).write_text(text.replace(old, new, 1))
            mounts += ["-v", f"{src}:/opt/llm-gateway/gateway:ro"]
        os.chmod(self.tmp, 0o755)
        for path in self.tmp.rglob("*"):
            os.chmod(path, 0o755 if path.is_dir() else 0o644)
        return mounts

    def up(self) -> float:
        started = time.monotonic()
        mounts = self._write_files()
        net = self.run_id
        sh("docker", "network", "create", net)
        sh(
            "docker",
            "run",
            "-d",
            "--name",
            f"{net}-redis",
            "--network",
            net,
            "-p",
            f"127.0.0.1:{PORTS['redis']}:6379",
            "redis:7.4.1-alpine",
        )
        sh(
            "docker",
            "run",
            "-d",
            "--name",
            f"{net}-mock",
            "--network",
            net,
            "-p",
            f"127.0.0.1:{PORTS['mock']}:8080",
            "-v",
            f"{ROOT / 'tests'}:/mock:ro",
            "--entrypoint",
            "/app/.venv/bin/python",
            self.image,
            "/mock/mock_provider.py",
            "--port",
            "8080",
        )
        env = [
            "-e",
            f"PROVIDER_API_BASE=http://{net}-mock:8080/v1",
            "-e",
            "GATEWAY_SCHEDULING=/etc/llm-gateway-test/scheduling.yaml",
            "-e",
            f"GATEWAY_REDIS_PREFIX={PREFIX}",
            "-e",
            "GATEWAY_NATS_URL=",
        ]
        if self.mutant != "no_redis":
            env += ["-e", f"REDIS_URL=redis://{net}-redis:6379/0"]
        for name in ("gw-a", "gw-b"):
            sh(
                "docker",
                "run",
                "-d",
                "--name",
                f"{net}-{name}",
                "--network",
                net,
                "-p",
                f"127.0.0.1:{PORTS[name]}:4000",
                *mounts,
                *env,
                self.image,
            )
        self.redis = Redis(host="127.0.0.1", port=PORTS["redis"], decode_responses=True)
        deadline = time.monotonic() + 180
        pending = {"gw-a", "gw-b"}
        while pending and time.monotonic() < deadline:
            for name in list(pending):
                try:
                    status, *_ = call(
                        PORTS[name], "GET", "/health/liveliness", timeout=2
                    )
                    if status == 200:
                        pending.discard(name)
                except OSError:
                    pass
            time.sleep(0.5)
        if pending:
            raise RuntimeError(
                f"gateways not up: {pending}\n{self.logs('gw-a')[-2000:]}"
            )
        return time.monotonic() - started

    def logs(self, name: str) -> str:
        return (
            subprocess.run(
                ["docker", "logs", f"{self.run_id}-{name}"],
                capture_output=True,
                text=True,
            ).stdout
            + subprocess.run(
                ["docker", "logs", f"{self.run_id}-{name}"],
                capture_output=True,
                text=True,
            ).stderr
        )

    def down(self) -> None:
        for name in ("gw-a", "gw-b", "mock", "redis"):
            sh("docker", "rm", "-f", f"{self.run_id}-{name}", check=False)
        sh("docker", "network", "rm", self.run_id, check=False)
        shutil.rmtree(self.tmp, ignore_errors=True)

    # --- state helpers
    def reset(self, rpm: float, delay_s: float | None = None) -> None:
        """Fresh scheduler/rate state with a seeded learned rate, and a fresh mock."""
        assert self.redis is not None
        for key in self.redis.scan_iter(f"{PREFIX}:*"):
            self.redis.delete(key)
        state = {
            "rpm": rpm,
            "tpm": rpm * 2000.0,
            "cooldown_until": 0.0,
            "last_change_at": time.time(),
            "throttles": 0,
        }
        self.redis.set(f"{PREFIX}:rate", json.dumps(state), ex=3600)
        rules = {"*": {"delay_s": delay_s}} if delay_s else {}
        call(
            PORTS["mock"],
            "POST",
            "/_control",
            {"reset": True, "reset_events": True, "rules": rules},
        )

    def rate(self) -> dict:
        assert self.redis is not None
        raw = self.redis.get(f"{PREFIX}:rate")
        return json.loads(raw) if raw else {}

    def events(self) -> list[dict]:
        return call(PORTS["mock"], "GET", "/_events")[1]["events"]

    def mock_rules(self, rules: dict) -> None:
        call(PORTS["mock"], "POST", "/_control", {"reset": True, "rules": rules})

    def chat(
        self,
        gw: str,
        caller: str,
        tag: str,
        deadline_ms: int | None = None,
        timeout: float = 30.0,
        model: str | None = None,
    ):
        headers = {"Authorization": f"Bearer {self.keys[caller]}"}
        if deadline_ms is not None:
            headers["x-petrosa-deadline-ms"] = str(deadline_ms)
        model = model or ("petrosa-primary" if caller == "cio" else "petrosa-ops")
        body = {
            "model": model,
            "user": tag,
            "messages": [{"role": "user", "content": tag}],
        }
        return call(PORTS[gw], "POST", "/v1/chat/completions", body, headers, timeout)


# ---------------------------------------------------------------------------- scenarios


def scenario_hook(s: Stack, ev: Evidence) -> None:
    print("scenario hook: one request through the real proxy", flush=True)
    s.reset(rpm=60)
    status, body, _, secs = s.chat("gw-a", "cio", "hook-1")
    window = s.redis.zrange(f"{PREFIX}:window", 0, -1) if s.redis else []
    ev.check(
        "hook_invoked_on_real_proxy",
        status == 200 and len(window) == 1 and window[0].startswith("trading|"),
        f"status={status} redis window={window} ({secs:.2f}s)",
    )


def scenario_throttle(s: Stack, ev: Evidence) -> None:
    print("scenario throttle: 429 on gw-a -> cooldown on gw-b -> recovery", flush=True)
    s.reset(rpm=PROD_RPM_SCALED)
    s.mock_rules(
        {
            PRIMARY_UP: {
                "status": 429,
                "times": 1,
                "headers": {"retry-after": "2", "x-ratelimit-remaining-requests": "0"},
            }
        }
    )
    status, body, _, _ = s.chat("gw-a", "cio", "thr-1")
    events = s.events()
    ev.check(
        "provider_429_single_attempt",
        status == 429 and [e["model"] for e in events] == [PRIMARY_UP],
        f"gw-a status={status} provider calls={[(e['model'], e['status']) for e in events]}",
    )
    rate = s.rate()
    ev.check(
        "aimd_halved_in_shared_state",
        rate.get("rpm") == PROD_RPM_SCALED / 2 and rate.get("throttles") == 1,
        f"redis rate rpm={rate.get('rpm')} throttles={rate.get('throttles')} "
        f"cooldown_left={rate.get('cooldown_until', 0) - time.time():.2f}s",
    )
    before = len(s.events())
    status_b, body_b, hdr_b, secs_b = s.chat("gw-b", "cio", "thr-2")
    status_h, body_h, _, secs_h = s.chat("gw-b", "holmes", "thr-3")
    after = len(s.events())
    ev.check(
        "shared_cooldown_cross_replica",
        status_b == 503
        and error_code(body_b) == "account_throttled"
        and status_h == 503
        and error_code(body_h) == "account_throttled",
        f"gw-b cio={status_b}/{error_code(body_b)} holmes={status_h}/{error_code(body_h)} "
        f"retry-after={hdr_b.get('retry-after') or hdr_b.get('Retry-After')}",
    )
    ev.check(
        "cooldown_refusal_fast_no_provider_call",
        after == before and secs_b < 0.5 and secs_h < 0.5,
        f"provider calls during cooldown={after - before} latency={secs_b:.3f}s/{secs_h:.3f}s",
    )
    wait = rate.get("cooldown_until", time.time()) - time.time() + 0.15
    time.sleep(max(0.0, min(wait, 2.5)))
    status_r, _, _, secs_r = s.chat("gw-b", "cio", "thr-4")
    rate_after = s.rate()
    ev.check(
        "recovery_after_cooldown",
        status_r == 200
        and len(s.events()) == after + 1
        and rate_after.get("rpm") == PROD_RPM_SCALED / 2,
        f"after cooldown gw-b status={status_r} ({secs_r:.2f}s) provider calls +1, "
        f"rpm stays {rate_after.get('rpm')} (AIMD +1 needs a clean minute)",
    )


def scenario_deadlines(s: Stack, ev: Evidence) -> None:
    budget_ms = int(CIO_CALL_BUDGET_S * SCALE * 1000)  # 700 ms = CIO's 7 s, scaled
    max_age = s.config["classes"]["trading"]["max_age_s"]  # 3 s = 30 s, scaled
    window_s = s.config["window_s"]
    print(
        f"scenario deadlines: window={window_s}s trading max_age={max_age}s "
        f"cio budget={budget_ms}ms, rate {PROD_RPM_SCALED:.0f}rpm (=10/min x1/{SCALE})",
        flush=True,
    )
    s.reset(rpm=PROD_RPM_SCALED)  # 10 starts per scaled window, 0.6 s average spacing
    t0 = time.time()
    fills = [s.chat("gw-a", "cio", f"dl-fill-{i}")[0] for i in range(10)]
    # Empty queue: the 0.6 s spacing estimate fits the 0.7 s budget (as 6 s fits 7 s in
    # production), so the request queues and is dropped at the caller's own deadline.
    st1, b1, _, sec1 = s.chat("gw-b", "cio", "dl-header-empty", deadline_ms=budget_ms)
    ev.check(
        "caller_deadline_bounds_queue_wait",
        fills == [200] * 10
        and st1 == 503
        and error_code(b1) == "queue_expired"
        and budget_ms / 1000 - 0.05 <= sec1 < budget_ms / 1000 + 0.3,
        f"window full, queue empty: header {budget_ms}ms -> {st1}/{error_code(b1)} "
        f"after {sec1:.2f}s (dropped at the caller deadline, not at once)",
    )
    # What CIO sends today: no deadline header, its own 7 s client timeout.
    sent3 = time.time()
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(s.chat, "gw-b", "cio", "dl-noheader", None, budget_ms / 1000)
        time.sleep(0.15)
        # A ticket is now ahead: the estimate (1.2 s) exceeds the budget -> refused at once.
        st2, b2, _, sec2 = s.chat(
            "gw-a", "cio", "dl-header-behind", deadline_ms=budget_ms
        )
        st3, _, _, sec3 = fut.result()
    ev.check(
        "caller_deadline_refused_fast",
        st2 == 503
        and error_code(b2) == "deadline_unmeetable"
        and sec2 < 0.25
        and not [e for e in s.events() if e["user"] == "dl-header-behind"],
        f"one ticket ahead: header {budget_ms}ms -> {st2}/{error_code(b2)} in {sec2:.3f}s",
    )
    time.sleep(0.2)
    ev.observe(
        "no_header_ticket_outlives_caller",
        f"client gave up after {sec3:.2f}s (status {st3}); "
        f"{s.redis.hlen(PREFIX + ':queue')} ticket still queued 0.2s later",
    )
    time.sleep(max(0.0, sent3 + max_age + 0.4 - time.time()))
    queued = s.redis.hlen(f"{PREFIX}:queue")
    ev.check(
        "queue_max_age_expires_without_header",
        st3 == 0
        and queued == 0
        and not [e for e in s.events() if e["user"] == "dl-noheader"],
        f"no header: held until the {max_age}s max age, then dropped (queue={queued}, "
        f"no provider call)",
    )
    # Orphan: the slot frees after the caller left but before the max age.
    time.sleep(max(0.0, t0 + window_s - 1.5 - time.time()))
    sent = time.time()
    st5, _, _, sec5 = s.chat("gw-b", "cio", "dl-orphan", timeout=budget_ms / 1000)
    time.sleep(max(0.0, t0 + window_s + 1.0 - time.time()))
    orphan = [e for e in s.events() if e["user"] == "dl-orphan"]
    ev.observe(
        "orphan_provider_call_after_caller_timeout",
        {
            "caller_gave_up_s": round(sec5, 2),
            "client_status": st5,
            "provider_calls": len(orphan),
            "provider_start_after_send_s": round(orphan[0]["start"] - sent, 2)
            if orphan
            else None,
        },
    )


def scenario_queued_through_cooldown(s: Stack, ev: Evidence) -> None:
    print("scenario queued_through_cooldown: ticket queued before a 429", flush=True)
    s.reset(rpm=PROD_RPM_SCALED)  # 10/window, ops capped at 5
    t0 = time.time()
    fills = [s.chat("gw-a", "holmes", f"qc-fill-{i}")[0] for i in range(5)]
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(s.chat, "gw-b", "holmes", "qc-queued")
        time.sleep(max(0.0, t0 + 3.5 - time.time()))
        s.mock_rules(
            {PRIMARY_UP: {"status": 429, "times": 1, "headers": {"retry-after": "5"}}}
        )
        st429, *_ = s.chat("gw-a", "cio", "qc-429")
        cool_until = s.rate().get("cooldown_until", 0.0)
        st_q, _, _, _ = fut.result()
    ev_q = [e for e in s.events() if e["user"] == "qc-queued"]
    ev.observe(
        "queued_ticket_released_during_cooldown",
        {
            "fills": fills,
            "provider_429": st429,
            "queued_status": st_q,
            "queued_provider_start_before_cooldown_end_s": round(
                cool_until - ev_q[0]["start"], 2
            )
            if ev_q
            else None,
        },
    )


def scenario_cio_7s(s: Stack, ev: Evidence) -> None:
    print("scenario cio_7s_fallback: unscaled 7 s header, slow primary", flush=True)
    s.reset(rpm=60)
    s.mock_rules({PRIMARY_UP: {"delay_s": 8, "times": 1}})
    status, _, _, secs = s.chat(
        "gw-a", "cio", "c7", deadline_ms=int(CIO_CALL_BUDGET_S * 1000)
    )
    models = [e["model"] for e in s.events()]
    ev.check(
        "cio_7s_budget_fallback_within_budget",
        status == 200
        and secs < CIO_CALL_BUDGET_S
        and models == [PRIMARY_UP, FALLBACK_UP],
        f"7000ms header: status={status} in {secs:.2f}s, attempts={models} "
        f"(per-attempt timeout = budget/2)",
    )


def scenario_workload(s: Stack, ev: Evidence) -> None:
    rng = random.Random(SEED)
    rpm = PROD_RPM_SCALED  # 10 starts per scaled window; ops capped at 5 (reserved 0.5)
    per_window = rpm * s.config["window_s"] / 60
    ops_cap = per_window * (1 - s.config["reserved_share"])
    budget_ms = int(CIO_CALL_BUDGET_S * SCALE * 1000)
    s.reset(rpm=rpm, delay_s=0.2)
    plan = [("cio", f"w-cio-{i}") for i in range(6)] + [
        ("holmes", f"w-hol-{i}") for i in range(12)
    ]
    rng.shuffle(plan)
    offsets = sorted(rng.uniform(0, 1.5) for _ in plan)
    offsets = [round(o + 0.06 * i, 3) for i, o in enumerate(offsets)]  # >= 60 ms apart
    print(
        f"scenario workload: seed={SEED} {len(plan)} requests, rate {per_window:.0f}/"
        f"{s.config['window_s']}s, ops cap {ops_cap:.0f}",
        flush=True,
    )
    t0 = time.time() + 0.3

    def one(i):
        caller, tag = plan[i]
        gw = "gw-a" if rng_replica[i] else "gw-b"
        time.sleep(max(0.0, t0 + offsets[i] - time.time()))
        sent = time.time()
        status, body, _, secs = s.chat(
            gw, caller, tag, deadline_ms=budget_ms if caller == "cio" else None
        )
        return {
            "tag": tag,
            "caller": caller,
            "replica": gw,
            "sent": sent - t0,
            "status": status,
            "code": error_code(body),
            "secs": round(secs, 3),
        }

    rng_replica = [rng.random() < 0.5 for _ in plan]
    with ThreadPoolExecutor(max_workers=len(plan)) as pool:
        results = list(pool.map(one, range(len(plan))))
    events = s.events()
    by_tag = {e["user"]: e for e in events}
    for r in results:
        e = by_tag.get(r["tag"])
        r["provider_start"] = round(e["start"] - t0, 3) if e else None
        r["queue_wait"] = round(e["start"] - t0 - r["sent"], 3) if e else None
    ev.requests += results
    starts = sorted(e["start"] for e in events)
    margin = 0.5  # gateway start vs mock receive skew
    worst = max(
        (
            sum(1 for x in starts if t <= x < t + s.config["window_s"] - margin)
            for t in starts
        ),
        default=0,
    )
    ev.check(
        "workload_rate_never_exceeded",
        worst <= per_window and len(events) == sum(r["status"] == 200 for r in results),
        f"max starts in any {s.config['window_s'] - margin}s span={worst} <= {per_window:.0f}; "
        f"provider calls={len(events)}",
    )
    cio = [r for r in results if r["caller"] == "cio"]
    hol = [r for r in results if r["caller"] == "holmes"]
    first = starts[0] if starts else t0
    ops_first = [
        r
        for r in hol
        if r["provider_start"] is not None
        and r["provider_start"] + t0 < first + s.config["window_s"] - margin
    ]
    cio_ok = all(
        (r["status"] == 200 and r["queue_wait"] <= budget_ms / 1000)
        or (
            r["status"] == 503
            and r["code"] == "deadline_unmeetable"
            and r["secs"] < 0.25
        )
        or (
            r["status"] == 503
            and r["code"] == "queue_expired"
            and r["secs"] < budget_ms / 1000 + 0.3
        )
        for r in cio
    )
    ev.check(
        "workload_trading_reserve_and_deadlines",
        cio_ok
        and len(ops_first) <= ops_cap
        and sum(r["status"] == 200 for r in cio) >= 5,
        f"cio: {[(r['status'], r['code'], r['queue_wait']) for r in cio]}; "
        f"holmes in first window={len(ops_first)} <= {ops_cap:.0f}",
    )
    ops_age = s.config["classes"]["ops"]["max_age_s"]
    ev.check(
        "workload_ops_bounded_and_complete",
        all(r["status"] == 200 for r in hol)
        and max(r["queue_wait"] for r in hol) <= ops_age
        and any(r["queue_wait"] > 1.0 for r in hol),
        f"holmes all 200; waits={sorted(r['queue_wait'] for r in hol)} <= {ops_age}s; "
        f"some queued into the next window",
    )
    refused = {r["tag"] for r in results if r["status"] != 200}
    ev.check(
        "workload_no_provider_call_for_refusals",
        not refused & set(by_tag),
        f"refused={sorted(refused)}; none reached the provider",
    )
    ev.observe("workload_replicas", sorted({r["replica"] for r in results}))


SCENARIOS = {
    "hook": scenario_hook,
    "throttle": scenario_throttle,
    "deadlines": scenario_deadlines,
    "cio_7s": scenario_cio_7s,
    "workload": scenario_workload,
    "queued_through_cooldown": scenario_queued_through_cooldown,
}
CLAIMS_BY_SCENARIO = {
    "hook": ["hook_invoked_on_real_proxy"],
    "throttle": [
        "provider_429_single_attempt",
        "shared_cooldown_cross_replica",
        "cooldown_refusal_fast_no_provider_call",
        "aimd_halved_in_shared_state",
        "recovery_after_cooldown",
    ],
    "deadlines": [
        "caller_deadline_refused_fast",
        "caller_deadline_bounds_queue_wait",
        "queue_max_age_expires_without_header",
    ],
    "queued_through_cooldown": [],
    "cio_7s": ["cio_7s_budget_fallback_within_budget"],
    "workload": [
        "workload_rate_never_exceeded",
        "workload_trading_reserve_and_deadlines",
        "workload_ops_bounded_and_complete",
        "workload_no_provider_call_for_refusals",
    ],
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image", default=os.environ.get("IMAGE", "petrosa-llm-gateway:inv21")
    )
    parser.add_argument("--mutant", choices=sorted(MUTANTS))
    parser.add_argument("--evidence", default="")
    parser.add_argument("--max-runtime-s", type=float, default=150.0)
    args = parser.parse_args()
    names = MUTANT_SCENARIOS[args.mutant] if args.mutant else list(SCENARIOS)
    required = (
        [c for n in names for c in CLAIMS_BY_SCENARIO[n]]
        if args.mutant
        else REQUIRED_CLAIMS
    )
    ev = Evidence()
    stack = Stack(args.image, args.mutant)
    t_start = time.monotonic()
    try:
        boot = stack.up()
        print(f"stack up in {boot:.1f}s (mutant={args.mutant})", flush=True)
        t_scen = time.monotonic()
        for name in names:
            SCENARIOS[name](stack, ev)
        scen_s = time.monotonic() - t_scen
    finally:
        stack.down()
    total = time.monotonic() - t_start
    problems = ev.gate(required)
    if total > args.max_runtime_s:
        problems.append(f"runtime {total:.1f}s over the {args.max_runtime_s}s cap")
    result = {
        "seed": SEED,
        "scale": SCALE,
        "mutant": args.mutant,
        "boot_s": round(boot, 1),
        "scenarios_s": round(scen_s, 1),
        "total_s": round(total, 1),
        "checks": ev.checks,
        "observations": ev.observations,
        "requests": ev.requests,
        "problems": problems,
    }
    if args.evidence:
        Path(args.evidence).write_text(json.dumps(result, indent=2))
    print(
        f"runtime: boot {boot:.1f}s, scenarios {scen_s:.1f}s, total {total:.1f}s; seed {SEED}"
    )
    if problems:
        print("GATE FAIL:\n  " + "\n  ".join(problems))
        return 1
    print(f"GATE PASS: {len(required)} claims, {len(ev.checks)} assertions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
