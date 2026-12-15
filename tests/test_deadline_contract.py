"""Queue deadlines versus caller deadlines on the SHIPPED config (petrosa-llm-gateway#21).

Hook-faithful adapter evidence: ``GatewayPolicy`` (the code behind ``SchedulingHook``) with
config/scheduling.yaml as shipped, two replicas on one fake Redis, and virtual time (no
wall-clock waits, fixed seed). It proves the policy decisions at production numbers; it
does not prove LiteLLM wiring, which scripts/integration_gateway.py covers on the real proxy.

Caller numbers (petrosa-cio at cc99874): ``LLM_CALL_TIMEOUT_MS`` default 7000 per call
(cio/clients/llm_client.py), audit umbrella ``AUDIT_TIMEOUT_DEFAULT_MS`` 60000 over
``SEQUENTIAL_LLM_STAGES`` = 2 (cio/apps/nurse/enforcer.py, cio/core/orchestrator.py).
CIO does not send ``x-petrosa-deadline-ms`` today.
"""

from __future__ import annotations

import asyncio
import random
from pathlib import Path

import fakeredis
import pytest
import yaml

from gateway import hooks
from gateway.adaptive_rate import InMemoryRateStore, RedisRateStore
from gateway.attempts import attempt_timeout
from gateway.redis_store import RedisStore
from gateway.scheduler import (
    InMemoryStore,
    Scheduler,
    SchedulingConfig,
    SchedulingRefused,
    Started,
)
from tests.test_hooks import FALLBACKS, TRADING, RateLimitError
from tests.test_scheduler import VirtualTime

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = yaml.safe_load((ROOT / "config/scheduling.yaml").read_text())
CIO_CALL_BUDGET_S = 7.0
CIO_AUDIT_UMBRELLA_S = 60.0
CIO_SEQUENTIAL_STAGES = 2
OPS = {"caller": "holmes", "priority_class": "ops"}
SEED = 21


def shipped_policy():
    config = SchedulingConfig.from_mapping(SHIPPED)
    vt = VirtualTime()
    rates = InMemoryRateStore()

    async def learned():
        return (await rates.load()).rpm

    store = InMemoryStore()

    async def cooldown_until():
        return (await rates.load()).cooldown_until

    scheduler = Scheduler(config, store, vt.clock, vt.sleep, learned, cooldown_until)
    return hooks.GatewayPolicy(scheduler, rates, vt.clock, FALLBACKS), vt, store


def test_the_deadlines_nest_at_production_numbers():
    trading = SHIPPED["classes"]["trading"]["max_age_s"]
    assert trading == 30
    # The caller gives up first, its audit umbrella last.
    assert CIO_CALL_BUDGET_S < trading < CIO_AUDIT_UMBRELLA_S
    # With the header, the gateway splits the caller budget over primary + fallback,
    # so its attempts can never outlast the caller.
    per_attempt = attempt_timeout(
        CIO_CALL_BUDGET_S, 1 + len(FALLBACKS["petrosa-primary"])
    )
    assert per_attempt == 3.5 and per_attempt * 2 <= CIO_CALL_BUDGET_S
    assert CIO_CALL_BUDGET_S * 2 * CIO_SEQUENTIAL_STAGES < CIO_AUDIT_UMBRELLA_S


async def _outcome(policy, vt, auth, headers, limit_s=120.0):
    """Run one on_request under virtual time: (virtual seconds, 'started' or refusal code)."""
    outcome: list[tuple[float, str]] = []

    async def go():
        try:
            await policy.on_request(auth, headers, {"model": "petrosa-primary"})
            outcome.append((vt.now, "started"))
        except SchedulingRefused as refused:
            outcome.append((vt.now, refused.code))

    task = asyncio.create_task(go())
    await vt.run_until(lambda: bool(outcome), limit_s=limit_s)
    await asyncio.wait_for(task, 5.0)
    return outcome[0]


HEADER_7S = {"x-petrosa-deadline-ms": str(int(CIO_CALL_BUDGET_S * 1000))}


@pytest.mark.asyncio
async def test_a_7s_header_on_a_full_window_waits_for_the_real_slot_time():
    """The estimate reads the window: the oldest start leaves at t=5, inside the 7 s
    budget, so the request is admitted and starts when that slot frees."""
    policy, vt, store = shipped_policy()
    store.window.extend(Started(f"pre-{i}", "trading", -55.0) for i in range(10))
    at, out = await _outcome(policy, vt, TRADING, HEADER_7S)
    assert out == "started" and 5.0 <= at <= 7.0


@pytest.mark.asyncio
async def test_a_7s_header_is_refused_at_once_when_no_slot_frees_in_time():
    """The oldest start leaves at t=15, past the 7 s budget: refused at once."""
    policy, vt, store = shipped_policy()
    store.window.extend(Started(f"pre-{i}", "trading", -45.0) for i in range(10))
    assert await _outcome(policy, vt, TRADING, HEADER_7S) == (
        0.0,
        "deadline_unmeetable",
    )


@pytest.mark.asyncio
async def test_a_7s_header_behind_a_queued_ticket_is_refused_at_once():
    policy, vt, store = shipped_policy()
    store.window.extend(Started(f"pre-{i}", "trading", -45.0) for i in range(10))
    ahead = asyncio.create_task(
        policy.on_request(TRADING, None, {"model": "petrosa-primary"})
    )
    await vt.settle()
    assert await _outcome(policy, vt, TRADING, HEADER_7S) == (
        0.0,
        "deadline_unmeetable",
    )
    await vt.run_until(ahead.done, limit_s=60.0)
    await asyncio.wait_for(ahead, 5.0)


@pytest.mark.asyncio
async def test_without_a_header_a_cio_request_starts_after_cio_gave_up():
    """What CIO sends today (no header): the gateway starts the provider call at t=15, 8 s
    after CIO's own 7 s timeout cancelled the caller. The slot is spent for nobody."""
    policy, vt, store = shipped_policy()
    store.window.extend(Started(f"pre-{i}", "trading", -45.0) for i in range(10))
    at, out = await _outcome(policy, vt, TRADING, None)
    assert (at, out) == (15.0, "started") and at > CIO_CALL_BUDGET_S


@pytest.mark.asyncio
async def test_without_a_header_the_queue_max_age_is_the_only_bound():
    policy, vt, store = shipped_policy()
    store.window.extend(Started(f"pre-{i}", "trading", 0.0) for i in range(10))
    assert await _outcome(policy, vt, TRADING, None) == (30.0, "queue_expired")


_WORKLOAD: dict = {}


async def run_workload():
    """The seeded workload, run once per session (plain data; ~10 s of CPU)."""
    if "result" not in _WORKLOAD:
        _WORKLOAD["result"] = await _run_workload()
    return _WORKLOAD["result"]


async def _run_workload():
    """Two replicas, one Redis, shipped config: a 180 s holmes burst (12/min) beside CIO's
    two sequential 7 s-budget stages every 30 s; one provider 429 (retry-after 20) at t~40."""
    config = SchedulingConfig.from_mapping(SHIPPED)
    vt = VirtualTime()
    server = fakeredis.FakeServer()
    replicas = []
    for _ in range(2):
        rates = RedisRateStore(
            fakeredis.FakeAsyncRedis(server=server), "gw:rate", clock=vt.clock
        )

        async def learned(rates=rates):
            return (await rates.load()).rpm

        store = RedisStore(fakeredis.FakeAsyncRedis(server=server), "gw", 5.0)

        async def cooldown_until(rates=rates):
            return (await rates.load()).cooldown_until

        scheduler = Scheduler(
            config, store, vt.clock, vt.sleep, learned, cooldown_until
        )
        replicas.append(hooks.GatewayPolicy(scheduler, rates, vt.clock, FALLBACKS))

    rng = random.Random(SEED)
    records: list[dict] = []
    throttle = {"armed": True, "at": None}

    async def request(name, auth, budget_s, arrive, replica):
        await vt.sleep(arrive)
        policy = replicas[replica]
        headers = (
            {"x-petrosa-deadline-ms": str(int(budget_s * 1000))} if budget_s else None
        )
        sent = vt.now
        try:
            await policy.on_request(auth, headers, {"model": "petrosa-primary"})
        except SchedulingRefused as refused:
            records.append(
                {"name": name, "sent": sent, "at": vt.now, "out": refused.code}
            )
            return
        records.append({"name": name, "sent": sent, "at": vt.now, "out": "started"})
        await vt.sleep(2.0)  # provider latency
        if throttle["armed"] and vt.now >= 40.0:
            throttle.update(armed=False, at=vt.now)
            await policy.on_failure(RateLimitError({"retry-after": "20"}))
        else:
            await policy.on_success()

    tasks = []
    for i in range(36):  # holmes: every 5 s +- 1 s for 180 s, alternating replicas
        arrive = max(0.0, i * 5.0 + rng.uniform(-1.0, 1.0))
        tasks.append(request(f"holmes-{i}", OPS, None, arrive, i % 2))
    for j in range(6):  # CIO: two sequential stages every 30 s, 7 s budget each
        arrive = j * 30.0 + rng.uniform(0.0, 3.0)
        tasks.append(request(f"cio-{j}a", TRADING, CIO_CALL_BUDGET_S, arrive, j % 2))
        tasks.append(
            request(f"cio-{j}b", TRADING, CIO_CALL_BUDGET_S, arrive + 3.5, 1 - j % 2)
        )
    running = [asyncio.create_task(t) for t in tasks]
    await vt.run_until(lambda: all(t.done() for t in running), limit_s=900.0)
    await asyncio.wait_for(asyncio.gather(*running), 5.0)
    return records, throttle, {"state": await replicas[1].rates.load()}


@pytest.mark.asyncio
async def test_seeded_cio_holmes_workload_with_429_cooldown_and_recovery():
    records, throttle, replicas = await run_workload()

    started = sorted(r["at"] for r in records if r["out"] == "started")
    # Rate: never more than the cold-start 10 per 60 s window, across both replicas.
    assert max(sum(1 for s in started if t <= s < t + 60.0) for t in started) <= 10
    # 429 -> shared cool-down: no start inside it, every request in it refused at once.
    t429 = throttle["at"]
    assert t429 is not None
    cool_end = t429 + 20.0
    in_cool = [r for r in records if t429 <= r["sent"] < cool_end]
    assert in_cool
    assert all(
        r["out"] == "account_throttled" and r["at"] == r["sent"] for r in in_cool
    )
    assert {int(r["name"].split("-")[1].rstrip("ab")) % 2 for r in in_cool} == {0, 1}
    # Recovery: starts resume after the cool-down at the halved, shared rate.
    assert [s for s in started if s >= cool_end]
    state = replicas["state"]
    assert state.rpm == 6.0 and state.throttles == 1
    # CIO: started within its 7 s budget, or refused at once (never queued past it).
    for r in (r for r in records if r["name"].startswith("cio")):
        if r["out"] == "started":
            assert r["at"] - r["sent"] <= CIO_CALL_BUDGET_S
        else:
            # Refused at once, or (empty queue, 6 s average spacing < 7 s) dropped at
            # the caller's own deadline: never held past it.
            assert r["out"] in {
                "deadline_unmeetable",
                "account_throttled",
                "queue_expired",
            }
            assert r["at"] - r["sent"] <= CIO_CALL_BUDGET_S
            if r["out"] != "queue_expired":
                assert r["at"] == r["sent"]
    # Holmes: bounded by its 300 s max age; only the cool-down or the age refuses it.
    for r in (r for r in records if r["name"].startswith("holmes")):
        assert r["at"] - r["sent"] <= SHIPPED["classes"]["ops"]["max_age_s"]
        assert r["out"] in {"started", "account_throttled", "queue_expired"}
    counts: dict[str, int] = {}
    for r in records:
        key = f"{r['name'].split('-')[0]}:{r['out']}"
        counts[key] = counts.get(key, 0) + 1
    print(f"seed={SEED} t429={t429} counts={dict(sorted(counts.items()))}")


@pytest.mark.asyncio
async def test_no_provider_start_during_the_cooldown():
    records, throttle, _ = await run_workload()
    t429 = throttle["at"]
    started = [r for r in records if r["out"] == "started"]
    assert not [r for r in started if t429 <= r["at"] < t429 + 20.0]
