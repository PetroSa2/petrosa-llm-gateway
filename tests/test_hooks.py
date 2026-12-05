"""The hooks' admission and rate logic (petrosa-llm-gateway#2 and #3), without LiteLLM."""

from __future__ import annotations

import asyncio
import logging

import fakeredis
import pytest
from prometheus_client import CollectorRegistry

from gateway import hooks
from gateway.adaptive_rate import (
    COLD_START_RPM,
    InMemoryRateStore,
    RateState,
    RedisRateStore,
)
from gateway.attempts import DEADLINE_AT_KEY
from gateway.metrics import GatewayMetrics
from gateway.redis_store import RedisStore
from gateway.scheduler import (
    InMemoryStore,
    Scheduler,
    SchedulingConfig,
    SchedulingRefused,
)
from tests.test_scheduler import RAW, VirtualTime, fill_window


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"x-petrosa-deadline-ms": "2500"}, 2.5),
        ({"X-Petrosa-Deadline-Ms": 800}, 0.8),
        ({"x-petrosa-deadline-ms": "0"}, None),
        ({"x-petrosa-deadline-ms": "-5"}, None),
        ({"x-petrosa-deadline-ms": "soon"}, None),
        ({}, None),
        (None, None),
    ],
)
def test_budget_from_headers(headers, expected):
    assert hooks.budget_from_headers(headers) == expected


def test_request_class_comes_from_the_auth_metadata():
    config = SchedulingConfig.from_mapping(RAW)

    assert hooks.request_class({"priority_class": "trading"}, config) == "trading"
    assert hooks.request_class({"priority_class": "nope"}, config) == "batch"
    assert hooks.request_class(None, config) == "batch"


@pytest.mark.asyncio
async def test_admit_request_uses_class_and_deadline():
    config = SchedulingConfig.from_mapping({**RAW, "rate_per_window": 1})
    vt = VirtualTime()
    scheduler = Scheduler(config, InMemoryStore(), vt.clock, vt.sleep)

    ticket = await hooks.admit_request(
        scheduler, {"caller": "cio", "priority_class": "trading"}, None
    )
    assert ticket.cls == "trading"

    with pytest.raises(SchedulingRefused) as refused:
        await hooks.admit_request(
            scheduler,
            {"caller": "cio", "priority_class": "trading"},
            {"x-petrosa-deadline-ms": "100"},
        )
    assert refused.value.code == "deadline_unmeetable"


def _config_file(tmp_path):
    path = tmp_path / "scheduling.yaml"
    path.write_text(
        "classes:\n"
        "  trading: {rank: 0, max_queue: 5, max_age_s: 30}\n"
        "  batch: {rank: 1, max_queue: 5, max_age_s: 60}\n"
        "callers: {cio: trading}\n"
        "rate_per_window: 10\nwindow_s: 60\nreserved_class: trading\n"
        "reserved_share: 0.5\nrank_gap_s: 60\npoll_s: 0.25\n"
    )
    return str(path)


def test_build_scheduler_is_local_without_redis(tmp_path):
    scheduler = hooks.build_scheduler({"GATEWAY_SCHEDULING": _config_file(tmp_path)})

    assert isinstance(scheduler.store, InMemoryStore)
    assert scheduler.config.rate_per_window == 10


@pytest.mark.asyncio
async def test_build_scheduler_uses_rate_store_for_cooldown(tmp_path):
    rates = InMemoryRateStore(RateState(cooldown_until=42.0))
    scheduler = hooks.build_scheduler(
        {"GATEWAY_SCHEDULING": _config_file(tmp_path)}, rates
    )

    assert await scheduler.cooldown() == 42.0


def test_build_scheduler_shares_state_in_redis_when_configured(tmp_path):
    scheduler = hooks.build_scheduler(
        {
            "GATEWAY_SCHEDULING": _config_file(tmp_path),
            "REDIS_URL": "redis://redis.invalid:6379/0",
            "GATEWAY_REDIS_PREFIX": "gw",
        }
    )

    assert isinstance(scheduler.store, RedisStore)
    assert scheduler.store.queue_key == "gw:queue"
    assert scheduler.store.stale_after_s == hooks.STALE_AFTER_POLLS * 0.25


def test_the_shipped_config_loads():
    scheduler = hooks.build_scheduler({"GATEWAY_SCHEDULING": "config/scheduling.yaml"})

    assert set(scheduler.config.classes) == {"trading", "ops", "batch"}
    assert scheduler.config.reserved_class == "trading"


# --- gw#3: attempts, account throttling and the learned rate --------------------------

FALLBACKS = {"petrosa-primary": ["petrosa-fallback"]}
TRADING = {"caller": "cio", "priority_class": "trading"}


class RateLimitError(Exception):
    """Stands in for litellm.RateLimitError: the name and status LiteLLM gives a 429."""

    status_code = 429

    def __init__(self, headers=None):
        super().__init__("429")
        self.litellm_response_headers = headers or {}


def policy(rates=None, raw=None):
    config = SchedulingConfig.from_mapping(raw or RAW)
    vt = VirtualTime()
    rates = rates or InMemoryRateStore()

    async def learned():
        return (await rates.load()).rpm

    store = InMemoryStore()

    async def cooldown_until():
        return (await rates.load()).cooldown_until

    scheduler = Scheduler(config, store, vt.clock, vt.sleep, learned, cooldown_until)
    return hooks.GatewayPolicy(scheduler, rates, vt.clock, FALLBACKS), vt, store


def _previous(*types):
    return [{"model_group": "petrosa-primary", "exception_type": t} for t in types]


@pytest.mark.asyncio
async def test_a_request_gets_its_class_deadline_and_a_timeout_that_leaves_room_to_fall_back():
    gateway, vt, store = policy()
    vt.now = 100.0
    data = {"model": "petrosa-primary"}

    await gateway.on_request(TRADING, {"x-petrosa-deadline-ms": "8000"}, data)

    assert data["metadata"][hooks.CLASS_KEY] == "trading"
    assert data["metadata"][DEADLINE_AT_KEY] == 108.0
    assert data["timeout"] == 4.0  # half the budget: the primary, then the fallback
    assert len(store.window) == 1

    plain = {"model": "petrosa-ops"}
    await gateway.on_request(TRADING, None, plain)
    assert "timeout" not in plain and DEADLINE_AT_KEY not in plain["metadata"]


@pytest.mark.asyncio
async def test_every_later_attempt_takes_its_own_slot():
    gateway, vt, store = policy()
    metadata = {
        "model_group": "petrosa-primary",
        "petrosa_class": "trading",
        "petrosa_caller": "cio",
        "previous_models": _previous("Timeout"),
    }

    await gateway.on_attempt(metadata)  # the first attempt: already admitted
    assert len(store.window) == 1

    await gateway.on_attempt({**metadata, "previous_models": _previous("Timeout")})
    assert len(store.window) == 2
    assert store.window[-1].cls == "trading"


@pytest.mark.asyncio
async def test_an_attempt_is_refused_during_provider_cooldown():
    gateway, vt, store = policy()
    vt.now = 10.0
    await gateway.on_failure(RateLimitError({"retry-after": "7"}))

    with pytest.raises(SchedulingRefused) as refused:
        await gateway.on_attempt({})

    assert refused.value.code == "account_throttled"
    assert refused.value.detail == "provider account cooling down for 7.0s"
    assert store.window == []


@pytest.mark.asyncio
async def test_an_attempt_uses_remaining_provider_cooldown_in_refusal():
    gateway, vt, store = policy()
    vt.now = 10.0
    await gateway.on_failure(RateLimitError({"retry-after": "7"}))
    vt.now = 12.5

    with pytest.raises(SchedulingRefused) as refused:
        await gateway.on_attempt({})

    assert refused.value.code == "account_throttled"
    assert refused.value.detail == "provider account cooling down for 4.5s"
    assert store.window == []


@pytest.mark.asyncio
async def test_no_attempt_follows_a_429_on_the_same_account():
    gateway, _, store = policy()

    with pytest.raises(SchedulingRefused) as refused:
        await gateway.on_attempt({"previous_models": _previous("RateLimitError")})

    assert refused.value.code == "account_throttled"
    assert store.window == []


@pytest.mark.asyncio
async def test_a_fallback_with_no_budget_left_is_refused():
    gateway, vt, _ = policy()
    vt.now = 50.0

    with pytest.raises(SchedulingRefused) as refused:
        await gateway.on_attempt(
            {DEADLINE_AT_KEY: 49.0, "previous_models": _previous("Timeout")}
        )

    assert refused.value.code == "deadline_unmeetable"


@pytest.mark.asyncio
async def test_a_429_halves_the_rate_and_the_next_request_is_refused_at_once(caplog):
    gateway, vt, store = policy()
    vt.now = 10.0
    headers = {
        "retry-after": "7",
        "x-ratelimit-remaining-requests": "0",
        "authorization": "Bearer never-logged",
    }

    with caplog.at_level(logging.WARNING, logger="gateway.hooks"):
        assert await gateway.on_failure(RateLimitError(headers)) is True

    state = await gateway.rates.load()
    assert state.rpm == COLD_START_RPM / 2 and state.cooldown_until == 17.0
    assert "x-ratelimit-remaining-requests" in caplog.text
    assert "never-logged" not in caplog.text

    with pytest.raises(SchedulingRefused) as refused:
        await gateway.on_request(TRADING, None, {"model": "petrosa-primary"})
    assert refused.value.code == "account_throttled"
    assert store.window == []  # no slot spent, no provider call

    vt.now = 17.0
    await gateway.on_request(TRADING, None, {"model": "petrosa-primary"})
    assert len(store.window) == 1


@pytest.mark.asyncio
async def test_on_request_checks_shared_cooldown_before_admission():
    gateway, vt, store = policy()
    vt.now = 10.0
    await gateway.on_failure(RateLimitError({"retry-after": "7"}))

    with pytest.raises(SchedulingRefused) as refused:
        await gateway.on_request(TRADING, None, {"model": "petrosa-primary"})

    assert refused.value.code == "account_throttled"
    assert store.queue == {}
    assert store.window == []


@pytest.mark.asyncio
async def test_on_request_admits_when_cooldown_has_expired():
    gateway, vt, store = policy()
    vt.now = 10.0
    await gateway.on_failure(RateLimitError({"retry-after": "7"}))
    vt.now = 17.0

    await gateway.on_request(TRADING, None, {"model": "petrosa-primary"})

    assert len(store.window) == 1


@pytest.mark.asyncio
async def test_on_request_uses_remaining_cooldown_in_refusal():
    gateway, vt, store = policy()
    vt.now = 10.0
    await gateway.on_failure(RateLimitError({"retry-after": "7"}))
    vt.now = 12.5

    with pytest.raises(SchedulingRefused) as refused:
        await gateway.on_request(TRADING, None, {"model": "petrosa-primary"})

    assert refused.value.code == "account_throttled"
    assert refused.value.detail == "provider account cooling down for 4.5s"
    assert store.queue == {}


@pytest.mark.asyncio
async def test_a_queued_fallback_is_refused_when_a_429_starts_cooldown():
    gateway, vt, store = policy()
    data = {"model": "petrosa-primary"}
    await gateway.on_request(TRADING, None, data)
    metadata = data["metadata"]
    vt.now = 10.0
    await gateway.on_failure(RateLimitError({"retry-after": "7"}))

    with pytest.raises(SchedulingRefused) as refused:
        await gateway.on_attempt({**metadata, "previous_models": _previous("Timeout")})

    assert refused.value.code == "account_throttled"
    assert len(store.window) == 1


@pytest.mark.asyncio
async def test_a_queued_first_request_is_refused_when_a_429_starts_cooldown():
    gateway, vt, store = policy()
    fill_window(store, "trading", 10, at=-40.0)
    waiting = asyncio.create_task(
        gateway.on_request(TRADING, None, {"model": "petrosa-primary"})
    )
    await vt.settle()
    vt.now = 1.0
    await gateway.on_failure(RateLimitError({"retry-after": "20"}))
    await vt.run_until(waiting.done, limit_s=10.0)

    with pytest.raises(SchedulingRefused) as refused:
        await asyncio.wait_for(waiting, timeout=5.0)
    assert refused.value.code == "account_throttled"
    assert len(store.window) == 10


@pytest.mark.asyncio
async def test_a_queued_fallback_is_refused_without_spending_a_slot_when_429_arrives():
    gateway, vt, store = policy()
    fill_window(store, "trading", 10, at=-40.0)
    metadata = {
        "model_group": "petrosa-primary",
        "petrosa_class": "trading",
        "petrosa_caller": "cio",
        "previous_models": _previous("Timeout"),
    }
    waiting = asyncio.create_task(
        gateway.on_attempt({**metadata, "previous_models": _previous("Timeout")})
    )
    await vt.settle()
    assert store.queue
    await gateway.on_failure(RateLimitError({"retry-after": "20"}))
    await vt.run_until(waiting.done, limit_s=5.0)

    with pytest.raises(SchedulingRefused) as refused:
        await asyncio.wait_for(waiting, timeout=5.0)
    assert refused.value.code == "account_throttled"
    assert len(store.window) == 10


@pytest.mark.asyncio
async def test_other_failures_leave_the_rate_alone():
    gateway, _, _ = policy()

    assert await gateway.on_failure(TimeoutError()) is False
    assert await gateway.on_failure(None) is False
    assert await gateway.rates.load() == RateState()


@pytest.mark.asyncio
async def test_the_rate_grows_only_while_it_is_the_binding_limit():
    rates = InMemoryRateStore(RateState(rpm=4, tpm=8_000, last_change_at=0.0))
    gateway, vt, store = policy(rates)
    writes = []
    update = rates.update

    async def counting_update(change):
        writes.append(1)
        return await update(change)

    rates.update = counting_update  # type: ignore[method-assign]

    vt.now = 30.0
    await gateway.on_success()  # less than a clean minute: nothing to do, no write
    assert writes == [] and (await rates.load()).rpm == 4

    vt.now = 125.0
    fill_window(store, "ops", 2, at=100.0)  # 2 of 4 used: demand is below the rate
    await gateway.on_success()
    assert writes == [] and (await rates.load()).rpm == 4

    fill_window(store, "trading", 2, at=110.0)  # 4 of 4: the rate is the limit
    await gateway.on_success()
    assert len(writes) == 1 and (await rates.load()).rpm == 5


@pytest.mark.asyncio
async def test_a_cold_record_starts_its_clock_on_the_first_success():
    gateway, vt, _ = policy()
    vt.now = 1_700_000_000.0

    await gateway.on_success()

    state = await gateway.rates.load()
    assert state.rpm == COLD_START_RPM and state.last_change_at == 1_700_000_000.0


@pytest.mark.asyncio
async def test_a_429_on_one_replica_throttles_the_other():
    server = fakeredis.FakeServer()
    one, vt_one, _ = policy(
        RedisRateStore(fakeredis.FakeAsyncRedis(server=server), "gw:rate")
    )
    two, vt_two, _ = policy(
        RedisRateStore(fakeredis.FakeAsyncRedis(server=server), "gw:rate")
    )

    await one.on_failure(RateLimitError({"retry-after": "30"}))

    with pytest.raises(SchedulingRefused) as refused:
        await two.on_request(TRADING, None, {"model": "petrosa-primary"})
    assert refused.value.code == "account_throttled"
    assert (
        await two.scheduler.effective_config()
    ).rate_per_window == COLD_START_RPM / 2


def test_response_headers_and_throttle_detection():
    class WithResponse(Exception):
        response = type("R", (), {"headers": {"retry-after": "3"}})()

    assert hooks.response_headers(WithResponse()) == {"retry-after": "3"}
    assert hooks.response_headers(ValueError()) == {}
    assert hooks.is_throttle(RateLimitError())
    assert not hooks.is_throttle(TimeoutError())


def test_queue_full_retry_after_normalizes_invalid_values(monkeypatch):
    gateway, _, _ = policy()

    monkeypatch.setenv("GATEWAY_QUEUE_FULL_RETRY_AFTER_S", "invalid")
    assert gateway.queue_full_retry_after == 1

    monkeypatch.setenv("GATEWAY_QUEUE_FULL_RETRY_AFTER_S", "0")
    assert gateway.queue_full_retry_after == 1


def test_refusal_headers_follow_error_policy(monkeypatch):
    monkeypatch.setenv("GATEWAY_QUEUE_FULL_RETRY_AFTER_S", "4")
    refusal = hooks.SchedulingHook._refusal(SchedulingRefused("queue_full", "full"))
    assert refusal.headers == {"Retry-After": "4"}
    assert (
        hooks.SchedulingHook._refusal(SchedulingRefused("other", "detail")).headers
        is None
    )
    monkeypatch.setenv("GATEWAY_QUEUE_FULL_RETRY_AFTER_S", "invalid")
    assert hooks.SchedulingHook._refusal(
        SchedulingRefused("queue_full", "full")
    ).headers == {"Retry-After": "1"}


@pytest.mark.asyncio
async def test_scheduling_hook_refuses_queue_full_with_retry_after(monkeypatch):
    hook = object.__new__(hooks.SchedulingHook)
    hook._policy = policy()[0]
    hook._metrics = None
    hook._records = None
    monkeypatch.setenv("GATEWAY_QUEUE_FULL_RETRY_AFTER_S", "6")

    async def refuse(*args, **kwargs):
        raise SchedulingRefused("queue_full", "full")

    hook.policy.on_request = refuse
    with pytest.raises(hooks.HTTPException) as raised:
        await hook.async_pre_call_hook(None, None, {}, None)
    assert raised.value.headers == {"Retry-After": "6"}


@pytest.mark.asyncio
async def test_scheduling_hook_refuses_throttled_request_with_remaining_cooldown():
    hook = object.__new__(hooks.SchedulingHook)
    hook._policy = policy()[0]
    hook._metrics = None
    hook._records = None
    hook.policy.rates = InMemoryRateStore(RateState(cooldown_until=8.2))
    hook.policy.clock = lambda: 5.0

    async def refuse(*args, **kwargs):
        raise SchedulingRefused("account_throttled", "cooldown")

    hook.policy.on_request = refuse
    with pytest.raises(hooks.HTTPException) as raised:
        await hook.async_pre_call_hook(None, None, {}, None)
    assert raised.value.headers == {"Retry-After": "4"}


@pytest.mark.asyncio
async def test_scheduling_hook_deployment_refusal_uses_retry_after(monkeypatch):
    hook = object.__new__(hooks.SchedulingHook)
    hook._policy = policy()[0]
    hook._metrics = None
    hook._records = None
    monkeypatch.setenv("GATEWAY_QUEUE_FULL_RETRY_AFTER_S", "3")

    async def refuse(*args, **kwargs):
        raise SchedulingRefused("queue_full", "full")

    hook.policy.on_attempt = refuse
    with pytest.raises(hooks.HTTPException) as raised:
        await hook.async_pre_call_deployment_hook({}, None)
    assert raised.value.headers == {"Retry-After": "3"}


@pytest.mark.asyncio
async def test_scheduling_hook_logs_success_and_failure(monkeypatch):
    hook = object.__new__(hooks.SchedulingHook)
    hook._policy = policy()[0]
    hook._metrics = None
    hook._records = None
    calls = []
    monkeypatch.setattr(hooks, "record_attempt", lambda *args: calls.append(args))

    kwargs = {"metadata": {}, "exception": TimeoutError(), "model": "petrosa-primary"}
    await hook.async_log_failure_event(kwargs, None, 1.0, 2.0)
    await hook.async_log_success_event(kwargs, None, 1.0, 2.0)
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_scheduling_hook_returns_data_and_none_on_success():
    hook = object.__new__(hooks.SchedulingHook)
    hook._policy = policy()[0]
    hook._metrics = None
    hook._records = None
    data = {"model": "petrosa-primary"}
    assert await hook.async_pre_call_hook(None, None, data, None) is data
    assert await hook.async_pre_call_deployment_hook({}, None) is None


def test_scheduling_hook_lazily_builds_policy(monkeypatch):
    hook = object.__new__(hooks.SchedulingHook)
    hook._policy = None
    hook._metrics = None
    monkeypatch.setattr(hooks, "build_policy", lambda environ, metrics: "policy")
    assert hook.policy == "policy"
    assert hook.policy == "policy"


@pytest.mark.asyncio
async def test_scheduling_hook_deployment_refusal_uses_cooldown():
    hook = object.__new__(hooks.SchedulingHook)
    hook._policy = policy()[0]
    hook._metrics = None
    hook._records = None
    hook.policy.rates = InMemoryRateStore(RateState(cooldown_until=8.2))
    hook.policy.clock = lambda: 5.0

    async def refuse(*args, **kwargs):
        raise SchedulingRefused("account_throttled", "cooldown")

    hook.policy.on_attempt = refuse
    with pytest.raises(hooks.HTTPException) as raised:
        await hook.async_pre_call_deployment_hook({}, None)
    assert raised.value.headers == {"Retry-After": "4"}


def test_load_fallbacks(tmp_path):
    path = tmp_path / "litellm.yaml"
    path.write_text(
        "router_settings:\n"
        "  fallbacks:\n"
        "    - {petrosa-primary: [petrosa-fallback]}\n"
        "    - {petrosa-ops: [petrosa-fallback]}\n"
    )
    assert hooks.load_fallbacks(path) == {
        "petrosa-primary": ["petrosa-fallback"],
        "petrosa-ops": ["petrosa-fallback"],
    }
    empty = tmp_path / "empty.yaml"
    empty.write_text("model_list: []\n")
    assert hooks.load_fallbacks(empty) == {}


def test_build_policy_without_redis(tmp_path):
    gateway = hooks.build_policy(
        {
            "GATEWAY_SCHEDULING": _config_file(tmp_path),
            "GATEWAY_CONFIG": "config/litellm_config.yaml",
        }
    )

    assert isinstance(gateway.rates, InMemoryRateStore)
    assert gateway.scheduler.rate is not None


def test_build_rates_uses_redis_when_configured():
    rates = hooks.build_rates(
        {"REDIS_URL": "redis://redis.invalid:6379/0", "GATEWAY_REDIS_PREFIX": "gw"}
    )
    assert isinstance(rates, RedisRateStore) and rates.key == "gw:rate"


ALIASES = ["petrosa-primary", "petrosa-fallback", "petrosa-ops"]


def measured_policy():
    registry = CollectorRegistry()
    gateway, vt, store = policy()
    gateway.metrics = GatewayMetrics(registry)
    gateway.aliases = frozenset(ALIASES)
    gateway.callers = frozenset({"cio", "holmes"})
    return gateway, vt, store, registry.get_sample_value


@pytest.mark.asyncio
async def test_metrics_follow_requests_attempts_and_throttles():
    gateway, vt, _, value = measured_policy()
    data = {"model": "petrosa-primary"}

    await gateway.on_request(TRADING, None, data)
    await gateway.on_attempt(data["metadata"], "petrosa-primary")
    await gateway.on_failure(RateLimitError({"retry-after": "5"}), "petrosa-primary")
    with pytest.raises(SchedulingRefused):
        await gateway.on_attempt(
            {**data["metadata"], "previous_models": _previous("RateLimitError")},
            "petrosa-fallback",
        )
    with pytest.raises(SchedulingRefused):
        await gateway.on_request(TRADING, None, {"model": "petrosa-primary"})

    def attempts(alias, outcome):
        labels = {"caller": "cio", "class": "trading", "alias": alias}
        return value("llm_gateway_attempts_total", {**labels, "outcome": outcome})

    assert attempts("petrosa-primary", "started") == 1
    assert attempts("petrosa-fallback", "account_throttled") == 1
    assert attempts("petrosa-primary", "account_throttled") == 1  # refused pre-call
    assert (
        value("llm_gateway_provider_throttles_total", {"alias": "petrosa-primary"}) == 1
    )
    assert value("llm_gateway_rate_rpm") == COLD_START_RPM / 2
    assert value("llm_gateway_cooldown_seconds") == 5.0
    assert value("llm_gateway_queue_depth", {"class": "trading"}) == 0
    started = {"caller": "cio", "class": "trading", "outcome": "started"}
    assert value("llm_gateway_wait_seconds_count", started) == 1


@pytest.mark.asyncio
async def test_metric_labels_stay_bounded():
    gateway, _, _, value = measured_policy()

    await gateway.on_request(
        {"caller": "someone-new", "priority_class": "trading"},
        None,
        {"model": "not-a-petrosa-alias"},
    )
    await gateway.on_attempt({}, "not-a-petrosa-alias")

    assert (
        value(
            "llm_gateway_attempts_total",
            {
                "caller": "gateway",
                "class": "batch",
                "alias": "other",
                "outcome": "started",
            },
        )
        == 1
    )


def test_build_policy_reads_aliases_and_callers_from_the_shipped_configs():
    gateway = hooks.build_policy(
        {
            "GATEWAY_SCHEDULING": "config/scheduling.yaml",
            "GATEWAY_CONFIG": "config/litellm_config.yaml",
        }
    )

    assert gateway.aliases == frozenset(ALIASES)
    assert gateway.callers == frozenset({"cio", "holmes"})
    assert gateway.fallbacks == {
        "petrosa-primary": ["petrosa-fallback"],
        "petrosa-ops": ["petrosa-fallback"],
    }


@pytest.mark.parametrize(
    ("kwargs", "alias"),
    [
        ({"model_group": "petrosa-primary"}, "petrosa-primary"),
        ({"metadata": {"model_group": "petrosa-fallback"}}, "petrosa-fallback"),
        (
            {"litellm_params": {"metadata": {"model_group": "petrosa-ops"}}},
            "petrosa-ops",
        ),
        (
            {"standard_logging_object": {"model_group": "petrosa-primary"}},
            "petrosa-primary",
        ),
        ({"metadata": {"model_group": ""}}, None),
        ({}, None),
        (None, None),
    ],
)
def test_alias_of(kwargs, alias):
    assert hooks.alias_of(kwargs) == alias


def test_response_headers_that_cannot_be_read_are_empty():
    class Odd(Exception):
        litellm_response_headers = 42  # not a mapping

    assert hooks.response_headers(Odd()) == {}


@pytest.mark.asyncio
async def test_queue_depth_counts_waiting_requests_per_class():
    from gateway.scheduler import Ticket, queue_key

    gateway, vt, store, value = measured_policy()
    config = gateway.scheduler.config
    for i, cls in enumerate(["ops", "ops", "batch"]):
        ticket = Ticket(f"t{i}", cls, 0.0, None, queue_key(config, cls, 0.0))
        await store.enqueue(config, ticket, 0.0)

    await gateway._observe(vt.now)

    assert value("llm_gateway_queue_depth", {"class": "ops"}) == 2
    assert value("llm_gateway_queue_depth", {"class": "batch"}) == 1
    assert value("llm_gateway_queue_depth", {"class": "trading"}) == 0


@pytest.mark.asyncio
async def test_the_built_scheduler_reads_the_learned_rate():
    gateway = hooks.build_policy(
        {
            "GATEWAY_SCHEDULING": "config/scheduling.yaml",
            "GATEWAY_CONFIG": "config/litellm_config.yaml",
        }
    )
    await gateway.rates.update(lambda s: hooks.on_throttled(s, 0.0, 30))

    assert gateway.scheduler.rate is not None
    assert await gateway.scheduler.rate() == COLD_START_RPM / 2


@pytest.mark.asyncio
async def test_a_request_gets_a_request_id_and_its_admission_wait_for_call_records():
    gateway, _vt, _store = policy()
    first, second = {"model": "petrosa-primary"}, {"model": "petrosa-primary"}
    await gateway.on_request(TRADING, None, first)
    await gateway.on_request(TRADING, None, second)
    ids = [d["metadata"][hooks.REQUEST_ID_KEY] for d in (first, second)]
    assert all(isinstance(i, str) and len(i) == 32 for i in ids)
    assert ids[0] != ids[1]
    assert first["metadata"][hooks.QUEUE_WAIT_KEY] >= 0


def test_record_attempt_hands_a_record_over_and_never_raises():
    class Publisher:
        def __init__(self, fail=False):
            self.fail, self.records = fail, []

        def offer(self, record):
            if self.fail:
                raise RuntimeError("boom")
            self.records.append(record)

    kwargs = {
        "model_group": "petrosa-ops",
        "litellm_params": {
            "metadata": {
                hooks.REQUEST_ID_KEY: "r1",
                hooks.CALLER_KEY: "holmes",
                hooks.CLASS_KEY: "ops",
            }
        },
    }
    publisher = Publisher()
    hooks.record_attempt(publisher, kwargs, None, 0.0, 1.0, RateLimitError())
    (record,) = publisher.records
    assert (record["caller"], record["priority_class"], record["model_alias"]) == (
        "holmes",
        "ops",
        "petrosa-ops",
    )
    assert record["outcome"] == "throttled" and record["attempt_no"] == 1
    hooks.record_attempt(Publisher(fail=True), kwargs, None, 0.0, 1.0)  # no raise
    hooks.record_attempt(None, kwargs, None, 0.0, 1.0)  # records off


@pytest.mark.asyncio
async def test_a_slow_single_model_goes_to_the_fallback_without_throttling_the_account():
    # gw#3: the router's own config names the fallback; the hooks give the primary half
    # the budget, and a timeout is not a 429, so the fallback attempt is admitted.
    chains = hooks.load_fallbacks("config/litellm_config.yaml")
    assert chains["petrosa-primary"] == ["petrosa-fallback"]
    gateway, vt, store = policy()
    gateway.fallbacks = chains
    vt.now = 100.0
    data = {"model": "petrosa-primary"}
    await gateway.on_request(TRADING, {"x-petrosa-deadline-ms": "8000"}, data)
    assert data["timeout"] == 4.0
    assert len(store.window) == 1

    vt.now = 104.0  # the primary used its half and timed out
    assert await gateway.on_failure(TimeoutError()) is False
    state = await gateway.rates.load()
    assert state.rpm == COLD_START_RPM and state.cooldown_until == 0.0

    await gateway.on_attempt(
        {
            **data["metadata"],
            "model_group": "petrosa-fallback",
            "previous_models": _previous("Timeout"),
        }
    )
    assert len(store.window) == 2  # the fallback took its own slot, was not refused


class _Usage:
    def __init__(self, prompt, completion):
        self.prompt_tokens, self.completion_tokens = prompt, completion


def _success(caller, alias, usage):
    kwargs = {
        "model_group": alias,
        "metadata": {"petrosa_caller": caller, "petrosa_class": "trading"},
    }
    return kwargs, {"usage": usage}


def test_tokens_counted_by_kind_for_the_right_labels():
    gateway, _, _, value = measured_policy()
    gateway.count_tokens(*_success("cio", "petrosa-primary", _Usage(100, 50)))

    labels = {"caller": "cio", "class": "trading", "alias": "petrosa-primary"}
    assert value("llm_gateway_tokens_total", {**labels, "kind": "prompt"}) == 100
    assert value("llm_gateway_tokens_total", {**labels, "kind": "completion"}) == 50


def test_response_without_usage_counts_nothing_and_does_not_raise():
    gateway, _, _, value = measured_policy()
    gateway.count_tokens(*_success("cio", "petrosa-primary", None))
    gateway.count_tokens({"metadata": {}}, None)
    gateway.count_tokens(None, {"usage": {"prompt_tokens": "x"}})

    labels = {"caller": "cio", "class": "trading", "alias": "petrosa-primary"}
    assert value("llm_gateway_tokens_total", {**labels, "kind": "prompt"}) is None


def test_unknown_caller_alias_and_class_use_the_fallback_labels():
    gateway, _, _, value = measured_policy()
    kwargs, response = _success("intruder", "mystery", {"prompt_tokens": 7})
    kwargs["metadata"]["petrosa_class"] = "made-up"
    gateway.count_tokens(kwargs, response)

    labels = {"caller": "gateway", "class": hooks.DEFAULT_CLASS, "alias": "other"}
    assert value("llm_gateway_tokens_total", {**labels, "kind": "prompt"}) == 7


def test_count_tokens_without_metrics_is_a_no_op():
    gateway, _, _ = policy()
    assert gateway.count_tokens(*_success("cio", "petrosa-primary", {})) is None


@pytest.mark.asyncio
async def test_success_event_survives_a_token_count_failure(monkeypatch):
    hook = object.__new__(hooks.SchedulingHook)
    hook._policy = policy()[0]
    hook._metrics = None
    hook._records = None
    calls = []
    monkeypatch.setattr(hooks, "record_attempt", lambda *args: calls.append(args))

    def boom(*args):
        raise RuntimeError("x")

    hook.policy.count_tokens = boom
    await hook.async_log_success_event({"metadata": {}}, None, 1.0, 2.0)
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_success_hook_counts_tokens_and_failure_hook_counts_none(monkeypatch):
    gateway, _, _, value = measured_policy()
    hook = object.__new__(hooks.SchedulingHook)
    hook._policy = gateway
    hook._metrics = None
    hook._records = None
    monkeypatch.setattr(hooks, "record_attempt", lambda *args: None)
    labels = {"caller": "cio", "class": "trading", "alias": "petrosa-primary"}
    prompt = {**labels, "kind": "prompt"}
    completion = {**labels, "kind": "completion"}

    kwargs, response = _success("cio", "petrosa-primary", _Usage(100, 50))
    await hook.async_log_success_event(kwargs, response, 1.0, 2.0)
    assert value("llm_gateway_tokens_total", prompt) == 100
    assert value("llm_gateway_tokens_total", completion) == 50

    kwargs, response = _success("cio", "petrosa-primary", None)
    await hook.async_log_success_event(kwargs, response, 1.0, 2.0)
    kwargs["exception"] = TimeoutError()
    await hook.async_log_failure_event(kwargs, {"usage": _Usage(9, 9)}, 1.0, 2.0)
    assert value("llm_gateway_tokens_total", prompt) == 100
    assert value("llm_gateway_tokens_total", completion) == 50
