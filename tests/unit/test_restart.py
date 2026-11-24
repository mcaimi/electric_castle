from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta

from electric_castle.controller.restart import RestartDecision, decide
from electric_castle.domain.specs import RestartPolicy

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _decide(
    policy: RestartPolicy, streak: int = 0, started: datetime | None = None, **kw: bool
) -> RestartDecision:
    return decide(
        policy,
        clean_exit=kw.get("clean_exit", False),
        streak=streak,
        streak_started_at=started,
        now=NOW,
        rng=random.Random(0),
    )


def test_exponential_backoff_with_jitter_and_cap() -> None:
    policy = RestartPolicy(backoff_base_s=5, backoff_max_s=30, max_restarts=10)
    delays = []
    streak, started = 0, None
    for _ in range(6):
        d = _decide(policy, streak, started)
        assert d.restart
        delays.append(d.delay_s)
        streak, started = d.streak, d.streak_started_at
    nominal = [5, 10, 20, 30, 30, 30]
    for delay, base in zip(delays, nominal, strict=True):
        assert 0.8 * base <= delay <= 1.2 * base
    assert streak == 6


def test_gives_up_after_max_restarts_in_window() -> None:
    policy = RestartPolicy(max_restarts=2, window_s=600)
    d = _decide(policy, streak=2, started=NOW - timedelta(seconds=100))
    assert not d.restart
    assert "gave up after 2 restart(s) within 600s" in d.note


def test_window_expiry_resets_streak() -> None:
    policy = RestartPolicy(max_restarts=2, window_s=600)
    d = _decide(policy, streak=2, started=NOW - timedelta(seconds=601))
    assert d.restart
    assert d.streak == 1
    assert d.streak_started_at == NOW


def test_policies() -> None:
    assert not _decide(RestartPolicy(policy="never")).restart
    assert not _decide(RestartPolicy(policy="on-failure"), clean_exit=True).restart
    assert _decide(RestartPolicy(policy="on-failure"), clean_exit=False).restart
    assert _decide(RestartPolicy(policy="always"), clean_exit=True).restart
    assert not _decide(RestartPolicy(max_restarts=0)).restart
