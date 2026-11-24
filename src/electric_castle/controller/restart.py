"""Restart decisions. Pure: no I/O, the random source is injected."""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta

from electric_castle.domain.specs import RestartPolicy

JITTER = (0.8, 1.2)


@dataclass(frozen=True)
class RestartDecision:
    restart: bool
    delay_s: float
    streak: int  # failures counted in the current window, including this one
    streak_started_at: datetime
    note: str  # appended to the failure reason


def decide(
    policy: RestartPolicy,
    *,
    clean_exit: bool,
    streak: int,
    streak_started_at: datetime | None,
    now: datetime,
    rng: random.Random,
) -> RestartDecision:
    if streak_started_at is None or now - streak_started_at > timedelta(seconds=policy.window_s):
        streak, streak_started_at = 0, now

    if policy.policy == "never":
        return RestartDecision(False, 0.0, streak, streak_started_at, "restart policy is 'never'")
    if policy.policy == "on-failure" and clean_exit:
        return RestartDecision(
            False, 0.0, streak, streak_started_at, "clean exit under 'on-failure'"
        )
    if streak >= policy.max_restarts:
        return RestartDecision(
            False,
            0.0,
            streak,
            streak_started_at,
            f"gave up after {streak} restart(s) within {policy.window_s:g}s",
        )

    streak += 1
    delay = min(policy.backoff_base_s * 2 ** (streak - 1), policy.backoff_max_s)
    delay *= rng.uniform(*JITTER)
    return RestartDecision(
        True,
        delay,
        streak,
        streak_started_at,
        f"restarting in {delay:.1f}s (attempt {streak}/{policy.max_restarts})",
    )
