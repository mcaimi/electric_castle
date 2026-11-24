from __future__ import annotations

import pytest

from electric_castle.domain.status import (
    TRANSITIONS,
    Event,
    IllegalTransition,
    InstanceStatus,
    next_status,
)

S, E = InstanceStatus, Event


def test_happy_path() -> None:
    status = S.PENDING
    for event, expected in [
        (E.PLACED, S.SCHEDULED),
        (E.LAUNCHED, S.STARTING),
        (E.HEALTHY, S.RUNNING),
        (E.STOP, S.STOPPING),
        (E.STOPPED, S.STOPPED),
        (E.START, S.PENDING),
    ]:
        status = next_status(status, event)
        assert status is expected


@pytest.mark.parametrize(
    ("status", "event"),
    [(S.RUNNING, E.LAUNCHED), (S.STOPPED, E.STOP), (S.PENDING, E.HEALTHY), (S.FAILED, E.GIVE_UP)],
)
def test_illegal(status: InstanceStatus, event: Event) -> None:
    with pytest.raises(IllegalTransition):
        next_status(status, event)


def test_every_status_is_reachable_and_can_stop() -> None:
    reachable = {S.PENDING} | set(TRANSITIONS.values())
    assert reachable == set(S)
    for status in S:
        if status in (S.STOPPED, S.FAILED, S.STOPPING):
            continue
        assert (status, E.STOP) in TRANSITIONS, status


def test_failure_paths() -> None:
    for status in (S.STARTING, S.RUNNING, S.UNHEALTHY):
        assert next_status(status, E.RETRY_LATER) is S.BACKOFF
        assert next_status(status, E.GIVE_UP) is S.FAILED
    assert next_status(S.RUNNING, E.PROBE_FAILED) is S.UNHEALTHY
    assert next_status(S.BACKOFF, E.RELAUNCH) is S.SCHEDULED
    assert next_status(S.BACKOFF, E.STOP) is S.STOPPED
    for status in (S.SCHEDULED, S.STARTING, S.RUNNING, S.UNHEALTHY, S.BACKOFF):
        assert next_status(status, E.GPU_LOST) is S.FAILED
