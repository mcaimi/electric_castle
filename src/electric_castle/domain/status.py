"""Instance lifecycle: statuses, events and the legal transitions between them."""

from __future__ import annotations

from enum import StrEnum


class InstanceStatus(StrEnum):
    PENDING = "pending"  # waiting for a placement
    SCHEDULED = "scheduled"  # GPUs reserved and port assigned, not launched yet
    STARTING = "starting"  # process running, not healthy yet
    RUNNING = "running"  # healthy
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


class DesiredState(StrEnum):
    RUNNING = "running"
    STOPPED = "stopped"


class Event(StrEnum):
    PLACED = "placed"
    LAUNCHED = "launched"
    LAUNCH_FAILED = "launch_failed"
    HEALTHY = "healthy"
    EXITED = "exited"
    STARTUP_TIMEOUT = "startup_timeout"
    STOP = "stop"
    STOPPED = "stopped"
    START = "start"


S = InstanceStatus
E = Event

TRANSITIONS: dict[tuple[InstanceStatus, Event], InstanceStatus] = {
    (S.PENDING, E.PLACED): S.SCHEDULED,
    (S.PENDING, E.STOP): S.STOPPED,
    (S.SCHEDULED, E.LAUNCHED): S.STARTING,
    (S.SCHEDULED, E.LAUNCH_FAILED): S.FAILED,
    (S.SCHEDULED, E.STOP): S.STOPPED,
    (S.STARTING, E.HEALTHY): S.RUNNING,
    (S.STARTING, E.EXITED): S.FAILED,
    (S.STARTING, E.STARTUP_TIMEOUT): S.FAILED,
    (S.STARTING, E.STOP): S.STOPPING,
    (S.RUNNING, E.EXITED): S.FAILED,
    (S.RUNNING, E.STOP): S.STOPPING,
    (S.STOPPING, E.STOPPED): S.STOPPED,
    (S.STOPPED, E.START): S.PENDING,
    (S.FAILED, E.START): S.PENDING,
}

# Statuses in which the instance holds GPU reservations.
RESERVING = frozenset({S.SCHEDULED, S.STARTING, S.RUNNING, S.STOPPING})
# Statuses in which a process may exist.
WITH_PROCESS = frozenset({S.STARTING, S.RUNNING, S.STOPPING})
TERMINAL = frozenset({S.STOPPED, S.FAILED})


class IllegalTransition(Exception):
    def __init__(self, status: InstanceStatus, event: Event) -> None:
        super().__init__(f"no transition from {status.value!r} on {event.value!r}")
        self.status = status
        self.event = event


def next_status(status: InstanceStatus, event: Event) -> InstanceStatus:
    try:
        return TRANSITIONS[(status, event)]
    except KeyError:
        raise IllegalTransition(status, event) from None
