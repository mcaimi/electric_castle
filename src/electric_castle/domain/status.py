"""Instance lifecycle: statuses, events and the legal transitions between them."""

from __future__ import annotations

from enum import StrEnum


class InstanceStatus(StrEnum):
    PENDING = "pending"  # waiting for a placement
    SCHEDULED = "scheduled"  # GPUs reserved and port assigned, not launched yet
    STARTING = "starting"  # process running, not healthy yet
    RUNNING = "running"  # healthy
    UNHEALTHY = "unhealthy"  # failed its health checks; being killed
    BACKOFF = "backoff"  # waiting to relaunch; keeps its GPUs and port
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
    PROBE_FAILED = "probe_failed"
    RETRY_LATER = "retry_later"  # failure, the restart policy allows another attempt
    RELAUNCH = "relaunch"
    GIVE_UP = "give_up"  # failure, no further attempts
    GPU_LOST = "gpu_lost"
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
    (S.SCHEDULED, E.GPU_LOST): S.FAILED,
    (S.STARTING, E.HEALTHY): S.RUNNING,
    (S.STARTING, E.RETRY_LATER): S.BACKOFF,
    (S.STARTING, E.GIVE_UP): S.FAILED,
    (S.STARTING, E.STOP): S.STOPPING,
    (S.STARTING, E.GPU_LOST): S.FAILED,
    (S.RUNNING, E.PROBE_FAILED): S.UNHEALTHY,
    (S.RUNNING, E.RETRY_LATER): S.BACKOFF,
    (S.RUNNING, E.GIVE_UP): S.FAILED,
    (S.RUNNING, E.STOP): S.STOPPING,
    (S.RUNNING, E.GPU_LOST): S.FAILED,
    (S.UNHEALTHY, E.RETRY_LATER): S.BACKOFF,
    (S.UNHEALTHY, E.GIVE_UP): S.FAILED,
    (S.UNHEALTHY, E.STOP): S.STOPPING,
    (S.UNHEALTHY, E.GPU_LOST): S.FAILED,
    (S.BACKOFF, E.RELAUNCH): S.SCHEDULED,
    (S.BACKOFF, E.STOP): S.STOPPED,
    (S.BACKOFF, E.GPU_LOST): S.FAILED,
    (S.STOPPING, E.STOPPED): S.STOPPED,
    (S.STOPPED, E.START): S.PENDING,
    (S.FAILED, E.START): S.PENDING,
}

# Statuses in which the instance holds GPU reservations.
RESERVING = frozenset({S.SCHEDULED, S.STARTING, S.RUNNING, S.UNHEALTHY, S.BACKOFF, S.STOPPING})
# Statuses in which a process may exist.
WITH_PROCESS = frozenset({S.STARTING, S.RUNNING, S.UNHEALTHY, S.STOPPING})
# Statuses without a process that a stop request ends immediately.
WITHOUT_PROCESS = frozenset({S.PENDING, S.SCHEDULED, S.BACKOFF})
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
