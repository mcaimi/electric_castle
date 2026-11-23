"""Decide whether a stored handle still refers to the process we launched."""

from __future__ import annotations

import enum

import psutil

from electric_castle.domain.runtime import MARKER_LAUNCH_TOKEN, RuntimeHandle

# psutil derives create_time from boot time plus process start ticks; allow for rounding.
CREATE_TIME_TOLERANCE_S = 0.05


class Identity(enum.Enum):
    MATCH = "match"
    ZOMBIE = "zombie"
    MISSING = "missing"
    MISMATCH = "mismatch"


def verify(handle: RuntimeHandle) -> Identity:
    """Match on PID + start time, then on the launch token (or the command line when the
    environment of the process cannot be read)."""
    try:
        proc = psutil.Process(handle.pid)
        with proc.oneshot():
            started = proc.create_time()
            if (
                handle.create_time is not None
                and abs(started - handle.create_time) > CREATE_TIME_TOLERANCE_S
            ):
                return Identity.MISMATCH
            if proc.status() == psutil.STATUS_ZOMBIE:
                return Identity.ZOMBIE
            try:
                token = proc.environ().get(MARKER_LAUNCH_TOKEN)
            except psutil.AccessDenied:
                return Identity.MATCH if proc.cmdline() == handle.argv else Identity.MISMATCH
    except psutil.ZombieProcess:
        return Identity.ZOMBIE
    except psutil.NoSuchProcess:
        return Identity.MISSING
    except psutil.AccessDenied:
        return Identity.MISMATCH
    return Identity.MATCH if token == handle.launch_token else Identity.MISMATCH
