"""Node-wide startup gate and restart-storm tracking."""

from __future__ import annotations

import time
from collections import deque

import structlog

log = structlog.get_logger(__name__)


class StartupGate:
    """At most one STARTING owner per GPU, and at most ``max_concurrent_starts`` per node."""

    def __init__(self, max_concurrent_starts: int) -> None:
        self.max_concurrent_starts = max_concurrent_starts
        self._gates: dict[str, str] = {}  # GPU uuid -> instance currently starting on it

    def try_claim(
        self, instance_id: str, gpu_uuids: list[str], *, force: bool = False
    ) -> str | None:
        """Claim the startup gate on ``gpu_uuids``; return why not, or ``None`` when claimed."""
        if not force:
            blockers = [g for g in gpu_uuids if self._gates.get(g, instance_id) != instance_id]
            if blockers:
                return f"waiting for another instance to finish starting on {', '.join(blockers)}"
            starting = set(self._gates.values()) - {instance_id}
            limit = self.max_concurrent_starts
            if instance_id not in self._gates.values() and len(starting) >= limit:
                return f"waiting: {len(starting)} instance(s) already starting (node limit {limit})"
        for g in gpu_uuids:
            self._gates.setdefault(g, instance_id)
        return None

    def release(self, instance_id: str) -> list[str]:
        """Drop claims held by ``instance_id``; return the freed GPU UUIDs."""
        held = [g for g, owner in self._gates.items() if owner == instance_id]
        for g in held:
            del self._gates[g]
        return held


class RestartStormTracker:
    """Counts automatic restarts in a sliding window to detect node-wide storms."""

    def __init__(self, storm_restarts: int, storm_window_s: float) -> None:
        self.storm_restarts = storm_restarts
        self.storm_window_s = storm_window_s
        self.active = False
        self._restart_times: deque[float] = deque()

    def note(self) -> tuple[bool, bool]:
        """Record a restart decision; return ``(storm active, storm just started)``."""
        now = time.monotonic()
        self._restart_times.append(now)
        while self._restart_times and now - self._restart_times[0] > self.storm_window_s:
            self._restart_times.popleft()
        was_active = self.active
        self.active = len(self._restart_times) >= self.storm_restarts
        if self.active and not was_active:
            log.warning(
                "restart storm: delaying automatic restarts",
                restarts=len(self._restart_times),
                window_s=self.storm_window_s,
            )
        return self.active, self.active and not was_active
