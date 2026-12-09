"""Health probing and backoff paths for the supervisor."""

from __future__ import annotations

import time
from datetime import timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from electric_castle.controller.supervisor.common import S, _reset_streak, _SupervisorMixinBase, log
from electric_castle.db.models import Instance
from electric_castle.db.repo import ReservationRepo
from electric_castle.domain.runtime import ExitInfo, RuntimeHandle
from electric_castle.domain.status import Event


class _HealthMixin(_SupervisorMixinBase):
    async def _cap_log(self, handle: RuntimeHandle) -> None:
        if time.monotonic() < self._next_log_check:
            return
        self._next_log_check = time.monotonic() + self.m.config.log_check_interval_s
        if await self.m.agent.trim_logs(self.id, handle.run_no, self.m.config.log_max_bytes):
            self.m.stats.log_trims += 1
            log.info("instance log trimmed", instance_id=self.id, run=handle.run_no)

    async def _check_starting(self, inst: Instance) -> float:
        cfg = self.m.config
        health, _ = self._policies(inst)
        handle = RuntimeHandle.model_validate(inst.runtime_handle)
        state = await self.m.agent.inspect(handle)
        if state.status != "running":
            await self._process_lost(S.STARTING, handle, state)
            return 0.0
        await self._cap_log(handle)
        # A STARTING instance holds the gate, also when adopted after a manager restart.
        async with self.m.sessionmaker() as session:
            uuids = [r.gpu_uuid for r in await ReservationRepo(session).for_instance(self.id)]
        self.m.try_gate(self.id, uuids, force=True)

        assert inst.port is not None
        probe = await self.m.agent.probe_health(inst.port, health.timeout_s)
        if probe.ok:

            async def mark_running(row: Instance, _session: AsyncSession) -> None:
                row.running_since = self.m.now()

            await self._apply(
                S.STARTING,
                Event.HEALTHY,
                data={"run_no": handle.run_no},
                mutate=mark_running,
            )
            self.m.release_gate(self.id)
            self._probe_failures = 0
            self._next_probe_at = time.monotonic() + health.interval_s
            return cfg.tick_s
        elapsed = (self.m.now() - handle.started_at).total_seconds()
        if elapsed > health.startup_timeout_s:
            info = await self._stop_and_drain(handle, cfg.stop_grace_s)
            await self._failure(
                S.STARTING,
                handle,
                reason=f"not healthy within {health.startup_timeout_s:g}s",
                end_reason="startup_timeout",
                exit_code=info.exit_code,
                sig=info.signal,
                data={"last_probe": probe.model_dump()},
            )
            return 0.0
        return cfg.tick_s

    async def _check_running(self, inst: Instance) -> float:
        cfg = self.m.config
        health, restart = self._policies(inst)
        handle = RuntimeHandle.model_validate(inst.runtime_handle)
        state = await self.m.agent.inspect(handle)
        if state.status != "running":
            await self._process_lost(S.RUNNING, handle, state)
            return 0.0
        await self._cap_log(handle)

        now = self.m.now()
        if (
            inst.restart_streak
            and inst.running_since is not None
            and now - inst.running_since >= timedelta(seconds=restart.stable_reset_s)
        ):
            async with self.m.sessionmaker.begin() as session:
                row = await session.get(Instance, self.id)
                if row is not None and row.status == S.RUNNING:
                    await _reset_streak(row, session)
            log.info("restart streak reset after stable run", instance_id=self.id)

        if time.monotonic() < self._next_probe_at:
            return min(cfg.tick_s, self._next_probe_at - time.monotonic())
        self._next_probe_at = time.monotonic() + health.interval_s
        assert inst.port is not None
        probe = await self.m.agent.probe_health(inst.port, health.timeout_s)
        if probe.ok:
            self._probe_failures = 0
            return cfg.tick_s
        self._probe_failures += 1
        self.m.stats.health_check_failures += 1
        detail = probe.error or f"HTTP {probe.status_code}"
        log.warning(
            "health check failed",
            instance_id=self.id,
            failures=self._probe_failures,
            threshold=health.failure_threshold,
            detail=detail,
        )
        if self._probe_failures < health.failure_threshold:
            return cfg.tick_s
        self._probe_failures = 0
        reason = f"health check failed {health.failure_threshold} time(s): {detail}"
        if await self._apply(S.RUNNING, Event.PROBE_FAILED, reason=reason):
            current = await self._load()
            if current is not None:
                await self._kill_unhealthy(current)
        return 0.0

    async def _kill_unhealthy(self, inst: Instance) -> None:
        handle = RuntimeHandle.model_validate(inst.runtime_handle) if inst.runtime_handle else None
        info = ExitInfo(status="missing")
        if handle is not None:
            info = await self._stop_and_drain(handle, self.m.config.stop_grace_s)
        await self._failure(
            S.UNHEALTHY,
            handle,
            reason=inst.status_reason or "unhealthy",
            end_reason="unhealthy",
            exit_code=info.exit_code,
            sig=info.signal,
        )

    async def _check_backoff(self, inst: Instance) -> float:
        if inst.backoff_until is not None:
            wait = (inst.backoff_until - self.m.now()).total_seconds()
            if wait > 0:
                return min(wait, self.m.config.idle_s)

        async def clear(row: Instance, _session: AsyncSession) -> None:
            row.backoff_until = None

        await self._apply(S.BACKOFF, Event.RELAUNCH, mutate=clear)
        return 0.0
