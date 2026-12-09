"""Stop and GPU-drain paths for the supervisor."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterable

from electric_castle.controller.supervisor.common import (
    GPU_RELEASE_POLL_S,
    S,
    _SupervisorMixinBase,
    log,
)
from electric_castle.db.models import Instance
from electric_castle.db.repo import EventRepo
from electric_castle.domain.runtime import ExitInfo, RuntimeHandle
from electric_castle.domain.status import WITHOUT_PROCESS, Event, InstanceStatus


class _StopMixin(_SupervisorMixinBase):
    async def _stop_and_drain(self, handle: RuntimeHandle, grace_s: float) -> ExitInfo:
        """Stop the process tree, then wait until the GPUs no longer list its processes."""
        pids = set((await self.m.agent.usage(handle)).pids) | {handle.pid}
        info = await self.m.agent.stop(handle, grace_s)
        await self._wait_gpu_release(pids)
        return info

    async def _wait_gpu_release(self, pids: Iterable[int]) -> bool:
        watched = set(pids)
        deadline = time.monotonic() + self.m.config.gpu_release_timeout_s
        while True:
            try:
                usage = await self.m.agent.gpu_process_usage()
            except Exception:
                return False  # telemetry unavailable: nothing to wait for
            holding = sorted({u.pid for u in usage if u.pid in watched})
            if not holding:
                return True
            if time.monotonic() >= deadline:
                log.warning("gpu memory not released in time", instance_id=self.id, pids=holding)
                async with self.m.sessionmaker.begin() as session:
                    EventRepo(session).add(
                        self.m.now(),
                        "instance.gpu_release_timeout",
                        instance_id=self.id,
                        message="GPU still lists processes of the previous run",
                        data={"pids": holding},
                    )
                return False
            await asyncio.sleep(GPU_RELEASE_POLL_S)

    async def _converge_stopped(self, inst: Instance, status: InstanceStatus) -> float:
        if status in (S.STOPPED, S.FAILED):
            return self.m.config.idle_s
        if status is S.STOPPING:
            await self._finish_stop(inst)
        else:
            await self._stop(inst, status, reason="stopped by request")
        return 0.0

    async def _stop(self, inst: Instance, status: InstanceStatus, *, reason: str) -> None:
        if status in WITHOUT_PROCESS:
            await self._apply(status, Event.STOP, reason=reason, mutate=self._end_run(None, ""))
            self.m.capacity_changed()
            return
        if await self._apply(status, Event.STOP, reason=reason):
            current = await self._load()
            if current is not None:
                await self._finish_stop(current)

    async def _finish_stop(self, inst: Instance) -> None:
        grace = self.stop_grace_s if self.stop_grace_s is not None else self.m.config.stop_grace_s
        self.stop_grace_s = None
        handle = RuntimeHandle.model_validate(inst.runtime_handle) if inst.runtime_handle else None
        info = ExitInfo(status="missing")
        if handle is not None:
            info = await self._stop_and_drain(handle, grace)
        await self._apply(
            S.STOPPING,
            Event.STOPPED,
            data={
                "exit_code": info.exit_code,
                "signal": info.signal,
                "forced": info.forced,
                "escaped_pids": info.escaped_pids,
            },
            mutate=self._end_run(handle, "stopped", info.exit_code, info.signal),
        )
        self.m.capacity_changed()
