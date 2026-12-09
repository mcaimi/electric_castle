"""Supervisor shell: control surface, loop, and state helpers."""

from __future__ import annotations

import asyncio
import contextlib
from typing import TYPE_CHECKING, Any

from sqlalchemy.ext.asyncio import AsyncSession

from electric_castle.controller.supervisor.common import Mutation, S, _reset_streak, log
from electric_castle.controller.supervisor.failure import _FailureMixin
from electric_castle.controller.supervisor.health import _HealthMixin
from electric_castle.controller.supervisor.schedule import _ScheduleMixin
from electric_castle.controller.supervisor.stop import _StopMixin
from electric_castle.db.models import Instance
from electric_castle.db.repo import EventRepo, ReservationRepo, RunRepo
from electric_castle.domain.runtime import RuntimeHandle
from electric_castle.domain.specs import HealthPolicy, InstanceSpec, RestartPolicy
from electric_castle.domain.status import (
    RESERVING,
    DesiredState,
    Event,
    InstanceStatus,
    next_status,
)

if TYPE_CHECKING:
    from electric_castle.controller.manager import InstanceManager


class Supervisor(_StopMixin, _ScheduleMixin, _HealthMixin, _FailureMixin):
    def __init__(self, manager: InstanceManager, instance_id: str) -> None:
        self.m = manager
        self.id = instance_id
        self.stop_grace_s: float | None = None
        self._wake = asyncio.Event()
        self._start_requested = False
        self._restart_requested = False
        self._lost_gpus: list[str] | None = None
        self._next_schedule_at = 0.0
        self._next_probe_at = 0.0
        self._probe_failures = 0
        self._next_log_check = 0.0
        self._task: asyncio.Task[None] | None = None
        self.deleted = False

    # -- control ----------------------------------------------------------------------------

    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name=f"supervisor-{self.id}")

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self.m.release_gate(self.id)

    def wake(self) -> None:
        self._wake.set()

    def request_start(self) -> None:
        self._start_requested = True
        self.wake()

    def request_restart(self) -> None:
        self._restart_requested = True
        self.wake()

    def request_gpu_lost(self, missing: list[str]) -> None:
        """Reserved GPUs disappeared from the inventory; handled on the supervisor's own loop."""
        self._lost_gpus = missing
        self.wake()

    def retry_scheduling(self) -> None:
        self._next_schedule_at = 0.0
        self.wake()

    async def _run(self) -> None:
        while True:
            self._wake.clear()
            try:
                delay = await self._step()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("supervisor step failed", instance_id=self.id)
                delay = self.m.config.schedule_retry_s
            if self.deleted:
                return
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout=max(delay, 0.0))

    # -- state helpers ----------------------------------------------------------------------

    def _transition(
        self,
        session: AsyncSession,
        inst: Instance,
        event: Event,
        *,
        reason: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        old = S(inst.status)
        new = next_status(old, event)
        now = self.m.now()
        inst.status = new
        inst.status_reason = reason
        inst.updated_at = now
        EventRepo(session).add(
            now,
            "instance.status",
            instance_id=self.id,
            from_status=old,
            to_status=new,
            message=reason,
            data={"event": event.value, **(data or {})},
        )
        log.info(
            "instance status changed",
            instance_id=self.id,
            name=inst.name,
            from_status=old.value,
            to_status=new.value,
            reason=reason,
        )

    async def _apply(
        self,
        expected: InstanceStatus,
        event: Event,
        *,
        reason: str | None = None,
        data: dict[str, Any] | None = None,
        mutate: Mutation | None = None,
    ) -> bool:
        """Apply a transition in its own transaction if the instance is still ``expected``."""
        async with self.m.sessionmaker.begin() as session:
            inst = await session.get(Instance, self.id)
            if inst is None or inst.status != expected:
                return False
            if mutate is not None:
                await mutate(inst, session)
            self._transition(session, inst, event, reason=reason, data=data)
        return True

    def _end_run(
        self,
        handle: RuntimeHandle | None,
        end_reason: str,
        exit_code: int | None = None,
        sig: int | None = None,
        *,
        release: bool = True,
    ) -> Mutation:
        """Close the run and forget the process; release the GPUs unless told otherwise."""

        async def mutate(inst: Instance, session: AsyncSession) -> None:
            if handle is not None:
                await RunRepo(session).finish(
                    self.id,
                    handle.run_no,
                    ended_at=self.m.now(),
                    end_reason=end_reason,
                    exit_code=exit_code,
                    signal=sig,
                )
            inst.runtime_handle = None
            inst.running_since = None
            if release:
                inst.backoff_until = None
                await ReservationRepo(session).release(self.id)

        return mutate

    async def _load(self) -> Instance | None:
        async with self.m.sessionmaker() as session:
            return await session.get(Instance, self.id)

    def _policies(self, inst: Instance) -> tuple[HealthPolicy, RestartPolicy]:
        return self.m.policies(InstanceSpec.model_validate(inst.spec))

    # -- reconcile --------------------------------------------------------------------------

    async def _step(self) -> float:
        inst = await self._load()
        if inst is None:
            self.deleted = True
            return 0.0
        status = S(inst.status)
        if status not in (S.SCHEDULED, S.STARTING):
            self.m.release_gate(self.id)
        start_requested, self._start_requested = self._start_requested, False
        restart_requested, self._restart_requested = self._restart_requested, False
        lost_gpus, self._lost_gpus = self._lost_gpus, None

        if lost_gpus and status in RESERVING and status is not S.STOPPING:
            await self.gpu_lost(lost_gpus)
            self.m.capacity_changed()
            return 0.0

        if inst.desired_state == DesiredState.STOPPED:
            return await self._converge_stopped(inst, status)

        if restart_requested:
            if status in (S.SCHEDULED, S.STARTING, S.RUNNING, S.UNHEALTHY, S.BACKOFF):
                await self._stop(inst, status, reason="restart requested")
                return 0.0
            start_requested = start_requested or status is S.FAILED

        match status:
            case S.STOPPED:
                await self._apply(S.STOPPED, Event.START, mutate=_reset_streak)
                return 0.0
            case S.FAILED:
                if start_requested:
                    await self._apply(S.FAILED, Event.START, mutate=_reset_streak)
                    return 0.0
                return self.m.config.idle_s
            case S.PENDING:
                return await self._schedule()
            case S.SCHEDULED:
                return await self._launch()
            case S.STARTING:
                return await self._check_starting(inst)
            case S.RUNNING:
                return await self._check_running(inst)
            case S.UNHEALTHY:
                await self._kill_unhealthy(inst)
                return 0.0
            case S.BACKOFF:
                return await self._check_backoff(inst)
            case S.STOPPING:
                await self._finish_stop(inst)
                return 0.0
