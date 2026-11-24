"""Per-instance reconcile loop.

One asyncio task per instance compares the desired state with what is actually happening and
moves the instance through the lifecycle. The supervisor is the only writer of ``status``; API
calls change ``desired_state`` or set request flags and wake it up.
"""

from __future__ import annotations

import asyncio
import contextlib
import signal as signals
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from electric_castle.agent.base import AgentError
from electric_castle.controller.ports import NoPortAvailable
from electric_castle.controller.scheduler import Unschedulable, place
from electric_castle.db.models import GpuReservation, Instance, InstanceRun
from electric_castle.db.repo import EventRepo, GpuRepo, ReservationRepo, RunRepo
from electric_castle.domain.runtime import (
    ExitInfo,
    LaunchRequest,
    Placement,
    RuntimeHandle,
    RuntimeState,
)
from electric_castle.domain.specs import InstanceSpec
from electric_castle.domain.status import DesiredState, Event, InstanceStatus, next_status

if TYPE_CHECKING:
    from electric_castle.controller.manager import InstanceManager

log = structlog.get_logger(__name__)

S = InstanceStatus
Mutation = Callable[[Instance, AsyncSession], Awaitable[None]]


def describe_exit(state: RuntimeState, exit_code: int | None, sig: int | None) -> str:
    if state.status == "missing":
        return "process disappeared"
    if state.status == "mismatch":
        return "process identity mismatch (PID reused)"
    if sig is not None:
        try:
            name = signals.Signals(sig).name
        except ValueError:
            name = str(sig)
        return f"process killed by signal {name}"
    if exit_code is not None:
        return f"process exited with code {exit_code}"
    return "process exited"


class Supervisor:
    def __init__(self, manager: InstanceManager, instance_id: str) -> None:
        self.m = manager
        self.id = instance_id
        self.stop_grace_s: float | None = None
        self._wake = asyncio.Event()
        self._start_requested = False
        self._restart_requested = False
        self._next_schedule_at = 0.0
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

    def wake(self) -> None:
        self._wake.set()

    def request_start(self) -> None:
        self._start_requested = True
        self.wake()

    def request_restart(self) -> None:
        self._restart_requested = True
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
                await asyncio.wait_for(self._wake.wait(), timeout=delay)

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
    ) -> Mutation:
        """Close the run, forget the process and release the GPUs."""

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
            await ReservationRepo(session).release(self.id)

        return mutate

    async def _load(self) -> Instance | None:
        async with self.m.sessionmaker() as session:
            return await session.get(Instance, self.id)

    # -- reconcile --------------------------------------------------------------------------

    async def _step(self) -> float:
        inst = await self._load()
        if inst is None:
            self.deleted = True
            return 0.0
        status = S(inst.status)
        start_requested, self._start_requested = self._start_requested, False
        restart_requested, self._restart_requested = self._restart_requested, False

        if inst.desired_state == DesiredState.STOPPED:
            return await self._converge_stopped(inst, status)

        if restart_requested:
            if status in (S.SCHEDULED, S.STARTING, S.RUNNING):
                await self._stop(inst, status, reason="restart requested")
                return 0.0
            start_requested = start_requested or status is S.FAILED

        match status:
            case S.STOPPED:
                await self._apply(S.STOPPED, Event.START)
                return 0.0
            case S.FAILED:
                if start_requested:
                    await self._apply(S.FAILED, Event.START)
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
            case S.STOPPING:
                await self._finish_stop(inst)
                return 0.0

    async def _converge_stopped(self, inst: Instance, status: InstanceStatus) -> float:
        match status:
            case S.PENDING | S.SCHEDULED:
                await self._apply(
                    status, Event.STOP, reason="stopped by request", mutate=self._end_run(None, "")
                )
                self.m.capacity_changed()
                return 0.0
            case S.STARTING | S.RUNNING:
                await self._stop(inst, status, reason="stopped by request")
                return 0.0
            case S.STOPPING:
                await self._finish_stop(inst)
                return 0.0
            case _:
                return self.m.config.idle_s

    async def _stop(self, inst: Instance, status: InstanceStatus, *, reason: str) -> None:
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
            info = await self.m.agent.stop(handle, grace)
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

    async def _schedule(self) -> float:
        cfg = self.m.config
        wait = self._next_schedule_at - time.monotonic()
        if wait > 0:
            return wait
        async with self.m.scheduler_lock, self.m.sessionmaker.begin() as session:
            inst = await session.get(Instance, self.id)
            if inst is None or inst.status != S.PENDING or inst.desired_state != "running":
                return 0.0
            spec = InstanceSpec.model_validate(inst.spec)
            result: Placement | Unschedulable = place(
                spec.gpu, await self.m.capacities(session), cfg.scheduling
            )
            port = None
            if isinstance(result, Placement):
                try:
                    port = await self.m.allocate_port(session, inst.port)
                except NoPortAvailable as exc:
                    result = Unschedulable(str(exc))

            if isinstance(result, Unschedulable):
                if inst.status_reason != result.reason:
                    now = self.m.now()
                    inst.status_reason = result.reason
                    inst.updated_at = now
                    EventRepo(session).add(
                        now, "instance.unschedulable", instance_id=self.id, message=result.reason
                    )
                    log.info("instance unschedulable", instance_id=self.id, reason=result.reason)
                self._next_schedule_at = time.monotonic() + cfg.schedule_retry_s
                return cfg.schedule_retry_s

            await ReservationRepo(session).replace(self.id, result)
            inst.port = port
            self._transition(
                session,
                inst,
                Event.PLACED,
                data={"placement": result.model_dump(), "port": port},
            )
        return 0.0

    async def _launch(self) -> float:
        async with self.m.sessionmaker() as session:
            inst = await session.get(Instance, self.id)
            if inst is None or inst.status != S.SCHEDULED:
                return 0.0
            reservations = await ReservationRepo(session).for_instance(self.id)
            index = {g.uuid: g.index for g in await GpuRepo(session).list_all()}
        if not reservations or inst.port is None:
            await self._apply(
                S.SCHEDULED,
                Event.LAUNCH_FAILED,
                reason="launch failed: placement lost",
                mutate=self._end_run(None, ""),
            )
            return 0.0

        spec = InstanceSpec.model_validate(inst.spec)
        placement = _placement_from(reservations, index)
        run_no = inst.run_count + 1
        request = LaunchRequest(
            instance_id=self.id,
            run_no=run_no,
            port=inst.port,
            profile=spec.runtime_profile,
            model=spec.model,
            served_model_name=spec.served_model_name,
            max_model_len=spec.max_model_len,
            dtype=spec.dtype,
            extra_args=spec.extra_args,
            extra_env=spec.extra_env,
            placement=placement,
        )
        try:
            handle = await self.m.agent.launch(request)
        except AgentError as exc:
            await self._apply(
                S.SCHEDULED,
                Event.LAUNCH_FAILED,
                reason=f"launch failed: {exc}",
                mutate=self._end_run(None, ""),
            )
            self.m.capacity_changed()
            return 0.0

        port = inst.port

        async def record(row: Instance, session: AsyncSession) -> None:
            row.runtime_handle = handle.model_dump(mode="json")
            row.run_count = run_no
            session.add(
                InstanceRun(
                    instance_id=self.id,
                    run_no=run_no,
                    pid=handle.pid,
                    port=port,
                    gpu_uuids=placement.gpu_uuids,
                    memory_fraction=placement.memory_fraction,
                    log_path=handle.log_path,
                    started_at=handle.started_at,
                )
            )

        recorded = await self._apply(
            S.SCHEDULED,
            Event.LAUNCHED,
            data={"run_no": run_no, "pid": handle.pid},
            mutate=record,
        )
        if not recorded:  # deleted while launching
            await self.m.agent.stop(handle, 0)
        return self.m.config.tick_s

    async def _check_starting(self, inst: Instance) -> float:
        cfg = self.m.config
        handle = RuntimeHandle.model_validate(inst.runtime_handle)
        state = await self.m.agent.inspect(handle)
        if state.status != "running":
            await self._process_lost(S.STARTING, handle, state)
            return 0.0
        assert inst.port is not None
        health = await self.m.agent.probe_health(inst.port, cfg.health_timeout_s)
        if health.ok:
            await self._apply(S.STARTING, Event.HEALTHY, data={"run_no": handle.run_no})
            return cfg.tick_s
        elapsed = (self.m.now() - handle.started_at).total_seconds()
        if elapsed > cfg.startup_timeout_s:
            info = await self.m.agent.stop(handle, cfg.stop_grace_s)
            await self._apply(
                S.STARTING,
                Event.STARTUP_TIMEOUT,
                reason=f"not healthy within {cfg.startup_timeout_s:g}s",
                data={"last_probe": health.model_dump()},
                mutate=self._end_run(handle, "startup_timeout", info.exit_code, info.signal),
            )
            self.m.capacity_changed()
            return 0.0
        return cfg.tick_s

    async def _check_running(self, inst: Instance) -> float:
        handle = RuntimeHandle.model_validate(inst.runtime_handle)
        state = await self.m.agent.inspect(handle)
        if state.status != "running":
            await self._process_lost(S.RUNNING, handle, state)
            return 0.0
        return self.m.config.tick_s

    async def _process_lost(
        self, expected: InstanceStatus, handle: RuntimeHandle, state: RuntimeState
    ) -> None:
        # Kill whatever is left of the tree (workers, escaped children) before releasing GPUs.
        info = await self.m.agent.stop(handle, 0)
        exit_code = state.exit_code if state.exit_code is not None else info.exit_code
        sig = state.signal if state.signal is not None else info.signal
        reason = describe_exit(state, exit_code, sig)
        await self._apply(
            expected,
            Event.EXITED,
            reason=reason,
            data={"run_no": handle.run_no, "exit_code": exit_code, "signal": sig},
            mutate=self._end_run(handle, "exited", exit_code, sig),
        )
        self.m.capacity_changed()


def _placement_from(reservations: list[GpuReservation], index: dict[str, int]) -> Placement:
    ordered = sorted(reservations, key=lambda r: index.get(r.gpu_uuid, 1 << 30))
    return Placement(
        gpu_uuids=[r.gpu_uuid for r in ordered],
        memory_fraction=ordered[0].memory_fraction,
        exclusive=ordered[0].exclusive,
        tensor_parallel_size=len(ordered),
    )
