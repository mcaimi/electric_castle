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
from collections.abc import Awaitable, Callable, Iterable
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from electric_castle.agent.base import AgentError
from electric_castle.controller.ports import NoPortAvailable
from electric_castle.controller.restart import decide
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
from electric_castle.domain.specs import HealthPolicy, InstanceSpec, RestartPolicy
from electric_castle.domain.status import (
    RESERVING,
    WITHOUT_PROCESS,
    DesiredState,
    Event,
    InstanceStatus,
    next_status,
)

if TYPE_CHECKING:
    from electric_castle.controller.manager import InstanceManager

log = structlog.get_logger(__name__)

S = InstanceStatus
Mutation = Callable[[Instance, AsyncSession], Awaitable[None]]
GPU_RELEASE_POLL_S = 0.25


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
                self.m.stats.unschedulable += 1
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

        placement = _placement_from(reservations, index)
        # vLLM sizes its memory pool from the free memory it sees at startup, so only one
        # instance may be starting on a given GPU at a time.
        reason = self.m.try_gate(self.id, placement.gpu_uuids)
        if reason is not None:
            if inst.status_reason != reason:
                async with self.m.sessionmaker.begin() as session:
                    row = await session.get(Instance, self.id)
                    if row is not None and row.status == S.SCHEDULED:
                        row.status_reason = reason
            return self.m.config.tick_s

        spec = InstanceSpec.model_validate(inst.spec)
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
            self.m.stats.launch_failures += 1
            self.m.release_gate(self.id)
            await self._apply(
                S.SCHEDULED,
                Event.LAUNCH_FAILED,
                reason=f"launch failed: {exc}",
                mutate=self._end_run(None, ""),
            )
            self.m.capacity_changed()
            return 0.0

        recorded = await self._apply(
            S.SCHEDULED,
            Event.LAUNCHED,
            data={"run_no": run_no, "pid": handle.pid},
            mutate=self._record_run(handle, placement, inst.port),
        )
        if not recorded:  # deleted while launching
            await self.m.agent.stop(handle, 0)
            self.m.release_gate(self.id)
        return self.m.config.tick_s

    def _record_run(self, handle: RuntimeHandle, placement: Placement, port: int) -> Mutation:
        async def record(row: Instance, session: AsyncSession) -> None:
            row.runtime_handle = handle.model_dump(mode="json")
            row.run_count = handle.run_no
            session.add(
                InstanceRun(
                    instance_id=self.id,
                    run_no=handle.run_no,
                    pid=handle.pid,
                    port=port,
                    gpu_uuids=placement.gpu_uuids,
                    memory_fraction=placement.memory_fraction,
                    log_path=handle.log_path,
                    started_at=handle.started_at,
                )
            )

        return record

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

    async def _process_lost(
        self,
        expected: InstanceStatus,
        handle: RuntimeHandle,
        state: RuntimeState,
        *,
        during_downtime: bool = False,
    ) -> None:
        # Kill whatever is left of the tree (workers, escaped children) before deciding.
        info = await self._stop_and_drain(handle, 0)
        exit_code = state.exit_code if state.exit_code is not None else info.exit_code
        sig = state.signal if state.signal is not None else info.signal
        reason = describe_exit(state, exit_code, sig)
        if during_downtime:
            reason += " while the manager was down"
        await self._failure(
            expected,
            handle,
            reason=reason,
            end_reason="lost" if during_downtime else "exited",
            exit_code=exit_code,
            sig=sig,
            clean_exit=state.status == "exited" and exit_code == 0 and sig is None,
        )

    async def _failure(
        self,
        expected: InstanceStatus,
        handle: RuntimeHandle | None,
        *,
        reason: str,
        end_reason: str,
        exit_code: int | None,
        sig: int | None,
        clean_exit: bool = False,
        data: dict[str, Any] | None = None,
    ) -> None:
        """The process is gone. Apply the restart policy: back off and retry, or give up."""
        self.m.release_gate(self.id)
        inst = await self._load()
        if inst is None:
            return
        _, policy = self._policies(inst)
        now = self.m.now()
        decision = decide(
            policy,
            clean_exit=clean_exit,
            streak=inst.restart_streak,
            streak_started_at=inst.streak_started_at,
            now=now,
            rng=self.m.rng,
        )
        details = {
            "run_no": handle.run_no if handle else None,
            "exit_code": exit_code,
            "signal": sig,
            "end_reason": end_reason,
            **(data or {}),
        }
        end = self._end_run(handle, end_reason, exit_code, sig, release=not decision.restart)

        if decision.restart:
            delay, note = decision.delay_s, decision.note
            storm, storm_started = self.m.note_automatic_restart()
            if storm and delay < self.m.config.storm_backoff_s:
                delay = self.m.config.storm_backoff_s
                note += f"; node-wide restart storm, delayed to {delay:g}s"

            async def back_off(row: Instance, session: AsyncSession) -> None:
                await end(row, session)
                row.restart_count += 1
                row.restart_streak = decision.streak
                row.streak_started_at = decision.streak_started_at
                row.backoff_until = now + timedelta(seconds=delay)
                if storm_started:
                    EventRepo(session).add(
                        now,
                        "node.restart_storm",
                        message="too many automatic restarts; delaying further restarts",
                        data={
                            "restarts": self.m.config.storm_restarts,
                            "window_s": self.m.config.storm_window_s,
                            "backoff_s": self.m.config.storm_backoff_s,
                        },
                    )

            await self._apply(
                expected,
                Event.RETRY_LATER,
                reason=f"{reason}; {note}",
                data={**details, "delay_s": round(delay, 3), "storm": storm},
                mutate=back_off,
            )
            return

        async def give_up(row: Instance, session: AsyncSession) -> None:
            await end(row, session)
            row.restart_streak = decision.streak
            row.streak_started_at = decision.streak_started_at

        note = "" if policy.policy == "never" else f"; {decision.note}"
        await self._apply(
            expected, Event.GIVE_UP, reason=f"{reason}{note}", data=details, mutate=give_up
        )
        self.m.capacity_changed()

    # -- startup reconciliation -------------------------------------------------------------

    async def recover(self) -> None:
        """Called once before the loop starts: settle processes that died while we were down."""
        inst = await self._load()
        if inst is None or not inst.runtime_handle:
            return
        status = S(inst.status)
        if status not in (S.STARTING, S.RUNNING, S.UNHEALTHY):
            return
        handle = RuntimeHandle.model_validate(inst.runtime_handle)
        state = await self.m.agent.inspect(handle)
        if state.status != "running":
            await self._process_lost(status, handle, state, during_downtime=True)

    async def gpu_lost(self, missing: list[str]) -> None:
        inst = await self._load()
        if inst is None:
            return
        handle = RuntimeHandle.model_validate(inst.runtime_handle) if inst.runtime_handle else None
        info = ExitInfo(status="missing")
        if handle is not None:
            info = await self.m.agent.stop(handle, 0)
        await self._apply(
            S(inst.status),
            Event.GPU_LOST,
            reason=f"GPU(s) no longer present: {', '.join(missing)}",
            data={"gpus": missing},
            mutate=self._end_run(handle, "gpu_missing", info.exit_code, info.signal),
        )

    async def adopt(self, handle: RuntimeHandle) -> bool:
        """Take over a process launched for this instance whose launch was never recorded."""
        async with self.m.sessionmaker() as session:
            inst = await session.get(Instance, self.id)
            if inst is None or inst.port is None:
                return False
            reservations = await ReservationRepo(session).for_instance(self.id)
            index = {g.uuid: g.index for g in await GpuRepo(session).list_all()}
        if not reservations:
            return False
        placement = _placement_from(reservations, index)
        return await self._apply(
            S.SCHEDULED,
            Event.LAUNCHED,
            reason=None,
            data={"run_no": handle.run_no, "pid": handle.pid, "adopted": True},
            mutate=self._record_run(handle, placement, inst.port),
        )


async def _reset_streak(row: Instance, _session: AsyncSession) -> None:
    row.restart_streak = 0
    row.streak_started_at = None
    row.backoff_until = None


def _placement_from(reservations: list[GpuReservation], index: dict[str, int]) -> Placement:
    ordered = sorted(reservations, key=lambda r: index.get(r.gpu_uuid, 1 << 30))
    return Placement(
        gpu_uuids=[r.gpu_uuid for r in ordered],
        memory_fraction=ordered[0].memory_fraction,
        exclusive=ordered[0].exclusive,
        tensor_parallel_size=len(ordered),
    )
