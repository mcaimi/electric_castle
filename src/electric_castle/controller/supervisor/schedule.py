"""Scheduling and launch paths for the supervisor."""

from __future__ import annotations

import time

from sqlalchemy.ext.asyncio import AsyncSession

from electric_castle.agent.base import AgentError
from electric_castle.controller.ports import NoPortAvailable
from electric_castle.controller.scheduler import Unschedulable, place
from electric_castle.controller.supervisor.common import Mutation, S, _SupervisorMixinBase, log
from electric_castle.db.models import GpuReservation, Instance, InstanceRun
from electric_castle.db.repo import EventRepo, GpuRepo, ReservationRepo
from electric_castle.domain.runtime import LaunchRequest, Placement, RuntimeHandle
from electric_castle.domain.specs import InstanceSpec
from electric_castle.domain.status import Event


def _placement_from(reservations: list[GpuReservation], index: dict[str, int]) -> Placement:
    ordered = sorted(reservations, key=lambda r: index.get(r.gpu_uuid, 1 << 30))
    return Placement(
        gpu_uuids=[r.gpu_uuid for r in ordered],
        memory_fraction=ordered[0].memory_fraction,
        exclusive=ordered[0].exclusive,
        tensor_parallel_size=len(ordered),
    )


class _ScheduleMixin(_SupervisorMixinBase):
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
