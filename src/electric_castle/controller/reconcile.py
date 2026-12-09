"""Startup and inventory reconciliation helpers for InstanceManager."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from datetime import datetime
from typing import TYPE_CHECKING

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from electric_castle.agent.base import NodeAgent
from electric_castle.db.models import Instance
from electric_castle.db.repo import EventRepo, GpuRepo, InstanceRepo, ReservationRepo
from electric_castle.domain.runtime import RuntimeHandle
from electric_castle.domain.status import RESERVING, DesiredState, InstanceStatus

if TYPE_CHECKING:
    from electric_castle.controller.manager import ManagerConfig
    from electric_castle.controller.supervisor import Supervisor

log = structlog.get_logger(__name__)


class Reconciler:
    def __init__(
        self,
        *,
        sessionmaker: async_sessionmaker[AsyncSession],
        agent: NodeAgent,
        config: ManagerConfig,
        supervisors: dict[str, Supervisor],
        clock: Callable[[], datetime],
    ) -> None:
        self.sessionmaker = sessionmaker
        self.agent = agent
        self.config = config
        self.supervisors = supervisors
        self.now = clock

    async def instances_on_missing_gpus(self) -> dict[str, list[str]]:
        async with self.sessionmaker() as session:
            present = {g.uuid for g in await GpuRepo(session).list_all() if g.present}
            affected: dict[str, list[str]] = defaultdict(list)
            for inst in await InstanceRepo(session).list_all():
                if inst.status not in RESERVING or inst.status == InstanceStatus.STOPPING:
                    continue
                for r in await ReservationRepo(session).for_instance(inst.id):
                    if r.gpu_uuid not in present:
                        affected[inst.id].append(r.gpu_uuid)
        return {instance_id: sorted(missing) for instance_id, missing in affected.items()}

    async def fail_instances_on_missing_gpus(self) -> None:
        for instance_id, missing in (await self.instances_on_missing_gpus()).items():
            log.warning("instance placed on missing GPUs", instance_id=instance_id, gpus=missing)
            await self.supervisors[instance_id].gpu_lost(missing)

    async def request_gpu_lost_for_missing(self) -> None:
        for instance_id, missing in (await self.instances_on_missing_gpus()).items():
            if (supervisor := self.supervisors.get(instance_id)) is not None:
                log.warning(
                    "instance placed on missing GPUs", instance_id=instance_id, gpus=missing
                )
                supervisor.request_gpu_lost(missing)

    async def handle_orphans(self) -> None:
        """Deal with marked processes that no instance claims, per ``orphan_policy``."""
        handles = await self.agent.discover()
        async with self.sessionmaker() as session:
            instances = {i.id: i for i in await InstanceRepo(session).list_all()}
        claimed = {i.runtime_handle["launch_token"] for i in instances.values() if i.runtime_handle}
        policy = self.config.orphan_policy
        for handle in handles:
            if handle.launch_token in claimed:
                continue
            inst = instances.get(handle.instance_id)
            if policy == "ignore":
                await self._orphan_event("orphan.ignored", handle, "left running")
                log.warning(
                    "orphan process left running", pid=handle.pid, instance_id=inst and inst.id
                )
                continue
            if (
                policy == "adopt"
                and inst is not None
                and self._adoptable(inst, handle)
                and await self.supervisors[inst.id].adopt(handle)
            ):
                await self._orphan_event("orphan.adopted", handle, "launch recovered")
                log.info("orphan adopted", pid=handle.pid, instance_id=inst.id)
                continue
            info = await self.agent.stop(handle, min(self.config.stop_grace_s, 10.0))
            await self._orphan_event(
                "orphan.killed", handle, "not claimed by any instance", forced=info.forced
            )
            log.warning("orphan process killed", pid=handle.pid, instance_id=handle.instance_id)

    @staticmethod
    def _adoptable(inst: Instance, handle: RuntimeHandle) -> bool:
        """Only the launch the manager crashed before recording: same run, same port."""
        argv = handle.argv
        port_ok = any(
            a == "--port" and i + 1 < len(argv) and argv[i + 1] == str(inst.port)
            for i, a in enumerate(argv)
        )
        return (
            inst.status == InstanceStatus.SCHEDULED
            and inst.desired_state == DesiredState.RUNNING
            and inst.runtime_handle is None
            and handle.run_no == inst.run_count + 1
            and port_ok
        )

    async def _orphan_event(
        self, kind: str, handle: RuntimeHandle, message: str, **data: object
    ) -> None:
        async with self.sessionmaker.begin() as session:
            EventRepo(session).add(
                self.now(),
                kind,
                instance_id=handle.instance_id,
                message=message,
                data={"pid": handle.pid, "run_no": handle.run_no, **data},
            )
