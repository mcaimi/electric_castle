"""Instance and scheduling response models."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from electric_castle.controller.manager import InstanceManager
from electric_castle.db.models import GpuReservation, Instance, InstanceRun
from electric_castle.db.repo import GpuRepo, ReservationRepo, RunRepo
from electric_castle.domain.specs import InstanceSpec
from electric_castle.domain.status import DesiredState, InstanceStatus


class ReservedGpu(BaseModel):
    uuid: str
    index: int | None
    memory_fraction: float


class PlacementView(BaseModel):
    gpus: list[ReservedGpu]
    memory_fraction: float = Field(description="--gpu-memory-utilization passed to vLLM.")
    exclusive: bool
    tensor_parallel_size: int


class RunView(BaseModel):
    run_no: int
    pid: int
    port: int
    gpu_uuids: list[str]
    memory_fraction: float
    log_path: str
    started_at: datetime
    ended_at: datetime | None
    exit_code: int | None
    signal: int | None
    end_reason: str | None


class InstanceView(BaseModel):
    id: str
    name: str
    node_id: str
    status: InstanceStatus
    status_reason: str | None
    desired_state: DesiredState
    generation: int
    spec: InstanceSpec
    port: int | None
    endpoint: str | None = Field(description="OpenAI-compatible base URL.")
    placement: PlacementView | None
    run_count: int
    last_run: RunView | None
    restart_count: int = Field(description="Automatic restarts since creation.")
    restart_streak: int = Field(description="Restarts in the current restart window.")
    backoff_until: datetime | None = Field(description="Next relaunch while in backoff.")
    running_since: datetime | None
    created_at: datetime
    updated_at: datetime


class InstanceList(BaseModel):
    items: list[InstanceView]


class RunList(BaseModel):
    items: list[RunView]


class LogView(BaseModel):
    run_no: int | None = Field(description="Run the lines belong to; null before the first run.")
    lines: list[str]


class PlannedPlacement(BaseModel):
    gpus: list[ReservedGpu]
    memory_fraction: float
    exclusive: bool
    tensor_parallel_size: int


class PlanResult(BaseModel):
    schedulable: bool
    placement: PlannedPlacement | None = None
    reason: str | None = None


def run_view(run: InstanceRun) -> RunView:
    return RunView(
        run_no=run.run_no,
        pid=run.pid,
        port=run.port,
        gpu_uuids=run.gpu_uuids,
        memory_fraction=run.memory_fraction,
        log_path=run.log_path,
        started_at=run.started_at,
        ended_at=run.ended_at,
        exit_code=run.exit_code,
        signal=run.signal,
        end_reason=run.end_reason,
    )


async def build_views(
    session: AsyncSession, manager: InstanceManager, instances: list[Instance]
) -> list[InstanceView]:
    index = {g.uuid: g.index for g in await GpuRepo(session).list_all()}
    reservations = ReservationRepo(session)
    runs = RunRepo(session)
    host = manager.agent.endpoint_host()
    views = []
    for inst in instances:
        held: list[GpuReservation] = await reservations.for_instance(inst.id)
        held.sort(key=lambda r: index.get(r.gpu_uuid, 1 << 30))
        placement = None
        if held:
            placement = PlacementView(
                gpus=[
                    ReservedGpu(
                        uuid=r.gpu_uuid,
                        index=index.get(r.gpu_uuid),
                        memory_fraction=r.memory_fraction,
                    )
                    for r in held
                ],
                memory_fraction=held[0].memory_fraction,
                exclusive=held[0].exclusive,
                tensor_parallel_size=len(held),
            )
        last = await runs.get(inst.id, inst.run_count) if inst.run_count else None
        views.append(
            InstanceView(
                id=inst.id,
                name=inst.name,
                node_id=inst.node_id,
                status=InstanceStatus(inst.status),
                status_reason=inst.status_reason,
                desired_state=DesiredState(inst.desired_state),
                generation=inst.generation,
                spec=InstanceSpec.model_validate(inst.spec),
                port=inst.port,
                endpoint=f"http://{host}:{inst.port}/v1" if inst.port else None,
                placement=placement,
                run_count=inst.run_count,
                last_run=run_view(last) if last else None,
                restart_count=inst.restart_count,
                restart_streak=inst.restart_streak,
                backoff_until=inst.backoff_until,
                running_since=inst.running_since,
                created_at=inst.created_at,
                updated_at=inst.updated_at,
            )
        )
    return views


async def instance_view(
    session: AsyncSession, manager: InstanceManager, instance_id: str
) -> InstanceView:
    session.expire_all()
    inst = await manager.resolve(session, instance_id)
    return (await build_views(session, manager, [inst]))[0]
