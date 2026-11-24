"""Instance lifecycle and dry-run scheduling."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from electric_castle.api.auth import scoped
from electric_castle.api.deps import ManagerDep, SessionDep
from electric_castle.api.errors import ApiError, ErrorResponse
from electric_castle.api.routers.events import EventList, event_view
from electric_castle.controller.manager import InstanceManager
from electric_castle.controller.scheduler import Unschedulable
from electric_castle.db.models import GpuReservation, Instance, InstanceRun
from electric_castle.db.repo import EventRepo, GpuRepo, InstanceRepo, ReservationRepo, RunRepo
from electric_castle.domain.metrics import InstanceMetrics
from electric_castle.domain.specs import GpuRequest, InstanceSpec, InstanceSpecPatch
from electric_castle.domain.status import WITH_PROCESS, DesiredState, InstanceStatus
from electric_castle.metrics.collector import MetricsCollector

router = APIRouter(tags=["instances"])
scheduling = APIRouter(prefix="/scheduling", tags=["scheduling"])

NOT_FOUND: dict[int | str, dict[str, Any]] = {
    404: {"model": ErrorResponse, "description": "Unknown instance"}
}
READ = scoped("read")
WRITE = scoped("write")
RefPath = Annotated[str, "Instance id or name"]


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


async def _view(session: AsyncSession, manager: InstanceManager, instance_id: str) -> InstanceView:
    session.expire_all()
    inst = await manager.resolve(session, instance_id)
    return (await build_views(session, manager, [inst]))[0]


@router.post(
    "/instances",
    name="create",
    status_code=201,
    summary="Create an instance",
    **WRITE,
    responses={409: {"model": ErrorResponse, "description": "Name taken"}},
)
async def create_instance(
    spec: InstanceSpec,
    session: SessionDep,
    manager: ManagerDep,
    response: Response,
    start: Annotated[bool, Query(description="Start immediately.")] = True,
) -> InstanceView:
    inst = await manager.create(spec, start=start)
    response.headers["Location"] = f"/api/v1/instances/{inst.id}"
    return await _view(session, manager, inst.id)


@router.get("/instances", name="list", summary="List instances", **READ)
async def list_instances(
    session: SessionDep,
    manager: ManagerDep,
    status: InstanceStatus | None = None,
    model: str | None = None,
) -> InstanceList:
    rows = await InstanceRepo(session).list_all(status=status, model=model)
    return InstanceList(items=await build_views(session, manager, rows))


@router.get(
    "/instances/{ref}",
    name="get",
    summary="Get an instance",
    **READ,
    responses=NOT_FOUND,
)
async def get_instance(ref: RefPath, session: SessionDep, manager: ManagerDep) -> InstanceView:
    return await _view(session, manager, ref)


@router.patch(
    "/instances/{ref}",
    name="update",
    summary="Update an instance spec",
    description="Bumps the generation. A scheduled or running instance restarts to apply it.",
    **WRITE,
    responses=NOT_FOUND,
)
async def update_instance(
    ref: RefPath, patch: InstanceSpecPatch, session: SessionDep, manager: ManagerDep
) -> InstanceView:
    inst = await manager.update(ref, patch)
    return await _view(session, manager, inst.id)


@router.delete(
    "/instances/{ref}",
    name="delete",
    status_code=204,
    summary="Stop and delete an instance",
    **WRITE,
    responses={**NOT_FOUND, 409: {"model": ErrorResponse, "description": "Did not stop in time"}},
)
async def delete_instance(
    ref: RefPath,
    manager: ManagerDep,
    force: Annotated[bool, Query(description="Kill without a grace period.")] = False,
) -> Response:
    await manager.delete(ref, force=force)
    return Response(status_code=204)


@router.post(
    "/instances/{ref}/start",
    name="start",
    status_code=202,
    summary="Start an instance",
    **WRITE,
    responses=NOT_FOUND,
)
async def start_instance(ref: RefPath, session: SessionDep, manager: ManagerDep) -> InstanceView:
    inst = await manager.request_start(ref)
    return await _view(session, manager, inst.id)


@router.post(
    "/instances/{ref}/stop",
    name="stop",
    status_code=202,
    summary="Stop an instance",
    **WRITE,
    responses=NOT_FOUND,
)
async def stop_instance(
    ref: RefPath,
    session: SessionDep,
    manager: ManagerDep,
    grace_s: Annotated[float | None, Query(ge=0, le=3600)] = None,
) -> InstanceView:
    inst = await manager.request_stop(ref, grace_s)
    return await _view(session, manager, inst.id)


@router.post(
    "/instances/{ref}/restart",
    name="restart",
    status_code=202,
    summary="Restart an instance",
    **WRITE,
    responses=NOT_FOUND,
)
async def restart_instance(ref: RefPath, session: SessionDep, manager: ManagerDep) -> InstanceView:
    inst = await manager.request_restart(ref)
    return await _view(session, manager, inst.id)


@router.get(
    "/instances/{ref}/runs",
    name="runs",
    summary="Run history",
    **READ,
    responses=NOT_FOUND,
)
async def instance_runs(ref: RefPath, session: SessionDep, manager: ManagerDep) -> RunList:
    inst = await manager.resolve(session, ref)
    return RunList(items=[run_view(r) for r in await RunRepo(session).list_for(inst.id)])


@router.get(
    "/instances/{ref}/events",
    name="events",
    summary="Events of an instance",
    **READ,
    responses=NOT_FOUND,
)
async def instance_events(
    ref: RefPath,
    session: SessionDep,
    manager: ManagerDep,
    after_id: int | None = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
) -> EventList:
    inst = await manager.resolve(session, ref)
    rows = await EventRepo(session).list_events(instance_id=inst.id, after_id=after_id, limit=limit)
    return EventList(items=[event_view(e) for e in rows])


class LogView(BaseModel):
    run_no: int | None = Field(description="Run the lines belong to; null before the first run.")
    lines: list[str]


@router.get(
    "/instances/{ref}/logs",
    name="logs",
    summary="Process output of a run",
    description="Defaults to the latest run. Logs of old runs are pruned after a while.",
    **READ,
    responses=NOT_FOUND,
)
async def instance_logs(
    ref: RefPath,
    session: SessionDep,
    manager: ManagerDep,
    tail: Annotated[int, Query(ge=1, le=10_000)] = 200,
    run: Annotated[int | None, Query(ge=1)] = None,
) -> LogView:
    inst = await manager.resolve(session, ref)
    run_no = run or inst.run_count
    if run_no == 0:
        return LogView(run_no=None, lines=[])
    if run_no > inst.run_count:
        raise ApiError(404, "run_not_found", f"instance has no run {run_no}", {"run": run_no})
    return LogView(run_no=run_no, lines=await manager.agent.read_logs(inst.id, run_no, tail))


@router.get(
    "/instances/{ref}/metrics",
    name="metrics",
    summary="Resource and serving metrics",
    description=(
        "Latest measurement of the process tree (RSS, CPU, GPU memory) and of vLLM's own "
        "metrics. Fields are null while the instance has no process."
    ),
    **READ,
    responses=NOT_FOUND,
)
async def instance_metrics(
    ref: RefPath, request: Request, session: SessionDep, manager: ManagerDep
) -> InstanceMetrics:
    inst = await manager.resolve(session, ref)
    collector: MetricsCollector = request.app.state.metrics_collector
    measured = collector.cache.metrics.get(inst.id)
    if measured is not None and inst.status in WITH_PROCESS:
        return measured
    return InstanceMetrics(
        instance_id=inst.id,
        name=inst.name,
        model=str(inst.spec.get("model", "")),
        status=inst.status,
    )


class PlannedPlacement(BaseModel):
    gpus: list[ReservedGpu]
    memory_fraction: float
    exclusive: bool
    tensor_parallel_size: int


class PlanResult(BaseModel):
    schedulable: bool
    placement: PlannedPlacement | None = None
    reason: str | None = None


@scheduling.post(
    "/plan",
    name="plan",
    summary="Dry-run placement",
    description="Where a GPU request would be placed right now. Reserves nothing.",
    **READ,
)
async def plan_placement(
    request: GpuRequest, session: SessionDep, manager: ManagerDep
) -> PlanResult:
    result = await manager.plan(request)
    if isinstance(result, Unschedulable):
        return PlanResult(schedulable=False, reason=result.reason)
    index = {g.uuid: g.index for g in await GpuRepo(session).list_all()}
    return PlanResult(
        schedulable=True,
        placement=PlannedPlacement(
            gpus=[
                ReservedGpu(uuid=u, index=index.get(u), memory_fraction=result.memory_fraction)
                for u in result.gpu_uuids
            ],
            memory_fraction=result.memory_fraction,
            exclusive=result.exclusive,
            tensor_parallel_size=result.tensor_parallel_size,
        ),
    )
