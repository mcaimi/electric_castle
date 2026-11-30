"""GPU inventory and telemetry."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, cast

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field

from electric_castle.api.auth import scoped
from electric_castle.api.deps import SessionDep, TelemetryDep
from electric_castle.api.errors import ApiError, ErrorResponse
from electric_castle.controller.inventory import InventorySync
from electric_castle.db.models import Gpu
from electric_castle.db.repo import GpuRepo, ReservationRepo, ReservationView
from electric_castle.domain.gpu import DeviceKind, GpuSample
from electric_castle.gpu.base import GpuProviderError
from electric_castle.metrics.collector import MetricsCollector, foreign_memory
from electric_castle.metrics.gpu_sampler import GpuTelemetry

router = APIRouter(prefix="/gpus", tags=["gpus"])


class GpuTelemetryView(BaseModel):
    sampled_at: datetime
    memory_used_bytes: int
    memory_total_bytes: int
    memory_used_ratio: float
    utilization_ratio: float | None
    power_watts: float | None
    temperature_celsius: float | None

    @classmethod
    def from_sample(cls, s: GpuSample) -> GpuTelemetryView:
        return cls(
            sampled_at=s.sampled_at,
            memory_used_bytes=s.memory_used_bytes,
            memory_total_bytes=s.memory_total_bytes,
            memory_used_ratio=round(s.memory_used_ratio, 6),
            utilization_ratio=s.utilization_ratio,
            power_watts=s.power_watts,
            temperature_celsius=s.temperature_celsius,
        )


class GpuProcessView(BaseModel):
    pid: int
    used_bytes: int | None = Field(description="Null when the driver cannot attribute memory.")


class GpuReservationView(BaseModel):
    instance_id: str
    instance_name: str
    memory_fraction: float
    exclusive: bool


class GpuView(BaseModel):
    uuid: str
    node_id: str
    index: int
    vendor: str
    name: str
    pci_bus_id: str
    memory_total_bytes: int
    mig_enabled: bool = Field(description="The GPU is in MIG mode; its slices are listed apart.")
    kind: DeviceKind = Field(description="`gpu` for a physical GPU, `mig` for a MIG slice.")
    parent_uuid: str | None = Field(description="For a MIG slice, the GPU it belongs to.")
    mig_profile: str | None = Field(description='For a MIG slice, its profile ("3g.40gb").')
    present: bool = Field(
        description="False when the GPU was not detected at the last inventory sync."
    )
    first_seen: datetime
    last_seen: datetime
    reserved_fraction: float = Field(description="Sum of memory fractions reserved by instances.")
    foreign_memory_bytes: int | None = Field(
        description="Used by processes not managed here; null when not attributable."
    )
    reservations: list[GpuReservationView]
    telemetry: GpuTelemetryView | None
    processes: list[GpuProcessView]


class GpuList(BaseModel):
    items: list[GpuView]


def _view(
    row: Gpu,
    telemetry: GpuTelemetry,
    reservations: list[ReservationView],
    foreign: dict[str, int | None],
) -> GpuView:
    sample = telemetry.sample_for(row.uuid) if row.present else None
    procs = telemetry.processes_for(row.uuid) if row.present else []
    return GpuView(
        uuid=row.uuid,
        node_id=row.node_id,
        index=row.index,
        vendor=row.vendor,
        name=row.name,
        pci_bus_id=row.pci_bus_id,
        memory_total_bytes=row.memory_total_bytes,
        mig_enabled=row.mig_enabled,
        kind=cast(DeviceKind, row.kind),
        parent_uuid=row.parent_uuid,
        mig_profile=row.mig_profile,
        present=row.present,
        first_seen=row.first_seen,
        last_seen=row.last_seen,
        reserved_fraction=round(sum(r.memory_fraction for r in reservations), 6),
        foreign_memory_bytes=foreign.get(row.uuid) if row.present else None,
        reservations=[
            GpuReservationView(
                instance_id=r.instance_id,
                instance_name=r.instance_name,
                memory_fraction=r.memory_fraction,
                exclusive=r.exclusive,
            )
            for r in reservations
        ],
        telemetry=GpuTelemetryView.from_sample(sample) if sample else None,
        processes=[GpuProcessView(pid=p.pid, used_bytes=p.used_bytes) for p in procs],
    )


def _foreign(request: Request, telemetry: GpuTelemetry) -> dict[str, int | None]:
    collector: MetricsCollector = request.app.state.metrics_collector
    return foreign_memory(telemetry, collector.cache.our_pids())


async def _reservations(session: SessionDep) -> dict[str, list[ReservationView]]:
    by_gpu: dict[str, list[ReservationView]] = {}
    for r in await ReservationRepo(session).all_with_instances():
        by_gpu.setdefault(r.gpu_uuid, []).append(r)
    return by_gpu


@router.get("", name="list", summary="List GPUs", **scoped("read"))
async def list_gpus(
    request: Request,
    session: SessionDep,
    telemetry: TelemetryDep,
    node_id: Annotated[str | None, Query(description="Only GPUs of this node.")] = None,
    kind: Annotated[DeviceKind | None, Query(description="Only GPUs or only MIG slices.")] = None,
    parent_uuid: Annotated[str | None, Query(description="Only slices of this GPU.")] = None,
) -> GpuList:
    rows = await GpuRepo(session).list_all(node_id=node_id, kind=kind, parent_uuid=parent_uuid)
    held = await _reservations(session)
    foreign = _foreign(request, telemetry)
    return GpuList(items=[_view(r, telemetry, held.get(r.uuid, []), foreign) for r in rows])


class GpuRescanResult(BaseModel):
    added: list[str] = Field(description="Devices seen for the first time.")
    returned: list[str] = Field(description="Devices known from before that are present again.")
    missing: list[str] = Field(description="Devices no longer reported; marked not present.")


@router.post(
    "/rescan",
    name="rescan",
    summary="Re-enumerate GPUs",
    description=(
        "Ask the vendor library to enumerate devices again and sync the inventory. Use it after "
        "changing a MIG layout; the periodic resync (`gpu.inventory_resync_s`) does the same."
    ),
    **scoped("admin"),
    responses={503: {"model": ErrorResponse, "description": "Enumeration failed"}},
)
async def rescan_gpus(request: Request) -> GpuRescanResult:
    inventory_sync: InventorySync = request.app.state.inventory_sync
    try:
        result = await inventory_sync.sync_once()
    except GpuProviderError as exc:
        raise ApiError(503, "gpu_rescan_failed", str(exc)) from exc
    return GpuRescanResult(added=result.added, returned=result.returned, missing=result.missing)


@router.get(
    "/{uuid}",
    name="get",
    summary="Get a GPU",
    **scoped("read"),
    responses={404: {"model": ErrorResponse, "description": "Unknown GPU"}},
)
async def get_gpu(
    uuid: str, request: Request, session: SessionDep, telemetry: TelemetryDep
) -> GpuView:
    row = await GpuRepo(session).get(uuid)
    if row is None:
        raise ApiError(404, "gpu_not_found", f"GPU {uuid!r} not found", {"uuid": uuid})
    held = (await _reservations(session)).get(uuid, [])
    return _view(row, telemetry, held, _foreign(request, telemetry))
