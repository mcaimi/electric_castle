"""GPU inventory and telemetry."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from electric_castle.api.deps import SessionDep, TelemetryDep
from electric_castle.api.errors import ApiError, ErrorResponse
from electric_castle.db.models import Gpu
from electric_castle.db.repo import GpuRepo
from electric_castle.domain.gpu import GpuSample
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


class GpuView(BaseModel):
    uuid: str
    node_id: str
    index: int
    vendor: str
    name: str
    pci_bus_id: str
    memory_total_bytes: int
    mig_enabled: bool
    present: bool = Field(description="False when the GPU was not detected at the last startup.")
    first_seen: datetime
    last_seen: datetime
    telemetry: GpuTelemetryView | None
    processes: list[GpuProcessView]


class GpuList(BaseModel):
    items: list[GpuView]


def _view(row: Gpu, telemetry: GpuTelemetry) -> GpuView:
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
        present=row.present,
        first_seen=row.first_seen,
        last_seen=row.last_seen,
        telemetry=GpuTelemetryView.from_sample(sample) if sample else None,
        processes=[GpuProcessView(pid=p.pid, used_bytes=p.used_bytes) for p in procs],
    )


@router.get("", summary="List GPUs")
async def list(
    session: SessionDep,
    telemetry: TelemetryDep,
    node_id: str | None = Query(default=None, description="Only GPUs of this node."),
) -> GpuList:
    rows = await GpuRepo(session).list_all(node_id=node_id)
    return GpuList(items=[_view(r, telemetry) for r in rows])


@router.get(
    "/{uuid}",
    summary="Get a GPU",
    responses={404: {"model": ErrorResponse, "description": "Unknown GPU"}},
)
async def get(uuid: str, session: SessionDep, telemetry: TelemetryDep) -> GpuView:
    row = await GpuRepo(session).get(uuid)
    if row is None:
        raise ApiError(404, "gpu_not_found", f"GPU {uuid!r} not found", {"uuid": uuid})
    return _view(row, telemetry)
