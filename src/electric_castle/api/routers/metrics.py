"""Resource summary and Prometheus service discovery."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from electric_castle.api.auth import scoped
from electric_castle.domain.metrics import InstanceMetrics
from electric_castle.domain.status import InstanceStatus
from electric_castle.metrics.collector import MetricsCollector, foreign_memory
from electric_castle.metrics.gpu_sampler import GpuSampler

router = APIRouter(tags=["metrics"])

DISCOVERABLE = frozenset(
    {InstanceStatus.STARTING, InstanceStatus.RUNNING, InstanceStatus.UNHEALTHY}
)


class GpuSummary(BaseModel):
    uuid: str
    index: int
    name: str
    memory_total_bytes: int
    memory_used_bytes: int | None
    memory_reserved_ratio: float
    foreign_memory_bytes: int | None = Field(
        description="Used by processes not managed here; null when not attributable."
    )
    utilization_ratio: float | None
    power_watts: float | None
    temperature_celsius: float | None


class Totals(BaseModel):
    instances_by_status: dict[str, int]
    gpu_memory_total_bytes: int
    gpu_memory_used_bytes: int
    requests_running: float
    requests_waiting: float
    prompt_tokens_per_s: float
    generation_tokens_per_s: float


class MetricsSummary(BaseModel):
    node_id: str
    sampled_at: datetime | None
    gpus: list[GpuSummary]
    instances: list[InstanceMetrics]
    totals: Totals


class TargetGroup(BaseModel):
    targets: list[str]
    labels: dict[str, str]


def empty_metrics(collector: MetricsCollector, instance_id: str) -> InstanceMetrics | None:
    snap = collector.cache.instances.get(instance_id)
    if snap is None:
        return None
    return InstanceMetrics(
        instance_id=snap.id, name=snap.name, model=snap.model, status=snap.status
    )


@router.get(
    "/metrics/summary",
    name="summary",
    summary="Node resource summary",
    description="GPU telemetry and per-instance resource and serving metrics, as JSON.",
    **scoped("read"),
)
async def metrics_summary(request: Request) -> MetricsSummary:
    state = request.app.state
    sampler: GpuSampler = state.gpu_sampler
    collector: MetricsCollector = state.metrics_collector
    cache = collector.cache
    telemetry = sampler.telemetry
    foreign = foreign_memory(telemetry, cache.our_pids())

    gpus = []
    for device in state.agent.gpu.list_devices():
        sample = telemetry.sample_for(device.uuid)
        gpus.append(
            GpuSummary(
                uuid=device.uuid,
                index=device.index,
                name=device.name,
                memory_total_bytes=device.memory_total_bytes,
                memory_used_bytes=sample.memory_used_bytes if sample else None,
                memory_reserved_ratio=round(cache.reserved_fraction.get(device.uuid, 0.0), 6),
                foreign_memory_bytes=foreign.get(device.uuid),
                utilization_ratio=sample.utilization_ratio if sample else None,
                power_watts=sample.power_watts if sample else None,
                temperature_celsius=sample.temperature_celsius if sample else None,
            )
        )

    instances = []
    for snap in sorted(cache.instances.values(), key=lambda s: s.name):
        measured = cache.metrics.get(snap.id) or empty_metrics(collector, snap.id)
        if measured is not None:
            instances.append(measured)

    by_status: dict[str, int] = {}
    for snap in cache.instances.values():
        by_status[snap.status] = by_status.get(snap.status, 0) + 1

    def total(values: list[float | None]) -> float:
        return round(sum(v for v in values if v is not None), 3)

    vllm = [m.vllm for m in cache.metrics.values() if m.vllm is not None]
    return MetricsSummary(
        node_id=state.agent.node_id,
        sampled_at=cache.updated_at,
        gpus=gpus,
        instances=instances,
        totals=Totals(
            instances_by_status=by_status,
            gpu_memory_total_bytes=sum(g.memory_total_bytes for g in gpus),
            gpu_memory_used_bytes=sum(g.memory_used_bytes or 0 for g in gpus),
            requests_running=total([v.requests_running for v in vllm]),
            requests_waiting=total([v.requests_waiting for v in vllm]),
            prompt_tokens_per_s=total([m.prompt_tokens_per_s for m in cache.metrics.values()]),
            generation_tokens_per_s=total(
                [m.generation_tokens_per_s for m in cache.metrics.values()]
            ),
        ),
    )


@router.get(
    "/prometheus/targets",
    name="targets",
    summary="Prometheus HTTP service discovery",
    description=(
        "Instance endpoints in Prometheus `http_sd_configs` format, for scraping each vLLM "
        "instance's own `/metrics` (full histograms)."
    ),
    **scoped("read"),
)
async def prometheus_targets(request: Request) -> list[TargetGroup]:
    state = request.app.state
    collector: MetricsCollector = state.metrics_collector
    host = state.agent.endpoint_host()
    groups = []
    for snap in sorted(collector.cache.instances.values(), key=lambda s: s.name):
        if snap.port is None or snap.status not in DISCOVERABLE:
            continue
        groups.append(
            TargetGroup(
                targets=[f"{host}:{snap.port}"],
                labels={
                    "node": state.agent.node_id,
                    "instance_id": snap.id,
                    "instance_name": snap.name,
                    "model": snap.model,
                },
            )
        )
    return groups
