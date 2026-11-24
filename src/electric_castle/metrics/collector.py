"""Periodic per-instance measurements into an in-memory cache.

Prometheus scrapes and the JSON endpoints read the cache; nothing here blocks a request.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from electric_castle.agent.base import NodeAgent
from electric_castle.db.repo import InstanceRepo, ReservationRepo
from electric_castle.domain.metrics import InstanceMetrics
from electric_castle.domain.runtime import RuntimeHandle
from electric_castle.domain.status import WITH_PROCESS, InstanceStatus
from electric_castle.metrics.gpu_sampler import GpuTelemetry

log = structlog.get_logger(__name__)

SCRAPED_STATUSES = frozenset({InstanceStatus.RUNNING, InstanceStatus.UNHEALTHY})


@dataclass(frozen=True)
class InstanceSnapshot:
    id: str
    name: str
    model: str
    status: str
    restart_count: int
    port: int | None


@dataclass
class MetricsCache:
    instances: dict[str, InstanceSnapshot] = field(default_factory=dict)
    metrics: dict[str, InstanceMetrics] = field(default_factory=dict)
    reserved_fraction: dict[str, float] = field(default_factory=dict)  # by GPU uuid
    updated_at: datetime | None = None

    def our_pids(self) -> set[int]:
        return {pid for m in self.metrics.values() for pid in m.pids}


@dataclass(frozen=True)
class _Counters:
    run_no: int
    at: datetime
    prompt: float | None
    generation: float | None


def _rate(now: float | None, before: float | None, seconds: float) -> float | None:
    if now is None or before is None or seconds <= 0 or now < before:
        return None
    return round((now - before) / seconds, 3)


def foreign_memory(telemetry: GpuTelemetry, our_pids: set[int]) -> dict[str, int | None]:
    """GPU memory used by processes that are not ours. ``None`` when it cannot be told apart."""
    result: dict[str, int | None] = {}
    for uuid, sample in telemetry.samples.items():
        ours = 0
        known = True
        for proc in telemetry.processes_for(uuid):
            if proc.pid in our_pids:
                if proc.used_bytes is None:
                    known = False
                else:
                    ours += proc.used_bytes
        result[uuid] = max(sample.memory_used_bytes - ours, 0) if known else None
    return result


class MetricsCollector:
    def __init__(
        self,
        *,
        sessionmaker: async_sessionmaker[AsyncSession],
        agent: NodeAgent,
        telemetry: Callable[[], GpuTelemetry],
        interval_s: float,
        scrape_timeout_s: float,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.sessionmaker = sessionmaker
        self.agent = agent
        self.telemetry = telemetry
        self.interval_s = interval_s
        self.scrape_timeout_s = scrape_timeout_s
        self.now = clock
        self.cache = MetricsCache()
        self._previous: dict[str, _Counters] = {}
        self._task: asyncio.Task[None] | None = None

    async def collect_once(self) -> None:
        async with self.sessionmaker() as session:
            rows = await InstanceRepo(session).list_all()
            reservations = await ReservationRepo(session).all_with_instances()

        snapshots = {
            r.id: InstanceSnapshot(
                id=r.id,
                name=r.name,
                model=str(r.spec.get("model", "")),
                status=r.status,
                restart_count=r.restart_count,
                port=r.port,
            )
            for r in rows
        }
        reserved: dict[str, float] = defaultdict(float)
        for res in reservations:
            reserved[res.gpu_uuid] += res.memory_fraction

        telemetry = self.telemetry()
        measured = [
            (snapshots[r.id], RuntimeHandle.model_validate(r.runtime_handle))
            for r in rows
            if r.runtime_handle and r.status in WITH_PROCESS
        ]
        results = await asyncio.gather(
            *(self._measure(snap, handle, telemetry) for snap, handle in measured),
            return_exceptions=True,
        )
        metrics: dict[str, InstanceMetrics] = {}
        for (snap, _handle), result in zip(measured, results, strict=True):
            if isinstance(result, BaseException):
                log.warning("instance measurement failed", instance_id=snap.id, error=str(result))
                continue
            metrics[snap.id] = result
        for gone in set(self._previous) - set(metrics):
            del self._previous[gone]

        self.cache = MetricsCache(
            instances=snapshots,
            metrics=metrics,
            reserved_fraction=dict(reserved),
            updated_at=self.now(),
        )

    async def _measure(
        self, snap: InstanceSnapshot, handle: RuntimeHandle, telemetry: GpuTelemetry
    ) -> InstanceMetrics:
        now = self.now()
        usage = await self.agent.usage(handle)
        pids = set(usage.pids)

        by_gpu: dict[str, int] = {}
        for uuid, procs in telemetry.processes.items():
            used = [p.used_bytes for p in procs if p.pid in pids and p.used_bytes is not None]
            if used:
                by_gpu[uuid] = sum(used)

        vllm = None
        if snap.status in SCRAPED_STATUSES and snap.port is not None:
            vllm = await self.agent.scrape_vllm(snap.port, self.scrape_timeout_s)

        prompt_rate = generation_rate = None
        if vllm is not None:
            previous = self._previous.get(snap.id)
            if previous is not None and previous.run_no == handle.run_no:
                seconds = (now - previous.at).total_seconds()
                prompt_rate = _rate(vllm.prompt_tokens_total, previous.prompt, seconds)
                generation_rate = _rate(vllm.generation_tokens_total, previous.generation, seconds)
            self._previous[snap.id] = _Counters(
                handle.run_no, now, vllm.prompt_tokens_total, vllm.generation_tokens_total
            )

        return InstanceMetrics(
            instance_id=snap.id,
            name=snap.name,
            model=snap.model,
            status=snap.status,
            run_no=handle.run_no,
            sampled_at=now,
            pids=sorted(pids),
            rss_bytes=usage.rss_bytes if pids else None,
            cpu_seconds=usage.cpu_seconds if pids else None,
            gpu_memory_bytes=sum(by_gpu.values()) if by_gpu else None,
            gpu_memory_by_gpu=by_gpu,
            vllm=vllm,
            prompt_tokens_per_s=prompt_rate,
            generation_tokens_per_s=generation_rate,
            mean_time_to_first_token_s=vllm.mean_time_to_first_token_s if vllm else None,
            mean_e2e_latency_s=vllm.mean_e2e_latency_s if vllm else None,
        )

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self.interval_s)
            try:
                await self.collect_once()
            except Exception:
                log.exception("metrics collection failed")

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="metrics-collector")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
