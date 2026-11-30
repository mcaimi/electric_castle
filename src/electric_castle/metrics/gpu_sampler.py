"""Periodic GPU telemetry sampling into an in-memory cache."""

from __future__ import annotations

import asyncio
import contextlib
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime

import structlog

from electric_castle.agent.base import NodeAgent
from electric_castle.domain.gpu import GpuProcessUsage, GpuSample

log = structlog.get_logger(__name__)

# Idle MIG slices report a few MiB in use; beyond this, memory without processes means the driver
# is not showing them (usually missing privileges).
_MIG_UNATTRIBUTED_BYTES = 1024**3


@dataclass
class GpuTelemetry:
    """Latest telemetry. Readers get a consistent snapshot because fields are swapped together."""

    samples: dict[str, GpuSample] = field(default_factory=dict)
    processes: dict[str, list[GpuProcessUsage]] = field(default_factory=dict)
    updated_at: datetime | None = None
    last_error: str | None = None

    def sample_for(self, uuid: str) -> GpuSample | None:
        return self.samples.get(uuid)

    def processes_for(self, uuid: str) -> list[GpuProcessUsage]:
        return self.processes.get(uuid, [])


class GpuSampler:
    def __init__(self, agent: NodeAgent, interval_s: float) -> None:
        self.agent = agent
        self.interval_s = interval_s
        self.telemetry = GpuTelemetry()
        self._task: asyncio.Task[None] | None = None
        self._warned_mig_processes = False

    async def sample_once(self) -> None:
        """Take one sample. Failures are logged and leave the previous telemetry in place."""
        try:
            samples = await self.agent.gpu_samples()
            usage = await self.agent.gpu_process_usage()
        except Exception as exc:
            self.telemetry.last_error = str(exc)
            log.warning("gpu sampling failed", error=str(exc))
            return

        by_gpu: dict[str, list[GpuProcessUsage]] = defaultdict(list)
        for proc in usage:
            by_gpu[proc.gpu_uuid].append(proc)
        self.telemetry = GpuTelemetry(
            samples={s.uuid: s for s in samples},
            processes=dict(by_gpu),
            updated_at=datetime.now(UTC),
        )
        self._check_mig_processes(samples, by_gpu)

    def _check_mig_processes(
        self, samples: list[GpuSample], by_gpu: dict[str, list[GpuProcessUsage]]
    ) -> None:
        if self._warned_mig_processes:
            return
        hidden = [
            s.uuid
            for s in samples
            if s.uuid.startswith("MIG-")
            and s.memory_used_bytes > _MIG_UNATTRIBUTED_BYTES
            and not by_gpu.get(s.uuid)
        ]
        if hidden:
            self._warned_mig_processes = True
            log.warning(
                "MIG slices use memory but list no processes; the GPU release wait cannot work "
                "on them. Run with the privileges NVML needs for per-process data.",
                gpus=hidden,
            )

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self.interval_s)
            await self.sample_once()

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="gpu-sampler")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
