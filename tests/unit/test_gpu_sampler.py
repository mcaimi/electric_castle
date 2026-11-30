from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path

from structlog.testing import capture_logs

from electric_castle.agent.local import LocalNodeAgent
from electric_castle.config import RuntimeSettings
from electric_castle.domain.gpu import GpuProcessUsage, GpuSample, NodeInventory
from electric_castle.gpu.fake import GIB, FakeProvider
from electric_castle.metrics.gpu_sampler import GpuSampler
from electric_castle.runtime.subprocess import SubprocessBackend


def _agent() -> tuple[LocalNodeAgent, FakeProvider]:
    fake = FakeProvider([("A", 80), ("B", 80)])
    fake.init()
    backend = SubprocessBackend(Path("/nonexistent"))
    return LocalNodeAgent("n1", fake, backend, RuntimeSettings()), fake


async def test_sample_once_groups_processes_by_gpu() -> None:
    agent, fake = _agent()
    fake.set_process_usage(10, "GPU-fake-0001", 3 * GIB)
    sampler = GpuSampler(agent, interval_s=60)
    await sampler.sample_once()
    t = sampler.telemetry
    assert t.updated_at is not None
    assert t.last_error is None
    assert t.sample_for("GPU-fake-0001").memory_used_bytes == 3 * GIB  # type: ignore[union-attr]
    assert [p.pid for p in t.processes_for("GPU-fake-0001")] == [10]
    assert t.processes_for("GPU-fake-0000") == []


class _FailingAgent:
    node_id = "n1"

    async def inventory(self, rescan: bool = False) -> NodeInventory:
        raise NotImplementedError

    async def gpu_samples(self) -> list[GpuSample]:
        raise RuntimeError("driver went away")

    async def gpu_process_usage(self) -> list[GpuProcessUsage]:
        return []


async def test_failure_keeps_previous_telemetry() -> None:
    agent, _ = _agent()
    sampler = GpuSampler(agent, interval_s=60)
    await sampler.sample_once()
    before = sampler.telemetry.samples

    sampler.agent = _FailingAgent()  # type: ignore[assignment]
    await sampler.sample_once()
    assert sampler.telemetry.samples == before
    assert sampler.telemetry.last_error == "driver went away"


async def test_background_loop_samples_periodically() -> None:
    agent, fake = _agent()
    sampler = GpuSampler(agent, interval_s=0.01)
    sampler.start()
    try:
        fake.set_process_usage(1, "GPU-fake-0000", GIB)
        for _ in range(100):
            s = sampler.telemetry.sample_for("GPU-fake-0000")
            if s and s.memory_used_bytes == GIB:
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("sampler did not pick up the change")
    finally:
        await sampler.stop()
    await sampler.stop()  # idempotent


class _HiddenMigAgent:
    node_id = "n1"

    async def inventory(self, rescan: bool = False) -> NodeInventory:
        raise NotImplementedError

    async def gpu_samples(self) -> list[GpuSample]:
        now = datetime.now(UTC)
        return [
            GpuSample(uuid="MIG-a", sampled_at=now, memory_used_bytes=5 * GIB,
                      memory_total_bytes=40 * GIB),
            GpuSample(uuid="MIG-b", sampled_at=now, memory_used_bytes=20 * 1024**2,
                      memory_total_bytes=40 * GIB),
        ]  # fmt: skip

    async def gpu_process_usage(self) -> list[GpuProcessUsage]:
        return []


async def test_warns_once_when_mig_processes_are_hidden() -> None:
    sampler = GpuSampler(_HiddenMigAgent(), interval_s=60)  # type: ignore[arg-type]
    with capture_logs() as logs:
        await sampler.sample_once()
        await sampler.sample_once()
    warnings = [e for e in logs if e["log_level"] == "warning"]
    assert len(warnings) == 1
    assert warnings[0]["gpus"] == ["MIG-a"]  # an idle slice's few MiB are not suspicious
