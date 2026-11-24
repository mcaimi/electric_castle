from __future__ import annotations

from datetime import UTC, datetime

from electric_castle.domain.gpu import GpuProcessUsage, GpuSample
from electric_castle.metrics.collector import _rate, foreign_memory
from electric_castle.metrics.gpu_sampler import GpuTelemetry

GIB = 1024**3


def _telemetry(procs: list[GpuProcessUsage]) -> GpuTelemetry:
    sample = GpuSample(
        uuid="g0",
        sampled_at=datetime(2026, 1, 1, tzinfo=UTC),
        memory_used_bytes=20 * GIB,
        memory_total_bytes=80 * GIB,
    )
    return GpuTelemetry(samples={"g0": sample}, processes={"g0": procs})


def test_foreign_memory_subtracts_our_processes() -> None:
    t = _telemetry(
        [
            GpuProcessUsage(pid=1, gpu_uuid="g0", used_bytes=12 * GIB),
            GpuProcessUsage(pid=2, gpu_uuid="g0", used_bytes=8 * GIB),
        ]
    )
    assert foreign_memory(t, {1}) == {"g0": 8 * GIB}
    assert foreign_memory(t, {1, 2}) == {"g0": 0}
    assert foreign_memory(t, set()) == {"g0": 20 * GIB}


def test_foreign_memory_unknown_when_our_usage_is_unattributed() -> None:
    t = _telemetry([GpuProcessUsage(pid=1, gpu_uuid="g0", used_bytes=None)])
    assert foreign_memory(t, {1}) == {"g0": None}
    assert foreign_memory(t, {7}) == {"g0": 20 * GIB}  # not ours: does not matter


def test_rate() -> None:
    assert _rate(150.0, 100.0, 5.0) == 10.0
    assert _rate(50.0, 100.0, 5.0) is None  # counter reset
    assert _rate(None, 100.0, 5.0) is None
    assert _rate(150.0, 100.0, 0.0) is None
