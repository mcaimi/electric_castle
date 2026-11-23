"""In-memory GPU provider for development and tests on machines without GPUs."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

from electric_castle.domain.gpu import GpuDevice, GpuProcessUsage, GpuSample
from electric_castle.gpu.base import GpuProvider, cuda_visibility_env

GIB = 1024**3


class FakeProvider(GpuProvider):
    """Simulated GPUs whose memory use is driven by per-process attributions.

    Thread-safe: samples are read from worker threads while tests mutate state.
    """

    vendor = "fake"

    def __init__(
        self,
        devices: Sequence[tuple[str, float]],
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._devices = [
            GpuDevice(
                uuid=f"GPU-fake-{i:04d}",
                index=i,
                vendor="fake",
                name=name,
                pci_bus_id=f"00000000:{i + 1:02x}:00.0",
                memory_total_bytes=int(memory_gib * GIB),
            )
            for i, (name, memory_gib) in enumerate(devices)
        ]
        self._clock = clock
        self._lock = threading.Lock()
        self._usage: dict[tuple[int, str], int] = {}
        self._utilization: dict[str, float] = {}
        self._initialized = False

    def init(self) -> None:
        self._initialized = True

    def shutdown(self) -> None:
        self._initialized = False

    @property
    def initialized(self) -> bool:
        return self._initialized

    def list_devices(self) -> list[GpuDevice]:
        return list(self._devices)

    def set_process_usage(self, pid: int, gpu_uuid: str, used_bytes: int) -> None:
        self._device(gpu_uuid)
        with self._lock:
            self._usage[(pid, gpu_uuid)] = used_bytes

    def clear_process(self, pid: int) -> None:
        with self._lock:
            for key in [k for k in self._usage if k[0] == pid]:
                del self._usage[key]

    def set_utilization(self, gpu_uuid: str, ratio: float) -> None:
        self._device(gpu_uuid)
        with self._lock:
            self._utilization[gpu_uuid] = ratio

    def sample(self) -> list[GpuSample]:
        now = self._clock()
        with self._lock:
            used = dict.fromkeys((d.uuid for d in self._devices), 0)
            for (_pid, uuid), nbytes in self._usage.items():
                used[uuid] += nbytes
            utilization = dict(self._utilization)
        return [
            GpuSample(
                uuid=d.uuid,
                sampled_at=now,
                memory_used_bytes=min(used[d.uuid], d.memory_total_bytes),
                memory_total_bytes=d.memory_total_bytes,
                utilization_ratio=utilization.get(d.uuid, 0.0),
                power_watts=50.0 + 250.0 * utilization.get(d.uuid, 0.0),
                temperature_celsius=35.0 + 40.0 * utilization.get(d.uuid, 0.0),
            )
            for d in self._devices
        ]

    def process_usage(self) -> list[GpuProcessUsage]:
        with self._lock:
            return [
                GpuProcessUsage(pid=pid, gpu_uuid=uuid, used_bytes=nbytes)
                for (pid, uuid), nbytes in sorted(self._usage.items())
            ]

    def visibility_env(self, devices: Sequence[GpuDevice]) -> dict[str, str]:
        return cuda_visibility_env(devices)

    def _device(self, uuid: str) -> GpuDevice:
        for d in self._devices:
            if d.uuid == uuid:
                return d
        raise KeyError(uuid)
