"""In-memory GPU provider for development and tests on machines without GPUs."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime

from electric_castle.domain.gpu import GpuDevice, GpuProcessUsage, GpuSample
from electric_castle.gpu.base import GpuProvider, cuda_visibility_env

GIB = 1024**3


class FakeProvider(GpuProvider):
    """Simulated GPUs whose memory use is driven by per-process attributions.

    ``mig`` maps a device position to its MIG slices as ``(profile, memory_gib)``. That device
    reports MIG enabled and each slice is listed right after it, like NVML does. Slices report
    memory only: utilization, power and temperature are unavailable on real MIG devices too.

    Thread-safe: samples are read from worker threads while tests mutate state.
    """

    vendor = "fake"

    def __init__(
        self,
        devices: Sequence[tuple[str, float]],
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        mig: Mapping[int, Sequence[tuple[str, float]]] | None = None,
    ) -> None:
        mig = mig or {}
        if unknown := sorted(set(mig) - set(range(len(devices)))):
            raise ValueError(f"MIG slices for unknown fake devices: {unknown}")
        self._devices: list[GpuDevice] = []
        self._generation = 0
        for i, (name, memory_gib) in enumerate(devices):
            parent = GpuDevice(
                uuid=f"GPU-fake-{i:04d}",
                index=i,
                vendor="fake",
                name=name,
                pci_bus_id=f"00000000:{i + 1:02x}:00.0",
                memory_total_bytes=int(memory_gib * GIB),
                mig_enabled=bool(mig.get(i)),
            )
            self._devices.append(parent)
            self._devices.extend(self._slices(parent, mig.get(i, ())))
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
        with self._lock:
            return list(self._devices)

    def _slices(self, parent: GpuDevice, slices: Sequence[tuple[str, float]]) -> list[GpuDevice]:
        # The generation goes into the UUID: a recreated layout gets new UUIDs, as on real GPUs.
        suffix = f"-g{self._generation}" if self._generation else ""
        return [
            GpuDevice(
                uuid=f"MIG-fake-{parent.index:04d}-{j:02d}{suffix}",
                index=parent.index,
                vendor="fake",
                name=f"{parent.name} MIG {profile}",
                pci_bus_id=parent.pci_bus_id,
                memory_total_bytes=int(slice_gib * GIB),
                kind="mig",
                parent_uuid=parent.uuid,
                mig_profile=profile,
                mig_gi_id=j + 1,
                mig_ci_id=0,
            )
            for j, (profile, slice_gib) in enumerate(slices)
        ]

    def reconfigure_mig(self, index: int, slices: Sequence[tuple[str, float]]) -> None:
        """Replace the MIG layout of a device; an empty layout turns MIG mode off."""
        with self._lock:
            self._generation += 1
            parent = next(d for d in self._devices if d.index == index and not d.is_mig)
            parent = parent.model_copy(update={"mig_enabled": bool(slices)})
            kept = [d for d in self._devices if d.index != index]
            new = [parent, *self._slices(parent, slices)]
            self._devices = sorted(kept + new, key=lambda d: (d.index, d.is_mig))
            live = {d.uuid for d in self._devices}
            self._usage = {k: v for k, v in self._usage.items() if k[1] in live}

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
            devices = list(self._devices)
            used = dict.fromkeys((d.uuid for d in devices), 0)
            for (_pid, uuid), nbytes in self._usage.items():
                used[uuid] += nbytes
            utilization = dict(self._utilization)
        for d in devices:
            if d.parent_uuid is not None:
                used[d.parent_uuid] += used[d.uuid]
        samples = []
        for d in devices:
            util = None if d.is_mig else utilization.get(d.uuid, 0.0)
            samples.append(
                GpuSample(
                    uuid=d.uuid,
                    sampled_at=now,
                    memory_used_bytes=min(used[d.uuid], d.memory_total_bytes),
                    memory_total_bytes=d.memory_total_bytes,
                    utilization_ratio=util,
                    power_watts=None if util is None else 50.0 + 250.0 * util,
                    temperature_celsius=None if util is None else 35.0 + 40.0 * util,
                )
            )
        return samples

    def process_usage(self) -> list[GpuProcessUsage]:
        with self._lock:
            usage = sorted(self._usage.items())
            devices = list(self._devices)
        parents = {d.uuid: d.parent_uuid for d in devices if d.parent_uuid is not None}
        result = [
            GpuProcessUsage(pid=pid, gpu_uuid=uuid, used_bytes=nbytes)
            for (pid, uuid), nbytes in usage
        ]
        # Like NVML, a MIG parent lists its slices' processes without memory figures.
        result += [
            GpuProcessUsage(pid=pid, gpu_uuid=parents[uuid], used_bytes=None)
            for (pid, uuid), _ in usage
            if uuid in parents
        ]
        return result

    def visibility_env(self, devices: Sequence[GpuDevice]) -> dict[str, str]:
        return cuda_visibility_env(devices)

    def _device(self, uuid: str) -> GpuDevice:
        for d in self.list_devices():
            if d.uuid == uuid:
                return d
        raise KeyError(uuid)
