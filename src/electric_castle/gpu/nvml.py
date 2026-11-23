"""NVIDIA provider backed by NVML (``nvidia-ml-py``)."""

from __future__ import annotations

import contextlib
import importlib
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from types import ModuleType
from typing import Any, TypeVar

from electric_castle.domain.gpu import GpuDevice, GpuProcessUsage, GpuSample
from electric_castle.gpu.base import GpuProvider, GpuProviderError, cuda_visibility_env

T = TypeVar("T")


def _text(value: str | bytes) -> str:
    return value.decode() if isinstance(value, bytes) else value


class NvmlProvider(GpuProvider):
    vendor = "nvidia"

    def __init__(self) -> None:
        self._nvml: ModuleType | None = None
        self._handles: list[tuple[GpuDevice, Any]] = []

    @property
    def nvml(self) -> ModuleType:
        if self._nvml is None:
            raise GpuProviderError("NVML provider is not initialized")
        return self._nvml

    def init(self) -> None:
        try:
            nvml = importlib.import_module("pynvml")
        except ImportError as exc:
            raise GpuProviderError(
                "nvidia-ml-py is not installed (install the 'nvidia' extra)"
            ) from exc
        try:
            nvml.nvmlInit()
        except nvml.NVMLError as exc:
            raise GpuProviderError(f"NVML initialization failed: {exc}") from exc
        self._nvml = nvml
        try:
            self._handles = self._enumerate()
        except nvml.NVMLError as exc:
            self.shutdown()
            raise GpuProviderError(f"NVML device enumeration failed: {exc}") from exc

    def shutdown(self) -> None:
        if self._nvml is not None:
            with contextlib.suppress(self._nvml.NVMLError):
                self._nvml.nvmlShutdown()
        self._nvml = None
        self._handles = []

    def _enumerate(self) -> list[tuple[GpuDevice, Any]]:
        nvml = self.nvml
        result = []
        for index in range(nvml.nvmlDeviceGetCount()):
            handle = nvml.nvmlDeviceGetHandleByIndex(index)
            device = GpuDevice(
                uuid=_text(nvml.nvmlDeviceGetUUID(handle)),
                index=index,
                vendor="nvidia",
                name=_text(nvml.nvmlDeviceGetName(handle)),
                pci_bus_id=_text(nvml.nvmlDeviceGetPciInfo(handle).busId),
                memory_total_bytes=int(nvml.nvmlDeviceGetMemoryInfo(handle).total),
                mig_enabled=self._mig_enabled(handle),
            )
            result.append((device, handle))
        return result

    def _optional(self, fn: Callable[..., T], *args: Any) -> T | None:
        try:
            return fn(*args)
        except self.nvml.NVMLError:
            return None

    def _mig_enabled(self, handle: Any) -> bool:
        mode = self._optional(self.nvml.nvmlDeviceGetMigMode, handle)
        return bool(mode and mode[0])

    def list_devices(self) -> list[GpuDevice]:
        return [device for device, _ in self._handles]

    def sample(self) -> list[GpuSample]:
        nvml = self.nvml
        now = datetime.now(UTC)
        samples = []
        for device, handle in self._handles:
            try:
                memory = nvml.nvmlDeviceGetMemoryInfo(handle)
            except nvml.NVMLError as exc:
                raise GpuProviderError(f"cannot read memory of {device.uuid}: {exc}") from exc
            rates = self._optional(nvml.nvmlDeviceGetUtilizationRates, handle)
            util = None if rates is None else rates.gpu
            power_mw = self._optional(nvml.nvmlDeviceGetPowerUsage, handle)
            temp = self._optional(nvml.nvmlDeviceGetTemperature, handle, nvml.NVML_TEMPERATURE_GPU)
            samples.append(
                GpuSample(
                    uuid=device.uuid,
                    sampled_at=now,
                    memory_used_bytes=int(memory.used),
                    memory_total_bytes=int(memory.total),
                    utilization_ratio=None if util is None else min(util / 100.0, 1.0),
                    power_watts=None if power_mw is None else power_mw / 1000.0,
                    temperature_celsius=None if temp is None else float(temp),
                )
            )
        return samples

    def process_usage(self) -> list[GpuProcessUsage]:
        nvml = self.nvml
        usage = []
        for device, handle in self._handles:
            procs = self._optional(nvml.nvmlDeviceGetComputeRunningProcesses, handle)
            for proc in procs or []:
                used = getattr(proc, "usedGpuMemory", None)
                usage.append(
                    GpuProcessUsage(
                        pid=int(proc.pid),
                        gpu_uuid=device.uuid,
                        used_bytes=None if used is None else int(used),
                    )
                )
        return usage

    def visibility_env(self, devices: Sequence[GpuDevice]) -> dict[str, str]:
        return cuda_visibility_env(devices)
