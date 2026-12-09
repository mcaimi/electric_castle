"""NVIDIA provider backed by NVML (``nvidia-ml-py``)."""

from __future__ import annotations

import contextlib
import importlib
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from types import ModuleType
from typing import Any

from electric_castle.domain.gpu import GpuDevice, GpuProcessUsage, GpuSample
from electric_castle.gpu.base import GpuProvider, GpuProviderError, cuda_visibility_env
from electric_castle.gpu.util import call_optional

_MIG_NAME_RE = re.compile(r"\bMIG\s+(\S+)\s*$")


def _text(value: str | bytes) -> str:
    return value.decode() if isinstance(value, bytes) else value


class NvmlProvider(GpuProvider):
    """NVIDIA GPUs and MIG slices.

    A GPU in MIG mode is listed with ``mig_enabled`` and followed by its slices, each a device of
    its own. Slices report memory only. The parent keeps power and temperature, and its process
    list is reported without memory figures so slice memory is not counted twice.
    """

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
            if device.mig_enabled:
                result.extend(self._enumerate_mig(device, handle))
        return result

    def _enumerate_mig(self, parent: GpuDevice, handle: Any) -> list[tuple[GpuDevice, Any]]:
        nvml = self.nvml
        result = []
        for slot in range(nvml.nvmlDeviceGetMaxMigDeviceCount(handle)):
            try:
                mig = nvml.nvmlDeviceGetMigDeviceHandleByIndex(handle, slot)
            except nvml.NVMLError:
                continue  # unused slot
            name = _text(nvml.nvmlDeviceGetName(mig))
            memory_total = int(nvml.nvmlDeviceGetMemoryInfo(mig).total)
            device = GpuDevice(
                uuid=_text(nvml.nvmlDeviceGetUUID(mig)),
                index=parent.index,
                vendor="nvidia",
                name=name,
                pci_bus_id=parent.pci_bus_id,
                memory_total_bytes=memory_total,
                kind="mig",
                parent_uuid=parent.uuid,
                mig_profile=self._mig_profile(mig, name),
                mig_gi_id=call_optional(
                    nvml.nvmlDeviceGetGpuInstanceId, mig, ignore=nvml.NVMLError
                ),
                mig_ci_id=call_optional(
                    nvml.nvmlDeviceGetComputeInstanceId, mig, ignore=nvml.NVMLError
                ),
            )
            result.append((device, mig))
        return result

    def _mig_profile(self, mig: Any, name: str) -> str:
        """``3g.40gb`` style profile: from the device name, else from its attributes."""
        if match := _MIG_NAME_RE.search(name):
            return match.group(1)
        attrs = call_optional(
            self.nvml.nvmlDeviceGetAttributes, mig, ignore=self.nvml.NVMLError
        )
        if attrs is not None:
            gib = round(attrs.memorySizeMB / 1024)
            return f"{attrs.gpuInstanceSliceCount}g.{gib}gb"
        return "unknown"

    def _mig_enabled(self, handle: Any) -> bool:
        mode = call_optional(
            self.nvml.nvmlDeviceGetMigMode, handle, ignore=self.nvml.NVMLError
        )
        return bool(mode and mode[0])

    def rescan(self) -> None:
        try:
            self._handles = self._enumerate()
        except self.nvml.NVMLError as exc:
            raise GpuProviderError(f"NVML device enumeration failed: {exc}") from exc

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
            if device.is_mig:
                # Not supported on MIG handles; power and temperature belong to the parent.
                util = power_mw = temp = None
            else:
                rates = call_optional(
                    nvml.nvmlDeviceGetUtilizationRates, handle, ignore=nvml.NVMLError
                )
                util = None if rates is None else rates.gpu
                power_mw = call_optional(
                    nvml.nvmlDeviceGetPowerUsage, handle, ignore=nvml.NVMLError
                )
                temp = call_optional(
                    nvml.nvmlDeviceGetTemperature,
                    handle,
                    nvml.NVML_TEMPERATURE_GPU,
                    ignore=nvml.NVMLError,
                )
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
            procs = call_optional(
                nvml.nvmlDeviceGetComputeRunningProcesses, handle, ignore=nvml.NVMLError
            )
            for proc in procs or []:
                used = None if device.mig_enabled else getattr(proc, "usedGpuMemory", None)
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
