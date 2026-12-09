"""AMD provider backed by ``amdsmi`` (must match the installed ROCm version)."""

from __future__ import annotations

import contextlib
import importlib
from collections.abc import Sequence
from datetime import UTC, datetime
from types import ModuleType
from typing import Any, Literal

from electric_castle.domain.gpu import GpuDevice, GpuProcessUsage, GpuSample
from electric_castle.gpu.base import GpuProvider, GpuProviderError
from electric_castle.gpu.util import call_optional

AmdVisibility = Literal["hip", "rocr"]


def _number(value: Any) -> float | None:
    """amdsmi reports unavailable readings as the string ``"N/A"``."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _normalize_bdf(bdf: str) -> str:
    """Lower-case ``dddd:bb:dd.f`` so it sorts the same way the HIP runtime enumerates."""
    bdf = bdf.strip().lower()
    return bdf if bdf.count(":") == 2 else f"0000:{bdf}"


class AmdSmiProvider(GpuProvider):
    """Devices are indexed by PCI BDF order, which is how HIP enumerates visible GPUs."""

    vendor = "amd"

    def __init__(self, visibility: AmdVisibility = "hip") -> None:
        self._visibility = visibility
        self._smi: ModuleType | None = None
        self._handles: list[tuple[GpuDevice, Any]] = []

    @property
    def smi(self) -> ModuleType:
        if self._smi is None:
            raise GpuProviderError("amdsmi provider is not initialized")
        return self._smi

    def init(self) -> None:
        try:
            smi = importlib.import_module("amdsmi")
        except ImportError as exc:
            raise GpuProviderError(
                "amdsmi is not installed (install the 'amd' extra or the ROCm amdsmi package)"
            ) from exc
        try:
            smi.amdsmi_init(smi.AmdSmiInitFlags.INIT_AMD_GPUS)
        except smi.AmdSmiException as exc:
            raise GpuProviderError(f"amdsmi initialization failed: {exc}") from exc
        self._smi = smi
        try:
            self._handles = self._enumerate()
        except smi.AmdSmiException as exc:
            self.shutdown()
            raise GpuProviderError(f"amdsmi device enumeration failed: {exc}") from exc

    def shutdown(self) -> None:
        if self._smi is not None:
            with contextlib.suppress(self._smi.AmdSmiException):
                self._smi.amdsmi_shut_down()
        self._smi = None
        self._handles = []

    def _enumerate(self) -> list[tuple[GpuDevice, Any]]:
        smi = self.smi
        found = [
            (_normalize_bdf(smi.amdsmi_get_gpu_device_bdf(h)), h)
            for h in smi.amdsmi_get_processor_handles()
        ]
        found.sort(key=lambda item: item[0])
        result = []
        for index, (bdf, handle) in enumerate(found):
            asic = call_optional(
                smi.amdsmi_get_gpu_asic_info, handle, ignore=smi.AmdSmiException
            ) or {}
            device = GpuDevice(
                uuid=str(smi.amdsmi_get_gpu_device_uuid(handle)),
                index=index,
                vendor="amd",
                name=str(asic.get("market_name") or "AMD GPU"),
                pci_bus_id=bdf,
                memory_total_bytes=int(
                    smi.amdsmi_get_gpu_memory_total(handle, smi.AmdSmiMemoryType.VRAM)
                ),
            )
            result.append((device, handle))
        return result

    def _temperature(self, handle: Any) -> float | None:
        smi = self.smi
        for sensor in (smi.AmdSmiTemperatureType.EDGE, smi.AmdSmiTemperatureType.HOTSPOT):
            value = _number(
                call_optional(
                    smi.amdsmi_get_temp_metric,
                    handle,
                    sensor,
                    smi.AmdSmiTemperatureMetric.CURRENT,
                    ignore=smi.AmdSmiException,
                )
            )
            if value is not None:
                return value
        return None

    def _power(self, handle: Any) -> float | None:
        info = (
            call_optional(self.smi.amdsmi_get_power_info, handle, ignore=self.smi.AmdSmiException)
            or {}
        )
        for key in ("current_socket_power", "average_socket_power", "socket_power"):
            value = _number(info.get(key))
            if value is not None:
                return value
        return None

    def list_devices(self) -> list[GpuDevice]:
        return [device for device, _ in self._handles]

    def sample(self) -> list[GpuSample]:
        smi = self.smi
        now = datetime.now(UTC)
        samples = []
        for device, handle in self._handles:
            try:
                used = smi.amdsmi_get_gpu_memory_usage(handle, smi.AmdSmiMemoryType.VRAM)
            except smi.AmdSmiException as exc:
                raise GpuProviderError(f"cannot read memory of {device.uuid}: {exc}") from exc
            activity = (
                call_optional(smi.amdsmi_get_gpu_activity, handle, ignore=smi.AmdSmiException) or {}
            )
            gfx = _number(activity.get("gfx_activity"))
            samples.append(
                GpuSample(
                    uuid=device.uuid,
                    sampled_at=now,
                    memory_used_bytes=int(used),
                    memory_total_bytes=device.memory_total_bytes,
                    utilization_ratio=None if gfx is None else min(gfx / 100.0, 1.0),
                    power_watts=self._power(handle),
                    temperature_celsius=self._temperature(handle),
                )
            )
        return samples

    def process_usage(self) -> list[GpuProcessUsage]:
        smi = self.smi
        usage = []
        for device, handle in self._handles:
            procs = (
                call_optional(smi.amdsmi_get_gpu_process_list, handle, ignore=smi.AmdSmiException)
                or []
            )
            for proc in procs:
                if not isinstance(proc, dict):
                    continue  # pre-6.x bindings return opaque handles without memory data
                vram = _number((proc.get("memory_usage") or {}).get("vram_mem"))
                usage.append(
                    GpuProcessUsage(
                        pid=int(proc["pid"]),
                        gpu_uuid=device.uuid,
                        used_bytes=None if vram is None else int(vram),
                    )
                )
        return usage

    def visibility_env(self, devices: Sequence[GpuDevice]) -> dict[str, str]:
        indices = ",".join(str(d.index) for d in devices)
        if self._visibility == "rocr":
            return {"ROCR_VISIBLE_DEVICES": indices}
        # vLLM on ROCm also reads CUDA_VISIBLE_DEVICES and rejects a mismatch with HIP's.
        return {"HIP_VISIBLE_DEVICES": indices, "CUDA_VISIBLE_DEVICES": indices}
