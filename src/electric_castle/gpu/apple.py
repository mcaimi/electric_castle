"""APPLE provider backed by actop (``actop``)."""

from __future__ import annotations

import contextlib
import importlib
import threading
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from types import ModuleType
from typing import Any

import psutil

from electric_castle.domain.gpu import GpuDevice, GpuProcessUsage, GpuSample
from electric_castle.gpu.base import GpuProvider, GpuProviderError

# Nominal sampler interval: actop scales interval energy to this many seconds,
# so with 1 s the reported ``gpu_W`` value is already in watts.
_SAMPLER_INTERVAL_S = 1


def _text(value: str | bytes) -> str:
    return value.decode() if isinstance(value, bytes) else value


def _apple_silicon_gpu_id() -> str:
    # lazy import Metal framework
    import Metal

    device = Metal.MTLCreateSystemDefaultDevice()
    return hex(device.registryID())  # IOKit registry ID


def _optional[T](fn: Callable[..., T], *args: Any) -> T | None:
    try:
        return fn(*args)
    except Exception:
        return None


def _rss(pid: int) -> int | None:
    try:
        return int(psutil.Process(pid).memory_info().rss)
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return None


class AppleProvider(GpuProvider):
    vendor = "apple"

    def __init__(self) -> None:
        self._apple: ModuleType | None = None
        self._utils: ModuleType | None = None
        self._registry: ModuleType | None = None
        self._smc: Any = None
        self._sampler: Any = None
        self._lock = threading.Lock()
        self._handles: list[tuple[GpuDevice, Any]] = []

    @property
    def apple(self) -> ModuleType:
        if self._apple is None:
            raise GpuProviderError("Apple Silicon provider is not initialized")
        return self._apple

    @staticmethod
    def _module(module: ModuleType | None) -> ModuleType:
        if module is None:
            raise GpuProviderError("Apple Silicon provider is not initialized")
        return module

    def init(self) -> None:
        try:
            actop_lib = importlib.import_module("actop")
            utils = importlib.import_module("actop.utils")
            registry = importlib.import_module("actop.gpu_registry")
            sampler_mod = importlib.import_module("actop.sampler")
            from actop.smc import SMCReader
        except ImportError as exc:
            raise GpuProviderError("actop is not installed (install the 'apple' extra)") from exc

        # connect to SMC
        self._smc = SMCReader()
        if not self._smc.available:
            self.shutdown()
            raise GpuProviderError("Apple Silicon initialization failed: SMC unavailable")

        self._apple = actop_lib
        self._utils = utils
        self._registry = registry

        # IOReport sampler for interval power; the first call only primes the delta.
        try:
            self._sampler, _ = sampler_mod.create_sampler(_SAMPLER_INTERVAL_S)
            self._sampler.sample()
        except Exception as exc:
            self.shutdown()
            raise GpuProviderError(f"Apple Silicon IOReport sampler failed: {exc}") from exc

        # "enumerate" devices, even if on apple silicon the SOC is only one per node
        try:
            self._handles = self._enumerate()
        except Exception as exc:
            self.shutdown()
            raise GpuProviderError(f"Apple Silicon device enumeration failed: {exc}") from exc
        if not self._handles:
            self.shutdown()
            raise GpuProviderError("Apple Silicon device enumeration failed.")

    def shutdown(self) -> None:
        for resource in (self._sampler, self._smc):
            if resource is not None:
                with contextlib.suppress(Exception):
                    resource.close()
        self._apple = None
        self._utils = None
        self._registry = None
        self._smc = None
        self._sampler = None
        self._handles = []

    def _enumerate(self) -> list[tuple[GpuDevice, Any]]:
        apple = self.apple

        # query the OS for Apple Silicon GPU Info
        soc_info = apple.api.get_soc_info()
        soc_mem = apple.utils.get_hw_memsize()
        gpu_id = _text(_apple_silicon_gpu_id())

        # build GPU Device Entry
        device = GpuDevice(
            uuid=gpu_id,  # use the IOKit ID as the UUID
            index=0,
            vendor="apple",
            name=_text(soc_info.get("name")),
            pci_bus_id=gpu_id,  # there is no PCI bus on the Apple Silicon Platform
            memory_total_bytes=int(soc_mem),
        )
        return [(device, None)]

    def list_devices(self) -> list[GpuDevice]:
        return [device for device, _ in self._handles]

    def _utilization(self) -> float | None:
        stats = self._module(self._registry).get_gpu_perf_stats()
        if not stats.available:
            return None
        return min(max(float(stats.device_pct) / 100.0, 0.0), 1.0)

    def _power(self) -> float | None:
        with self._lock:
            if self._sampler is None:
                return None
            result = self._sampler.sample()
        if result is None:
            return None
        watts = float(result.cpu_metrics["gpu_W"]) / _SAMPLER_INTERVAL_S
        return max(watts, 0.0)

    def _temperature(self) -> float | None:
        temps = self._smc.read_temperatures().gpu_temps_c
        return float(max(temps)) if temps else None

    def sample(self) -> list[GpuSample]:
        utils = self._module(self._utils)
        now = datetime.now(UTC)
        samples = []
        for device, _ in self._handles:
            try:
                ram = utils.get_ram_metrics_dict()
            except Exception as exc:
                raise GpuProviderError(f"cannot read memory of {device.uuid}: {exc}") from exc
            samples.append(
                GpuSample(
                    uuid=device.uuid,
                    sampled_at=now,
                    memory_used_bytes=int(ram["used_bytes"]),
                    memory_total_bytes=int(ram["total_bytes"]),
                    utilization_ratio=_optional(self._utilization),
                    power_watts=_optional(self._power),
                    temperature_celsius=_optional(self._temperature),
                )
            )
        return samples

    def process_usage(self) -> list[GpuProcessUsage]:
        registry = self._module(self._registry)
        pids = _optional(registry.get_gpu_time_by_pid) or {}
        usage = []
        for device, _ in self._handles:
            for pid in sorted(pids):
                usage.append(
                    GpuProcessUsage(pid=int(pid), gpu_uuid=device.uuid, used_bytes=_rss(int(pid)))
                )
        return usage

    def visibility_env(self, devices: Sequence[GpuDevice]) -> dict[str, str]:
        # there is always one gpu on apple SoCs.
        return {
            "APPLE_DEVICE_ORDER": "IOKIT_DEVICE_ID",
            "APPLE_VISIBLE_DEVICES": ",".join(str(d.index) for d in devices),
        }
