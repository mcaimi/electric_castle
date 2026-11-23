"""GPU provider interface.

Implementations wrap blocking vendor libraries; async callers must use ``asyncio.to_thread``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from electric_castle.domain.gpu import GpuDevice, GpuProcessUsage, GpuSample, GpuVendor


class GpuProviderError(Exception):
    """The vendor library is unavailable or failed."""


class GpuProvider(ABC):
    vendor: GpuVendor | None

    @abstractmethod
    def init(self) -> None:
        """Load and initialize the vendor library. Raises ``GpuProviderError`` on failure."""

    @abstractmethod
    def shutdown(self) -> None: ...

    @abstractmethod
    def list_devices(self) -> list[GpuDevice]: ...

    @abstractmethod
    def sample(self) -> list[GpuSample]: ...

    @abstractmethod
    def process_usage(self) -> list[GpuProcessUsage]: ...

    @abstractmethod
    def visibility_env(self, devices: Sequence[GpuDevice]) -> dict[str, str]:
        """Environment variables restricting a child process to ``devices``."""


class NoGpuProvider(GpuProvider):
    """Used when no supported GPU library is present."""

    vendor = None

    def init(self) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def list_devices(self) -> list[GpuDevice]:
        return []

    def sample(self) -> list[GpuSample]:
        return []

    def process_usage(self) -> list[GpuProcessUsage]:
        return []

    def visibility_env(self, devices: Sequence[GpuDevice]) -> dict[str, str]:
        if devices:
            raise GpuProviderError("no GPU provider available")
        return {}


def cuda_visibility_env(devices: Sequence[GpuDevice]) -> dict[str, str]:
    """NVIDIA-style visibility using PCI-ordered integer indices (matches NVML enumeration)."""
    return {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": ",".join(str(d.index) for d in devices),
    }
