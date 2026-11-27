"""GPU inventory and telemetry models shared across layers."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

GpuVendor = Literal["nvidia", "amd", "apple", "fake"]


class GpuDevice(BaseModel):
    """A physical GPU as reported by the vendor library."""

    model_config = ConfigDict(frozen=True)

    uuid: str
    index: int = Field(ge=0, description="Index as seen by CUDA/HIP device visibility variables.")
    vendor: GpuVendor
    name: str
    pci_bus_id: str
    memory_total_bytes: int = Field(ge=0)
    mig_enabled: bool = False


class GpuSample(BaseModel):
    """Point-in-time telemetry for one GPU. Fields a device cannot report are ``None``."""

    model_config = ConfigDict(frozen=True)

    uuid: str
    sampled_at: datetime
    memory_used_bytes: int = Field(ge=0)
    memory_total_bytes: int = Field(ge=0)
    utilization_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    power_watts: float | None = Field(default=None, ge=0.0)
    temperature_celsius: float | None = None

    @property
    def memory_used_ratio(self) -> float:
        if self.memory_total_bytes == 0:
            return 0.0
        return self.memory_used_bytes / self.memory_total_bytes


class GpuProcessUsage(BaseModel):
    """GPU memory held by one process on one device. ``used_bytes`` is ``None`` when unknown."""

    model_config = ConfigDict(frozen=True)

    pid: int
    gpu_uuid: str
    used_bytes: int | None = None


class NodeInventory(BaseModel):
    node_id: str
    hostname: str
    gpu_vendor: GpuVendor | None
    gpus: list[GpuDevice]
