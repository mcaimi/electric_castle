"""GPU inventory and telemetry models shared across layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

GpuVendor = Literal["nvidia", "amd", "apple", "fake"]
DeviceKind = Literal["gpu", "mig"]


class GpuDevice(BaseModel):
    """A schedulable device as reported by the vendor library.

    ``kind="gpu"`` is a physical GPU. ``kind="mig"`` is a MIG slice of the GPU ``parent_uuid``:
    it carries the parent's ``index`` and ``pci_bus_id`` and is addressed by its own UUID.
    """

    model_config = ConfigDict(frozen=True)

    uuid: str
    index: int = Field(ge=0, description="Index as seen by CUDA/HIP device visibility variables.")
    vendor: GpuVendor
    name: str
    pci_bus_id: str
    memory_total_bytes: int = Field(ge=0)
    mig_enabled: bool = False
    kind: DeviceKind = "gpu"
    parent_uuid: str | None = None
    mig_profile: str | None = None
    mig_gi_id: int | None = None
    mig_ci_id: int | None = None

    @model_validator(mode="after")
    def _consistent_kind(self) -> Self:
        if self.kind == "mig":
            if self.parent_uuid is None or self.mig_profile is None:
                raise ValueError("a MIG slice needs parent_uuid and mig_profile")
            if self.mig_enabled:
                raise ValueError("a MIG slice cannot itself have MIG enabled")
        elif any(
            v is not None
            for v in (self.parent_uuid, self.mig_profile, self.mig_gi_id, self.mig_ci_id)
        ):
            raise ValueError("MIG fields apply to kind='mig' only")
        return self

    @property
    def is_mig(self) -> bool:
        return self.kind == "mig"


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


@dataclass
class GpuTelemetry:
    """Latest telemetry. Readers get a consistent snapshot because fields are swapped together."""

    samples: dict[str, GpuSample] = field(default_factory=dict)
    processes: dict[str, list[GpuProcessUsage]] = field(default_factory=dict)
    updated_at: datetime | None = None
    last_error: str | None = None

    def sample_for(self, uuid: str) -> GpuSample | None:
        return self.samples.get(uuid)

    def processes_for(self, uuid: str) -> list[GpuProcessUsage]:
        return self.processes.get(uuid, [])


class NodeInventory(BaseModel):
    node_id: str
    hostname: str
    gpu_vendor: GpuVendor | None
    gpus: list[GpuDevice]
