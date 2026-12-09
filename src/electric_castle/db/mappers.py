"""ORM → domain converters."""

from __future__ import annotations

from typing import cast

from electric_castle.db.models import Gpu
from electric_castle.domain.gpu import DeviceKind, GpuDevice, GpuVendor


def gpu_to_device(row: Gpu) -> GpuDevice:
    return GpuDevice(
        uuid=row.uuid,
        index=row.index,
        vendor=cast(GpuVendor, row.vendor),
        name=row.name,
        pci_bus_id=row.pci_bus_id,
        memory_total_bytes=row.memory_total_bytes,
        mig_enabled=row.mig_enabled,
        kind=cast(DeviceKind, row.kind),
        parent_uuid=row.parent_uuid,
        mig_profile=row.mig_profile,
        mig_gi_id=row.mig_gi_id,
        mig_ci_id=row.mig_ci_id,
    )
