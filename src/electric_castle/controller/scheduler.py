"""GPU placement. Pure functions: no I/O, deterministic, property-tested."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import groupby

from electric_castle.domain.gpu import GpuDevice
from electric_castle.domain.runtime import Placement
from electric_castle.domain.specs import GpuRequest

MIB = 1024**2
GIB = 1024**3
_EPS = 1e-9


@dataclass(frozen=True)
class DeviceCapacity:
    device: GpuDevice
    present: bool
    reserved_fraction: float  # sum of reserved memory fractions
    exclusive: bool  # held by a whole-GPU instance
    instance_count: int  # instances holding a reservation
    observed_free_bytes: int | None  # from telemetry; None when unknown


@dataclass(frozen=True)
class SchedulingConfig:
    headroom_fraction: float = 0.05
    per_instance_overhead_mib: int = 512
    whole_gpu_utilization: float = 0.90
    free_memory_margin_mib: int = 256


@dataclass(frozen=True)
class Unschedulable:
    reason: str


def _ceil4(value: float) -> float:
    """Round up to 4 decimals so the vLLM flag never asks for less than was reserved."""
    return math.ceil(value * 10_000 - _EPS) / 10_000


def _kind_matches(d: GpuDevice, req: GpuRequest) -> bool:
    """MIG slices serve MIG requests only; a GPU in MIG mode serves nothing itself."""
    if d.mig_enabled:
        return False
    if not d.is_mig:
        return not req.wants_mig
    if req.mig_profile is None:
        return req.wants_mig  # pinned to slices
    return req.mig_profile in ("any", d.mig_profile)


def _eligible(cap: DeviceCapacity, req: GpuRequest) -> bool:
    d = cap.device
    return (
        cap.present
        and _kind_matches(d, req)
        and (req.vendor is None or d.vendor == req.vendor)
        and (req.pin_uuids is None or d.uuid in req.pin_uuids)
    )


def headroom_after(cap: DeviceCapacity, fraction: float, cfg: SchedulingConfig) -> float:
    """Capacity left on a device if one more instance with ``fraction`` were placed."""
    total = cap.device.memory_total_bytes
    overhead = cfg.per_instance_overhead_mib * MIB / total if total else 1.0
    used = cap.reserved_fraction + fraction + overhead * (cap.instance_count + 1)
    return (1.0 - cfg.headroom_fraction) - used


def _fits_fraction(cap: DeviceCapacity, fraction: float, cfg: SchedulingConfig) -> bool:
    if cap.exclusive or headroom_after(cap, fraction, cfg) < -_EPS:
        return False
    if cap.observed_free_bytes is None:
        return True
    needed = fraction * cap.device.memory_total_bytes + cfg.free_memory_margin_mib * MIB
    return cap.observed_free_bytes >= needed


def _fits_whole(cap: DeviceCapacity, utilization: float, cfg: SchedulingConfig) -> bool:
    if cap.exclusive or cap.instance_count or cap.reserved_fraction > _EPS:
        return False
    if cap.observed_free_bytes is None:
        return True
    return cap.observed_free_bytes >= utilization * cap.device.memory_total_bytes


def place(
    req: GpuRequest, devices: list[DeviceCapacity], cfg: SchedulingConfig
) -> Placement | Unschedulable:
    candidates = sorted((c for c in devices if _eligible(c, req)), key=lambda c: c.device.index)
    if req.pin_uuids is not None and len(candidates) != len(req.pin_uuids):
        known = {c.device.uuid for c in candidates}
        missing = sorted(set(req.pin_uuids) - known)
        return Unschedulable(f"pinned GPUs not available: {', '.join(missing)}")
    if not candidates and req.mig_profile is not None:
        return Unschedulable(f"no MIG slice with profile {req.mig_profile!r} on this node")
    if len(candidates) < req.count:
        return Unschedulable(
            f"needs {req.count} GPU(s), {len(candidates)} eligible GPU(s) on this node"
        )
    if req.mode == "whole":
        return _place_whole(req, candidates, cfg)
    return _place_fraction(req, candidates, cfg)


def _place_whole(
    req: GpuRequest, candidates: list[DeviceCapacity], cfg: SchedulingConfig
) -> Placement | Unschedulable:
    utilization = req.utilization or cfg.whole_gpu_utilization
    free = [c for c in candidates if _fits_whole(c, utilization, cfg)]
    # Tensor-parallel ranks should be identical devices: group by model, lowest indices first.
    by_name = sorted(free, key=lambda c: (c.device.name, c.device.index))
    options = []
    for _name, group in groupby(by_name, key=lambda c: c.device.name):
        members = list(group)
        if len(members) >= req.count:
            options.append(members[: req.count])
    if not options:
        return Unschedulable(
            f"needs {req.count} free GPU(s) of the same model, {len(free)} free GPU(s)"
        )
    chosen = min(options, key=lambda opt: [c.device.index for c in opt])
    return Placement(
        gpu_uuids=[c.device.uuid for c in sorted(chosen, key=lambda c: c.device.index)],
        memory_fraction=_ceil4(utilization),
        exclusive=True,
        tensor_parallel_size=req.count,
    )


def _place_fraction(
    req: GpuRequest, candidates: list[DeviceCapacity], cfg: SchedulingConfig
) -> Placement | Unschedulable:
    best: tuple[float, list[int], list[DeviceCapacity], float] | None = None
    # Ranks share one --gpu-memory-utilization value, so they must have the same memory size.
    by_size = sorted(candidates, key=lambda c: (c.device.memory_total_bytes, c.device.index))
    for total, group in groupby(by_size, key=lambda c: c.device.memory_total_bytes):
        if req.memory_fraction is not None:
            fraction = _ceil4(req.memory_fraction)
        else:
            assert req.memory_gib is not None
            fraction = _ceil4(req.memory_gib * GIB / total) if total else 2.0
        if fraction > 1:
            continue
        fitting = [c for c in group if _fits_fraction(c, fraction, cfg)]
        if len(fitting) < req.count:
            continue
        # Best fit: the devices left with the least room, which keeps large holes elsewhere.
        fitting.sort(key=lambda c: (headroom_after(c, fraction, cfg), c.device.index))
        chosen = fitting[: req.count]
        score = sum(headroom_after(c, fraction, cfg) for c in chosen)
        key = (score, sorted(c.device.index for c in chosen))
        if best is None or key < (best[0], best[1]):
            best = (score, key[1], chosen, fraction)
    if best is None:
        what = (
            f"{req.memory_fraction:.0%} of memory"
            if req.memory_fraction is not None
            else f"{req.memory_gib:g} GiB"
        )
        return Unschedulable(f"no {req.count} GPU(s) with {what} free")
    _, _, chosen, fraction = best
    return Placement(
        gpu_uuids=[c.device.uuid for c in sorted(chosen, key=lambda c: c.device.index)],
        memory_fraction=fraction,
        exclusive=False,
        tensor_parallel_size=req.count,
    )
