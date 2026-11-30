from __future__ import annotations

from dataclasses import replace
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from electric_castle.controller.scheduler import (
    GIB,
    MIB,
    DeviceCapacity,
    SchedulingConfig,
    Unschedulable,
    headroom_after,
    place,
)
from electric_castle.domain.gpu import GpuDevice
from electric_castle.domain.runtime import Placement
from electric_castle.domain.specs import GpuRequest

CFG = SchedulingConfig(headroom_fraction=0.05, per_instance_overhead_mib=512)


def dev(index: int, gib: int = 80, name: str = "A100", **kw: Any) -> DeviceCapacity:
    defaults: dict[str, Any] = {
        "present": True,
        "reserved_fraction": 0.0,
        "exclusive": False,
        "instance_count": 0,
        "observed_free_bytes": None,
    }
    defaults.update(kw)
    device = GpuDevice(
        uuid=f"gpu-{index}",
        index=index,
        vendor="nvidia",
        name=name,
        pci_bus_id=f"0000:{index:02x}:00.0",
        memory_total_bytes=gib * GIB,
        mig_enabled=bool(defaults.pop("mig", False)),
    )
    return DeviceCapacity(device=device, **defaults)


def mig(
    n: int, profile: str = "3g.40gb", gib: int = 40, parent: int = 0, **kw: Any
) -> DeviceCapacity:
    defaults: dict[str, Any] = {
        "present": True,
        "reserved_fraction": 0.0,
        "exclusive": False,
        "instance_count": 0,
        "observed_free_bytes": None,
    }
    defaults.update(kw)
    device = GpuDevice(
        uuid=f"MIG-{parent}-{n}",
        index=parent,
        vendor="nvidia",
        name=f"A100 MIG {profile}",
        pci_bus_id=f"0000:{parent:02x}:00.0",
        memory_total_bytes=gib * GIB,
        kind="mig",
        parent_uuid=f"gpu-{parent}",
        mig_profile=profile,
    )
    return DeviceCapacity(device=device, **defaults)


def frac(f: float, count: int = 1, **kw: Any) -> GpuRequest:
    return GpuRequest(memory_fraction=f, count=count, **kw)


def test_fraction_best_fit_packs_onto_busiest_gpu() -> None:
    devices = [dev(0), dev(1, reserved_fraction=0.5, instance_count=1), dev(2)]
    result = place(frac(0.3), devices, CFG)
    assert isinstance(result, Placement)
    assert result.gpu_uuids == ["gpu-1"]
    assert not result.exclusive
    assert result.memory_fraction == 0.3


def test_fraction_respects_headroom_and_overhead() -> None:
    # Capacity 0.95; overhead 512 MiB / 80 GiB = 0.00625 per instance, two instances.
    devices = [dev(0, reserved_fraction=0.6, instance_count=1)]
    assert isinstance(place(frac(0.34), devices, CFG), Unschedulable)  # 0.9525
    assert isinstance(place(frac(0.33), devices, CFG), Placement)  # 0.9425


def test_memory_gib_is_converted_per_device_size() -> None:
    result = place(GpuRequest(memory_gib=20), [dev(0, gib=80)], CFG)
    assert isinstance(result, Placement)
    assert result.memory_fraction == 0.25


def test_memory_fraction_rounds_up() -> None:
    result = place(GpuRequest(memory_gib=10), [dev(0, gib=24)], CFG)
    assert isinstance(result, Placement)
    assert result.memory_fraction == 0.4167  # 10/24 = 0.41666..


def test_tensor_parallel_needs_same_size_devices() -> None:
    devices = [dev(0, gib=80), dev(1, gib=24), dev(2, gib=80)]
    result = place(frac(0.5, count=2), devices, CFG)
    assert isinstance(result, Placement)
    assert result.gpu_uuids == ["gpu-0", "gpu-2"]
    assert result.tensor_parallel_size == 2


def test_exclusive_gpus_are_never_shared() -> None:
    devices = [dev(0, exclusive=True, reserved_fraction=0.9, instance_count=1), dev(1)]
    result = place(frac(0.1), devices, CFG)
    assert isinstance(result, Placement)
    assert result.gpu_uuids == ["gpu-1"]


def test_whole_requires_empty_gpus() -> None:
    devices = [dev(0, reserved_fraction=0.1, instance_count=1), dev(1), dev(2)]
    result = place(GpuRequest(mode="whole", count=2), devices, CFG)
    assert isinstance(result, Placement)
    assert result.gpu_uuids == ["gpu-1", "gpu-2"]
    assert result.exclusive
    assert result.memory_fraction == 0.9
    assert isinstance(place(GpuRequest(mode="whole", count=3), devices, CFG), Unschedulable)


def test_whole_prefers_same_model() -> None:
    devices = [dev(0, name="L4"), dev(1, name="H100"), dev(2, name="L4")]
    result = place(GpuRequest(mode="whole", count=2), devices, CFG)
    assert isinstance(result, Placement)
    assert result.gpu_uuids == ["gpu-0", "gpu-2"]


def test_whole_utilization_override_and_foreign_memory() -> None:
    req = GpuRequest(mode="whole", utilization=0.8)
    busy = dev(0, observed_free_bytes=int(0.5 * 80 * GIB))  # something else uses half the GPU
    assert isinstance(place(req, [busy], CFG), Unschedulable)
    result = place(req, [busy, dev(1, observed_free_bytes=80 * GIB)], CFG)
    assert isinstance(result, Placement)
    assert result.gpu_uuids == ["gpu-1"]
    assert result.memory_fraction == 0.8


def test_observed_free_memory_guards_fraction() -> None:
    nearly_full = dev(0, observed_free_bytes=10 * GIB)
    assert isinstance(place(frac(0.2), [nearly_full], CFG), Unschedulable)


def test_filters_absent_mig_vendor_and_pins() -> None:
    devices = [dev(0, present=False), dev(1, mig=True), dev(2), dev(3)]
    result = place(frac(0.1, pin_uuids=["gpu-3"]), devices, CFG)
    assert isinstance(result, Placement)
    assert result.gpu_uuids == ["gpu-3"]
    result = place(frac(0.1, pin_uuids=["gpu-0"]), devices, CFG)
    assert isinstance(result, Unschedulable)
    assert "gpu-0" in result.reason
    assert isinstance(place(frac(0.1, vendor="amd"), devices, CFG), Unschedulable)


def test_mig_slices_only_serve_mig_requests() -> None:
    devices = [dev(0, mig=True), mig(0), mig(1, "1g.10gb", 10), dev(1)]
    result = place(frac(0.1), devices, CFG)
    assert isinstance(result, Placement)
    assert result.gpu_uuids == ["gpu-1"]  # never the parent, never a slice

    result = place(frac(0.5, mig_profile="1g.10gb"), devices, CFG)
    assert isinstance(result, Placement)
    assert result.gpu_uuids == ["MIG-0-1"]
    assert result.tensor_parallel_size == 1

    result = place(GpuRequest(mode="whole", mig_profile="3g.40gb"), devices, CFG)
    assert isinstance(result, Placement)
    assert (result.gpu_uuids, result.exclusive) == (["MIG-0-0"], True)

    result = place(frac(0.1, pin_uuids=["MIG-0-0"]), devices, CFG)
    assert isinstance(result, Placement)
    assert result.gpu_uuids == ["MIG-0-0"]

    result = place(frac(0.1, mig_profile="7g.80gb"), devices, CFG)
    assert isinstance(result, Unschedulable)
    assert "7g.80gb" in result.reason


def test_mig_any_profile_best_fit() -> None:
    devices = [mig(0), mig(1, reserved_fraction=0.5, instance_count=1)]
    result = place(frac(0.2, mig_profile="any"), devices, CFG)
    assert isinstance(result, Placement)
    assert result.gpu_uuids == ["MIG-0-1"]  # the fuller slice


def test_mig_fraction_uses_slice_memory() -> None:
    result = place(GpuRequest(memory_gib=10, mig_profile="any"), [mig(0, gib=40)], CFG)
    assert isinstance(result, Placement)
    assert result.memory_fraction == 0.25
    full = place(GpuRequest(memory_gib=50, mig_profile="any"), [mig(0, gib=40)], CFG)
    assert isinstance(full, Unschedulable)


def test_deterministic() -> None:
    devices = [dev(i) for i in range(4)]
    assert place(frac(0.25, count=2), devices, CFG) == place(frac(0.25, count=2), devices, CFG)


# -- properties ---------------------------------------------------------------------------

requests = st.one_of(
    st.builds(
        GpuRequest,
        mode=st.just("fraction"),
        count=st.integers(1, 3),
        memory_fraction=st.floats(0.01, 1.0),
    ),
    st.builds(
        GpuRequest,
        mode=st.just("fraction"),
        count=st.integers(1, 2),
        memory_gib=st.floats(0.5, 90.0),
    ),
    st.builds(GpuRequest, mode=st.just("whole"), count=st.integers(1, 3)),
    st.builds(
        GpuRequest,
        mode=st.just("fraction"),
        memory_fraction=st.floats(0.01, 1.0),
        mig_profile=st.sampled_from(["any", "1g.10gb", "3g.40gb"]),
    ),
    st.builds(GpuRequest, mode=st.just("whole"), mig_profile=st.sampled_from(["any", "3g.40gb"])),
)


def _apply(devices: list[DeviceCapacity], p: Placement) -> list[DeviceCapacity]:
    out = []
    for d in devices:
        if d.device.uuid in p.gpu_uuids:
            d = replace(
                d,
                reserved_fraction=d.reserved_fraction + p.memory_fraction,
                instance_count=d.instance_count + 1,
                exclusive=d.exclusive or p.exclusive,
            )
        out.append(d)
    return out


@settings(max_examples=300, deadline=None)
@given(
    sizes=st.lists(st.sampled_from([24, 48, 80]), min_size=1, max_size=6),
    reqs=st.lists(requests, min_size=1, max_size=12),
)
def test_placements_never_overcommit(sizes: list[int], reqs: list[GpuRequest]) -> None:
    devices = [dev(i, gib=g) for i, g in enumerate(sizes)]
    # One GPU in MIG mode with two slices: neither it nor its slices may serve plain requests.
    devices += [
        dev(len(sizes), mig=True),
        mig(0, parent=len(sizes)),
        mig(1, "1g.10gb", 10, parent=len(sizes)),
    ]
    owners: dict[str, list[bool]] = {d.device.uuid: [] for d in devices}
    for req in reqs:
        result = place(req, devices, CFG)
        if isinstance(result, Unschedulable):
            continue
        assert len(result.gpu_uuids) == req.count == result.tensor_parallel_size
        assert f"gpu-{len(sizes)}" not in result.gpu_uuids, "placed on a GPU in MIG mode"
        on_slices = [u.startswith("MIG-") for u in result.gpu_uuids]
        assert all(on_slices) if req.wants_mig else not any(on_slices)
        assert len(set(result.gpu_uuids)) == req.count
        for uuid in result.gpu_uuids:
            owners[uuid].append(result.exclusive)
        devices = _apply(devices, result)

    for d in devices:
        flags = owners[d.device.uuid]
        if any(flags):
            assert flags == [True], "an exclusive GPU was shared"
        elif flags:
            overhead = CFG.per_instance_overhead_mib * MIB / d.device.memory_total_bytes
            used = d.reserved_fraction + overhead * d.instance_count
            assert used <= 1 - CFG.headroom_fraction + 1e-9
            # Consistent with the scheduler's own accounting.
            assert headroom_after(replace(d, instance_count=d.instance_count - 1), 0, CFG) >= -1e-9
