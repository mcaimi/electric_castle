from __future__ import annotations

import pytest

from electric_castle.gpu.base import GpuProviderError
from electric_castle.gpu.fake import GIB, FakeProvider


def _provider() -> FakeProvider:
    p = FakeProvider([("A", 80), ("B", 24)])
    p.init()
    return p


def test_devices_are_deterministic() -> None:
    devices = _provider().list_devices()
    assert [(d.uuid, d.index, d.memory_total_bytes) for d in devices] == [
        ("GPU-fake-0000", 0, 80 * GIB),
        ("GPU-fake-0001", 1, 24 * GIB),
    ]
    assert len({d.pci_bus_id for d in devices}) == 2


def test_memory_follows_process_usage() -> None:
    p = _provider()
    p.set_process_usage(100, "GPU-fake-0000", 10 * GIB)
    p.set_process_usage(101, "GPU-fake-0000", 5 * GIB)
    p.set_process_usage(100, "GPU-fake-0001", 1 * GIB)
    used = {s.uuid: s.memory_used_bytes for s in p.sample()}
    assert used == {"GPU-fake-0000": 15 * GIB, "GPU-fake-0001": 1 * GIB}
    assert {(u.pid, u.gpu_uuid) for u in p.process_usage()} == {
        (100, "GPU-fake-0000"),
        (101, "GPU-fake-0000"),
        (100, "GPU-fake-0001"),
    }

    p.clear_process(100)
    used = {s.uuid: s.memory_used_bytes for s in p.sample()}
    assert used == {"GPU-fake-0000": 5 * GIB, "GPU-fake-0001": 0}


def test_utilization_and_visibility() -> None:
    p = _provider()
    p.set_utilization("GPU-fake-0001", 0.5)
    sample = {s.uuid: s for s in p.sample()}["GPU-fake-0001"]
    assert sample.utilization_ratio == 0.5
    assert sample.power_watts is not None
    assert sample.power_watts > 50
    env = p.visibility_env(p.list_devices()[1:])
    assert env == {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "1"}


def _mig_provider() -> FakeProvider:
    p = FakeProvider([("A", 80), ("B", 24)], mig={0: [("3g.40gb", 40), ("1g.10gb", 10)]})
    p.init()
    return p


def test_mig_slices_follow_their_parent() -> None:
    devices = _mig_provider().list_devices()
    assert [(d.uuid, d.kind, d.parent_uuid, d.mig_profile) for d in devices] == [
        ("GPU-fake-0000", "gpu", None, None),
        ("MIG-fake-0000-00", "mig", "GPU-fake-0000", "3g.40gb"),
        ("MIG-fake-0000-01", "mig", "GPU-fake-0000", "1g.10gb"),
        ("GPU-fake-0001", "gpu", None, None),
    ]
    assert devices[0].mig_enabled
    assert not devices[3].mig_enabled
    assert devices[1].memory_total_bytes == 40 * GIB


def test_mig_samples_memory_only_and_roll_up() -> None:
    p = _mig_provider()
    p.set_process_usage(100, "MIG-fake-0000-00", 4 * GIB)
    samples = {s.uuid: s for s in p.sample()}
    assert samples["MIG-fake-0000-00"].memory_used_bytes == 4 * GIB
    assert samples["GPU-fake-0000"].memory_used_bytes == 4 * GIB
    mig = samples["MIG-fake-0000-00"]
    assert (mig.utilization_ratio, mig.power_watts, mig.temperature_celsius) == (None, None, None)
    assert samples["GPU-fake-0000"].power_watts is not None


def test_mig_visibility_uses_the_slice_uuid() -> None:
    p = _mig_provider()
    by_uuid = {d.uuid: d for d in p.list_devices()}
    assert p.visibility_env([by_uuid["MIG-fake-0000-01"]]) == {
        "CUDA_VISIBLE_DEVICES": "MIG-fake-0000-01"
    }
    with pytest.raises(GpuProviderError, match="exactly one MIG slice"):
        p.visibility_env([by_uuid["MIG-fake-0000-00"], by_uuid["MIG-fake-0000-01"]])
    with pytest.raises(GpuProviderError, match="exactly one MIG slice"):
        p.visibility_env([by_uuid["MIG-fake-0000-00"], by_uuid["GPU-fake-0001"]])


def test_mig_for_unknown_device_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown fake devices"):
        FakeProvider([("A", 80)], mig={3: [("1g.10gb", 10)]})
