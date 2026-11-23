from __future__ import annotations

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
