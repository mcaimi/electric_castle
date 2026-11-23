from __future__ import annotations

import sys

import pytest

from electric_castle.gpu.amd import AmdSmiProvider
from electric_castle.gpu.base import GpuProviderError

from .stubs import StubGpu, make_amdsmi

GIB = 1024**3


def _gpus() -> list[StubGpu]:
    # Reported out of PCI order on purpose: indices must follow BDF order.
    return [
        StubGpu("uuid-b", "MI300X", "0000:C1:00.0", 192 * GIB, util="N/A", power="N/A",
                temp=None),
        StubGpu("uuid-a", "MI300X", "0000:11:00.0", 192 * GIB, used=20 * GIB, util=42,
                power=600, temp=55, procs=[(777, 19 * GIB), (778, None)]),
    ]  # fmt: skip


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> AmdSmiProvider:
    monkeypatch.setitem(sys.modules, "amdsmi", make_amdsmi(_gpus()))
    p = AmdSmiProvider()
    p.init()
    return p


def test_indices_follow_pci_order(provider: AmdSmiProvider) -> None:
    devices = provider.list_devices()
    assert [(d.index, d.uuid, d.pci_bus_id) for d in devices] == [
        (0, "uuid-a", "0000:11:00.0"),
        (1, "uuid-b", "0000:c1:00.0"),
    ]
    assert all(d.vendor == "amd" and d.name == "MI300X" for d in devices)


def test_sample_handles_na_values(provider: AmdSmiProvider) -> None:
    a, b = provider.sample()
    assert a.uuid == "uuid-a"
    assert a.memory_used_bytes == 20 * GIB
    assert a.utilization_ratio == pytest.approx(0.42)
    assert a.power_watts == 600.0
    assert a.temperature_celsius == 55.0
    assert b.utilization_ratio is None
    assert b.power_watts is None
    assert b.temperature_celsius == 71.0  # falls back to the hotspot sensor


def test_process_usage(provider: AmdSmiProvider) -> None:
    usage = provider.process_usage()
    assert [(u.pid, u.gpu_uuid, u.used_bytes) for u in usage] == [
        (777, "uuid-a", 19 * GIB),
        (778, "uuid-a", None),
    ]


def test_visibility_modes(monkeypatch: pytest.MonkeyPatch, provider: AmdSmiProvider) -> None:
    devices = provider.list_devices()
    assert provider.visibility_env(devices[1:]) == {
        "HIP_VISIBLE_DEVICES": "1",
        "CUDA_VISIBLE_DEVICES": "1",
    }
    rocr = AmdSmiProvider(visibility="rocr")
    rocr.init()
    assert rocr.visibility_env(devices) == {"ROCR_VISIBLE_DEVICES": "0,1"}


def test_init_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "amdsmi", make_amdsmi([], fail_init=True))
    with pytest.raises(GpuProviderError, match="INIT_ERROR"):
        AmdSmiProvider().init()
