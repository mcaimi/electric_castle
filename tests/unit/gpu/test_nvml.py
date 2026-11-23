from __future__ import annotations

import sys

import pytest

from electric_castle.gpu.base import GpuProviderError
from electric_castle.gpu.nvml import NvmlProvider

from .stubs import StubGpu, make_pynvml

GIB = 1024**3


def _gpus() -> list[StubGpu]:
    return [
        StubGpu("GPU-aaa", "NVIDIA A100", "00000000:17:00.0", 80 * GIB, used=10 * GIB,
                procs=[(4242, 9 * GIB), (4343, None)]),
        StubGpu("GPU-bbb", "NVIDIA A100", "00000000:65:00.0", 80 * GIB,
                util=None, power=None, temp=None, mig=None),
    ]  # fmt: skip


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> NvmlProvider:
    monkeypatch.setitem(sys.modules, "pynvml", make_pynvml(_gpus()))
    p = NvmlProvider()
    p.init()
    return p


def test_inventory(provider: NvmlProvider) -> None:
    devices = provider.list_devices()
    assert [(d.uuid, d.index, d.name, d.pci_bus_id) for d in devices] == [
        ("GPU-aaa", 0, "NVIDIA A100", "00000000:17:00.0"),
        ("GPU-bbb", 1, "NVIDIA A100", "00000000:65:00.0"),
    ]
    assert all(d.vendor == "nvidia" and not d.mig_enabled for d in devices)


def test_sample_converts_units_and_tolerates_unsupported(provider: NvmlProvider) -> None:
    a, b = provider.sample()
    assert a.memory_used_bytes == 10 * GIB
    assert a.utilization_ratio == pytest.approx(0.10)
    assert a.power_watts == pytest.approx(150.0)
    assert a.temperature_celsius == 50.0
    assert (b.utilization_ratio, b.power_watts, b.temperature_celsius) == (None, None, None)


def test_process_usage(provider: NvmlProvider) -> None:
    usage = provider.process_usage()
    assert [(u.pid, u.gpu_uuid, u.used_bytes) for u in usage] == [
        (4242, "GPU-aaa", 9 * GIB),
        (4343, "GPU-aaa", None),
    ]


def test_visibility(provider: NvmlProvider) -> None:
    env = provider.visibility_env(provider.list_devices())
    assert env == {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0,1"}


def test_init_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pynvml", make_pynvml([], fail_init=True))
    with pytest.raises(GpuProviderError, match="Driver Not Loaded"):
        NvmlProvider().init()


def test_missing_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pynvml", None)
    with pytest.raises(GpuProviderError, match="nvidia"):
        NvmlProvider().init()


def test_use_before_init() -> None:
    with pytest.raises(GpuProviderError):
        NvmlProvider().sample()
