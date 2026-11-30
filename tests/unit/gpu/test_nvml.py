from __future__ import annotations

import sys

import pytest

from electric_castle.gpu.base import GpuProviderError
from electric_castle.gpu.nvml import NvmlProvider

from .stubs import StubGpu, StubMig, make_pynvml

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


def _mig_gpus() -> list[StubGpu]:
    return [
        StubGpu("GPU-mig", "NVIDIA A100-SXM4-80GB", "00000000:17:00.0", 80 * GIB, used=12 * GIB,
                mig=True, procs=[(4242, None), (4343, None)],
                mig_devices=[
                    StubMig("MIG-111", "NVIDIA A100-SXM4-80GB MIG 3g.40gb", 40 * GIB,
                            used=10 * GIB, procs=[(4242, 9 * GIB)]),
                    None,
                    StubMig("MIG-222", "NVIDIA A100-SXM4-80GB", 20 * GIB, gi=None, ci=None,
                            slices=2, procs=[(4343, None)]),
                ]),
        StubGpu("GPU-full", "NVIDIA A100-SXM4-80GB", "00000000:65:00.0", 80 * GIB),
        StubGpu("GPU-pend", "NVIDIA A100-SXM4-80GB", "00000000:b3:00.0", 80 * GIB,
                mig=False, mig_pending=True,
                mig_devices=[StubMig("MIG-never", "x MIG 7g.80gb", 80 * GIB)]),
    ]  # fmt: skip


@pytest.fixture
def mig_provider(monkeypatch: pytest.MonkeyPatch) -> NvmlProvider:
    monkeypatch.setitem(sys.modules, "pynvml", make_pynvml(_mig_gpus()))
    p = NvmlProvider()
    p.init()
    return p


def test_mig_inventory(mig_provider: NvmlProvider) -> None:
    devices = mig_provider.list_devices()
    assert [(d.uuid, d.kind, d.parent_uuid, d.mig_profile, d.index) for d in devices] == [
        ("GPU-mig", "gpu", None, None, 0),
        ("MIG-111", "mig", "GPU-mig", "3g.40gb", 0),
        ("MIG-222", "mig", "GPU-mig", "2g.20gb", 0),  # profile from attributes
        ("GPU-full", "gpu", None, None, 1),
        ("GPU-pend", "gpu", None, None, 2),  # pending MIG mode is not MIG yet
    ]
    parent, s1, s2, _full, pend = devices
    assert parent.mig_enabled
    assert not pend.mig_enabled
    assert (s1.memory_total_bytes, s1.pci_bus_id) == (40 * GIB, parent.pci_bus_id)
    assert (s1.mig_gi_id, s1.mig_ci_id) == (1, 0)
    assert (s2.mig_gi_id, s2.mig_ci_id) == (None, None)


def test_mig_sample_reports_memory_only(mig_provider: NvmlProvider) -> None:
    samples = {s.uuid: s for s in mig_provider.sample()}
    s1 = samples["MIG-111"]
    assert (s1.memory_used_bytes, s1.memory_total_bytes) == (10 * GIB, 40 * GIB)
    assert (s1.utilization_ratio, s1.power_watts, s1.temperature_celsius) == (None, None, None)
    assert samples["GPU-mig"].power_watts == pytest.approx(150.0)


def test_mig_process_usage_is_attributed_to_slices(mig_provider: NvmlProvider) -> None:
    usage = [(u.pid, u.gpu_uuid, u.used_bytes) for u in mig_provider.process_usage()]
    assert (4242, "MIG-111", 9 * GIB) in usage
    assert (4343, "MIG-222", None) in usage
    # The parent lists every PID but no memory, so nothing is counted twice.
    assert [u for u in usage if u[1] == "GPU-mig"] == [
        (4242, "GPU-mig", None),
        (4343, "GPU-mig", None),
    ]


def test_mig_visibility(mig_provider: NvmlProvider) -> None:
    by_uuid = {d.uuid: d for d in mig_provider.list_devices()}
    assert mig_provider.visibility_env([by_uuid["MIG-222"]]) == {"CUDA_VISIBLE_DEVICES": "MIG-222"}
    with pytest.raises(GpuProviderError):
        mig_provider.visibility_env([by_uuid["MIG-111"], by_uuid["GPU-full"]])
