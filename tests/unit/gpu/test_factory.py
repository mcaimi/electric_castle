from __future__ import annotations

import sys

import pytest

from electric_castle.config import GpuSettings
from electric_castle.gpu.amd import AmdSmiProvider
from electric_castle.gpu.base import GpuProviderError, NoGpuProvider
from electric_castle.gpu.factory import create_provider
from electric_castle.gpu.fake import FakeProvider
from electric_castle.gpu.nvml import NvmlProvider

from .stubs import StubGpu, make_amdsmi, make_pynvml


def _gpu() -> StubGpu:
    return StubGpu("GPU-x", "X", "0000:01:00.0", 1024)


def test_fake(monkeypatch: pytest.MonkeyPatch) -> None:
    p = create_provider(GpuSettings(provider="fake", fake_devices=[{"memory_gib": 16}]))
    assert isinstance(p, FakeProvider)
    assert p.initialized
    assert len(p.list_devices()) == 1


def test_fake_with_mig_slices() -> None:
    settings = GpuSettings(
        provider="fake",
        fake_devices=[
            {"memory_gib": 80, "mig_slices": [{"profile": "3g.40gb", "memory_gib": 40}]},
            {"memory_gib": 80},
        ],
    )
    p = create_provider(settings)
    assert [d.kind for d in p.list_devices()] == ["gpu", "mig", "gpu"]


def test_fake_mig_slices_must_fit() -> None:
    with pytest.raises(ValueError, match="exceed the device memory"):
        GpuSettings(
            provider="fake",
            fake_devices=[{"memory_gib": 10, "mig_slices": [{"profile": "x", "memory_gib": 20}]}],
        )


def test_auto_prefers_nvidia(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pynvml", make_pynvml([_gpu()]))
    monkeypatch.setitem(sys.modules, "amdsmi", make_amdsmi([_gpu()]))
    assert isinstance(create_provider(GpuSettings()), NvmlProvider)


def test_auto_falls_through_to_amd(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pynvml", make_pynvml([]))  # loads, but no devices
    monkeypatch.setitem(sys.modules, "amdsmi", make_amdsmi([_gpu()]))
    assert isinstance(create_provider(GpuSettings()), AmdSmiProvider)


def test_auto_without_gpus_never_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pynvml", make_pynvml([], fail_init=True))
    monkeypatch.setitem(sys.modules, "amdsmi", None)
    p = create_provider(GpuSettings())
    assert isinstance(p, NoGpuProvider)
    assert p.list_devices() == []


def test_explicit_vendor_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pynvml", make_pynvml([], fail_init=True))
    with pytest.raises(GpuProviderError):
        create_provider(GpuSettings(provider="nvidia"))
