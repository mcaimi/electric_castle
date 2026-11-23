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
