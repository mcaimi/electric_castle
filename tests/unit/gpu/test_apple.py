from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import psutil
import pytest

from electric_castle.gpu.apple import AppleProvider
from electric_castle.gpu.base import GpuProviderError

GIB = 1024**3


class StubSampler:
    def __init__(self, results: list[Any]) -> None:
        self.results = list(results)
        self.closed = False

    def sample(self) -> Any:
        return self.results.pop(0) if self.results else None

    def close(self) -> None:
        self.closed = True


def _install(
    monkeypatch: pytest.MonkeyPatch,
    *,
    smc_available: bool = True,
    gpu_temps: list[float] | None = None,
    perf: Any = None,
    power: list[float | None] | None = None,
    pids: dict[int, int] | None = None,
) -> StubSampler:
    # The first sampler result is consumed by init() to prime the delta.
    results: list[Any] = [None] + [
        None if w is None else SimpleNamespace(cpu_metrics={"gpu_W": w}) for w in (power or [])
    ]
    sampler = StubSampler(results)

    actop: Any = ModuleType("actop")
    utils: Any = ModuleType("actop.utils")
    utils.get_hw_memsize = lambda: 64 * GIB
    utils.get_ram_metrics_dict = lambda: {"used_bytes": 20 * GIB, "total_bytes": 64 * GIB}
    api: Any = ModuleType("actop.api")
    api.get_soc_info = lambda: {"name": "Apple M4 Max"}
    registry: Any = ModuleType("actop.gpu_registry")
    registry.get_gpu_perf_stats = lambda: perf or SimpleNamespace(available=False, device_pct=0)
    registry.get_gpu_time_by_pid = lambda: dict(pids or {})
    sampler_mod: Any = ModuleType("actop.sampler")
    sampler_mod.create_sampler = lambda interval, subsamples=1: (sampler, "ioreport")
    smc: Any = ModuleType("actop.smc")

    class SMCReader:
        available = smc_available

        def read_temperatures(self) -> Any:
            return SimpleNamespace(cpu_temps_c=[40.0], gpu_temps_c=list(gpu_temps or []))

        def close(self) -> None:
            pass

    smc.SMCReader = SMCReader
    actop.utils, actop.api, actop.gpu_registry = utils, api, registry
    actop.sampler, actop.smc = sampler_mod, smc

    metal: Any = ModuleType("Metal")
    metal.MTLCreateSystemDefaultDevice = lambda: SimpleNamespace(registryID=lambda: 0x1234)

    for name, mod in {
        "actop": actop,
        "actop.utils": utils,
        "actop.api": api,
        "actop.gpu_registry": registry,
        "actop.sampler": sampler_mod,
        "actop.smc": smc,
        "Metal": metal,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return sampler


def test_enumerates_single_soc_device(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch)
    p = AppleProvider()
    p.init()
    (device,) = p.list_devices()
    assert (device.uuid, device.index, device.vendor) == ("0x1234", 0, "apple")
    assert device.name == "Apple M4 Max"
    assert device.memory_total_bytes == 64 * GIB


def test_init_fails_without_smc(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, smc_available=False)
    with pytest.raises(GpuProviderError):
        AppleProvider().init()


def test_sample_maps_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(
        monkeypatch,
        gpu_temps=[48.0, 52.5],
        perf=SimpleNamespace(available=True, device_pct=37),
        power=[12.5],
    )
    p = AppleProvider()
    p.init()
    (s,) = p.sample()
    assert s.uuid == "0x1234"
    assert s.memory_used_bytes == 20 * GIB
    assert s.memory_total_bytes == 64 * GIB
    assert s.utilization_ratio == pytest.approx(0.37)
    assert s.power_watts == 12.5
    assert s.temperature_celsius == 52.5


def test_sample_unavailable_metrics_are_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, gpu_temps=[], power=[None])
    p = AppleProvider()
    p.init()
    (s,) = p.sample()
    assert s.utilization_ratio is None
    assert s.power_watts is None
    assert s.temperature_celsius is None


def test_sample_requires_init() -> None:
    with pytest.raises(GpuProviderError):
        AppleProvider().sample()


def test_process_usage_reports_rss(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, pids={778: 1, 777: 5})

    class FakeProcess:
        def __init__(self, pid: int) -> None:
            if pid == 778:
                raise psutil.NoSuchProcess(pid)
            self.pid = pid

        def memory_info(self) -> Any:
            return SimpleNamespace(rss=19 * GIB)

    monkeypatch.setattr(psutil, "Process", FakeProcess)
    p = AppleProvider()
    p.init()
    usage = p.process_usage()
    assert [(u.pid, u.gpu_uuid, u.used_bytes) for u in usage] == [
        (777, "0x1234", 19 * GIB),
        (778, "0x1234", None),
    ]


def test_shutdown_closes_sampler(monkeypatch: pytest.MonkeyPatch) -> None:
    sampler = _install(monkeypatch)
    p = AppleProvider()
    p.init()
    p.shutdown()
    assert sampler.closed
    assert p.list_devices() == []
