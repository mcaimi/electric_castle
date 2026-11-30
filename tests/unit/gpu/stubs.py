"""Minimal stand-ins for the vendor binding modules, driven by plain data."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from types import ModuleType, SimpleNamespace
from typing import Any


@dataclass
class StubGpu:
    uuid: str
    name: str
    bdf: str
    total: int
    used: int = 0
    util: Any = 10
    power: Any = 150_000
    temp: Any = 50
    procs: list[tuple[int, int | None]] = field(default_factory=list)
    mig: bool | None = False
    # MIG slices by slot; None marks an unused slot. Only read when ``mig`` is true.
    mig_devices: list[StubMig | None] = field(default_factory=list)
    mig_pending: bool | None = None


@dataclass
class StubMig:
    uuid: str
    name: str
    total: int
    used: int = 0
    gi: int | None = 1
    ci: int | None = 0
    slices: int = 3
    procs: list[tuple[int, int | None]] = field(default_factory=list)


def make_pynvml(gpus: list[StubGpu], fail_init: bool = False) -> Any:
    mod: Any = ModuleType("pynvml")

    class NVMLError(Exception):
        pass

    class NVMLError_NotSupported(NVMLError):
        pass

    def unsupported_if_none(value: Any) -> Any:
        if value is None:
            raise NVMLError_NotSupported("not supported")
        return value

    def init() -> None:
        if fail_init:
            raise NVMLError("Driver Not Loaded")
        mod.initialized = True

    class NVMLError_NotFound(NVMLError):
        pass

    def get_mig_mode(h: StubGpu) -> tuple[int, int]:
        mig = unsupported_if_none(h.mig)
        pending = mig if h.mig_pending is None else h.mig_pending
        return (int(mig), int(pending))

    def mig_handle(h: StubGpu, slot: int) -> StubMig:
        mig = h.mig_devices[slot]
        if mig is None:
            raise NVMLError_NotFound("not found")
        return mig

    def mig_only(value: Any) -> Any:
        if not isinstance(value, StubMig):
            raise NVMLError("not a MIG device")
        return value

    def unsupported_on_mig(fn: Any) -> Any:
        def wrapper(h: Any, *args: Any) -> Any:
            if isinstance(h, StubMig):
                raise NVMLError_NotSupported("not supported on MIG")
            return fn(h, *args)

        return wrapper

    mod.NVMLError = NVMLError
    mod.NVMLError_NotSupported = NVMLError_NotSupported
    mod.NVML_TEMPERATURE_GPU = 0
    mod.initialized = False
    mod.nvmlInit = init
    mod.nvmlShutdown = lambda: setattr(mod, "initialized", False)
    mod.nvmlDeviceGetCount = lambda: len(gpus)
    mod.nvmlDeviceGetHandleByIndex = lambda i: gpus[i]
    mod.nvmlDeviceGetUUID = lambda h: h.uuid
    mod.nvmlDeviceGetName = lambda h: h.name.encode()  # older bindings return bytes
    mod.nvmlDeviceGetPciInfo = lambda h: SimpleNamespace(busId=h.bdf.encode())
    mod.nvmlDeviceGetMemoryInfo = lambda h: SimpleNamespace(total=h.total, used=h.used)
    mod.nvmlDeviceGetUtilizationRates = unsupported_on_mig(
        lambda h: SimpleNamespace(gpu=unsupported_if_none(h.util))
    )
    mod.nvmlDeviceGetPowerUsage = unsupported_on_mig(lambda h: unsupported_if_none(h.power))
    mod.nvmlDeviceGetTemperature = unsupported_on_mig(
        lambda h, _sensor: unsupported_if_none(h.temp)
    )
    mod.nvmlDeviceGetMigMode = get_mig_mode
    mod.nvmlDeviceGetMaxMigDeviceCount = lambda h: len(h.mig_devices)
    mod.nvmlDeviceGetMigDeviceHandleByIndex = mig_handle
    mod.nvmlDeviceGetGpuInstanceId = lambda h: unsupported_if_none(mig_only(h).gi)
    mod.nvmlDeviceGetComputeInstanceId = lambda h: unsupported_if_none(mig_only(h).ci)
    mod.nvmlDeviceGetAttributes = lambda h: SimpleNamespace(
        gpuInstanceSliceCount=mig_only(h).slices, memorySizeMB=h.total // 1024**2
    )
    mod.NVMLError_NotFound = NVMLError_NotFound
    mod.nvmlDeviceGetComputeRunningProcesses = lambda h: [
        SimpleNamespace(pid=pid, usedGpuMemory=used) for pid, used in h.procs
    ]
    return mod


def make_amdsmi(gpus: list[StubGpu], fail_init: bool = False) -> Any:
    mod: Any = ModuleType("amdsmi")

    class AmdSmiException(Exception):
        pass

    class AmdSmiInitFlags(IntEnum):
        INIT_AMD_GPUS = 2

    class AmdSmiMemoryType(IntEnum):
        VRAM = 0

    class AmdSmiTemperatureType(IntEnum):
        EDGE = 0
        HOTSPOT = 1

    class AmdSmiTemperatureMetric(IntEnum):
        CURRENT = 0

    def init(_flags: Any) -> None:
        if fail_init:
            raise AmdSmiException("AMDSMI_STATUS_INIT_ERROR")

    def temp(h: StubGpu, sensor: Any, _metric: Any) -> Any:
        if sensor == AmdSmiTemperatureType.EDGE and h.temp is None:
            raise AmdSmiException("not supported")
        return h.temp if h.temp is not None else 71

    mod.AmdSmiException = AmdSmiException
    mod.AmdSmiInitFlags = AmdSmiInitFlags
    mod.AmdSmiMemoryType = AmdSmiMemoryType
    mod.AmdSmiTemperatureType = AmdSmiTemperatureType
    mod.AmdSmiTemperatureMetric = AmdSmiTemperatureMetric
    mod.amdsmi_init = init
    mod.amdsmi_shut_down = lambda: None
    mod.amdsmi_get_processor_handles = lambda: list(gpus)
    mod.amdsmi_get_gpu_device_bdf = lambda h: h.bdf
    mod.amdsmi_get_gpu_device_uuid = lambda h: h.uuid
    mod.amdsmi_get_gpu_asic_info = lambda h: {"market_name": h.name}
    mod.amdsmi_get_gpu_memory_total = lambda h, _t: h.total
    mod.amdsmi_get_gpu_memory_usage = lambda h, _t: h.used
    mod.amdsmi_get_gpu_activity = lambda h: {"gfx_activity": h.util}
    mod.amdsmi_get_power_info = lambda h: {
        "current_socket_power": "N/A",
        "average_socket_power": h.power,
    }
    mod.amdsmi_get_temp_metric = temp
    mod.amdsmi_get_gpu_process_list = lambda h: [
        {"pid": pid, "memory_usage": {"vram_mem": "N/A" if used is None else used}}
        for pid, used in h.procs
    ]
    return mod
