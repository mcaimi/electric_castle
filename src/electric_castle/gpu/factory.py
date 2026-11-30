"""Select a GPU provider from settings."""

from __future__ import annotations

import structlog

from electric_castle.config import GpuSettings
from electric_castle.gpu.amd import AmdSmiProvider
from electric_castle.gpu.apple import AppleProvider
from electric_castle.gpu.base import GpuProvider, GpuProviderError, NoGpuProvider
from electric_castle.gpu.fake import FakeProvider
from electric_castle.gpu.nvml import NvmlProvider

log = structlog.get_logger(__name__)


def create_provider(settings: GpuSettings) -> GpuProvider:
    """Return an initialized provider.

    Explicit vendors fail loudly. ``auto`` tries NVIDIA, then AMD, and falls back to a provider
    with no devices; it never selects the fake provider.

    On Apple Silicon, the provider needs to be specifically selected. it is not autoprobed.
    """
    match settings.provider:
        case "fake":
            fake = FakeProvider(
                [(d.name, d.memory_gib) for d in settings.fake_devices],
                mig={
                    i: [(s.profile, s.memory_gib) for s in d.mig_slices]
                    for i, d in enumerate(settings.fake_devices)
                    if d.mig_slices
                },
            )
            fake.init()
            return fake
        case "nvidia":
            nvml = NvmlProvider()
            nvml.init()
            return nvml
        case "amd":
            amd = AmdSmiProvider(settings.amd_visibility)
            amd.init()
            return amd
        case "apple":
            apple = AppleProvider()
            apple.init()
            return apple
        case "auto":
            candidates: list[GpuProvider] = [
                NvmlProvider(),
                AmdSmiProvider(settings.amd_visibility),
            ]
            for candidate in candidates:
                try:
                    candidate.init()
                except GpuProviderError as exc:
                    log.debug("gpu provider unavailable", vendor=candidate.vendor, reason=str(exc))
                    continue
                if candidate.list_devices():
                    return candidate
                candidate.shutdown()
            log.warning("no supported GPUs detected; running without GPU inventory")
            return NoGpuProvider()
