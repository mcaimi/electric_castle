"""Contract between the controller and a node.

Arguments and results are pydantic models so the same contract can be served over HTTP.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from electric_castle.domain.gpu import GpuProcessUsage, GpuSample, NodeInventory
from electric_castle.domain.metrics import VllmStats
from electric_castle.domain.runtime import (
    CachedModel,
    CacheSource,
    ExitInfo,
    HealthResult,
    LaunchRequest,
    ProcessUsage,
    ProfileStatus,
    RuntimeHandle,
    RuntimeState,
)


class AgentError(Exception):
    """The node cannot carry out a request (bad profile, unknown GPU, launch failure)."""


class NodeAgent(Protocol):
    @property
    def node_id(self) -> str: ...

    async def inventory(self, rescan: bool = False) -> NodeInventory:
        """Devices on this node; ``rescan`` asks the vendor library to enumerate them again."""
        ...

    async def gpu_samples(self) -> list[GpuSample]: ...

    async def gpu_process_usage(self) -> list[GpuProcessUsage]: ...

    def has_profile(self, name: str) -> bool: ...

    def profile_names(self) -> list[str]: ...

    async def probe_runtime(self, name: str) -> ProfileStatus:
        """Run ``vllm --version`` for a configured profile."""
        ...

    def hub_cache(self, name: str) -> tuple[Path, CacheSource]:
        """Hugging Face hub cache path for a runtime profile."""
        ...

    async def list_hub_models(self, name: str) -> list[CachedModel]:
        """Models in the profile's hub cache; empty when the cache directory is missing."""
        ...

    async def launch(self, req: LaunchRequest) -> RuntimeHandle: ...

    async def stop(self, handle: RuntimeHandle, grace_s: float) -> ExitInfo: ...

    async def inspect(self, handle: RuntimeHandle) -> RuntimeState: ...

    async def discover(self) -> list[RuntimeHandle]: ...

    async def usage(self, handle: RuntimeHandle) -> ProcessUsage: ...

    async def read_logs(self, instance_id: str, run_no: int, tail: int) -> list[str]: ...

    async def trim_logs(self, instance_id: str, run_no: int, max_bytes: int) -> bool: ...

    async def probe_health(self, port: int, timeout_s: float) -> HealthResult: ...

    async def scrape_vllm(self, port: int, timeout_s: float) -> VllmStats | None:
        """Parsed ``/metrics`` of an instance; ``None`` when unreachable or unparsable."""
        ...

    async def check_port_free(self, port: int) -> bool: ...

    def endpoint_host(self) -> str:
        """Host clients use to reach instances on this node."""
        ...

    async def close(self) -> None: ...
