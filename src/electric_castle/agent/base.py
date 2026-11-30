"""Contract between the controller and a node.

Arguments and results are pydantic models so the same contract can be served over HTTP.
"""

from __future__ import annotations

from typing import Protocol

from electric_castle.domain.gpu import GpuProcessUsage, GpuSample, NodeInventory
from electric_castle.domain.metrics import VllmStats
from electric_castle.domain.runtime import (
    ExitInfo,
    HealthResult,
    LaunchRequest,
    ProcessUsage,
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
