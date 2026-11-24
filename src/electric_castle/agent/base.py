"""Contract between the controller and a node.

Arguments and results are pydantic models so the same contract can be served over HTTP.
"""

from __future__ import annotations

from typing import Protocol

from electric_castle.domain.gpu import GpuProcessUsage, GpuSample, NodeInventory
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

    async def inventory(self) -> NodeInventory: ...

    async def gpu_samples(self) -> list[GpuSample]: ...

    async def gpu_process_usage(self) -> list[GpuProcessUsage]: ...

    def has_profile(self, name: str) -> bool: ...

    async def launch(self, req: LaunchRequest) -> RuntimeHandle: ...

    async def stop(self, handle: RuntimeHandle, grace_s: float) -> ExitInfo: ...

    async def inspect(self, handle: RuntimeHandle) -> RuntimeState: ...

    async def discover(self) -> list[RuntimeHandle]: ...

    async def usage(self, handle: RuntimeHandle) -> ProcessUsage: ...

    async def read_logs(self, handle: RuntimeHandle, tail: int) -> list[str]: ...

    async def probe_health(self, port: int, timeout_s: float) -> HealthResult: ...

    async def check_port_free(self, port: int) -> bool: ...

    def endpoint_host(self) -> str:
        """Host clients use to reach instances on this node."""
        ...

    async def close(self) -> None: ...
