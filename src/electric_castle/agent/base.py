"""Contract between the controller and a node.

Arguments and results are pydantic models so the same contract can be served over HTTP.
"""

from __future__ import annotations

from typing import Protocol

from electric_castle.domain.gpu import GpuProcessUsage, GpuSample, NodeInventory


class NodeAgent(Protocol):
    @property
    def node_id(self) -> str: ...

    async def inventory(self) -> NodeInventory: ...

    async def gpu_samples(self) -> list[GpuSample]: ...

    async def gpu_process_usage(self) -> list[GpuProcessUsage]: ...
