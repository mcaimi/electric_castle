"""Node agent running inside the manager process."""

from __future__ import annotations

import asyncio
import socket

from electric_castle.domain.gpu import GpuProcessUsage, GpuSample, NodeInventory
from electric_castle.gpu.base import GpuProvider


class LocalNodeAgent:
    def __init__(self, node_id: str, gpu: GpuProvider) -> None:
        self._node_id = node_id
        self.gpu = gpu

    @property
    def node_id(self) -> str:
        return self._node_id

    async def inventory(self) -> NodeInventory:
        devices = await asyncio.to_thread(self.gpu.list_devices)
        return NodeInventory(
            node_id=self._node_id,
            hostname=socket.gethostname(),
            gpu_vendor=self.gpu.vendor,
            gpus=devices,
        )

    async def gpu_samples(self) -> list[GpuSample]:
        return await asyncio.to_thread(self.gpu.sample)

    async def gpu_process_usage(self) -> list[GpuProcessUsage]:
        return await asyncio.to_thread(self.gpu.process_usage)
