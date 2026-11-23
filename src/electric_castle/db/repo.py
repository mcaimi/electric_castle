"""Repositories: the only place that issues ORM queries."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from electric_castle.db.models import Gpu, Node
from electric_castle.domain.gpu import NodeInventory


@dataclass
class GpuSyncResult:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    returned: list[str] = field(default_factory=list)


class NodeRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def sync_inventory(self, inventory: NodeInventory, now: datetime) -> GpuSyncResult:
        """Upsert the node and its GPUs; GPUs no longer reported are marked not present."""
        node = await self.session.get(Node, inventory.node_id)
        if node is None:
            node = Node(id=inventory.node_id, first_seen=now)
            self.session.add(node)
        node.hostname = inventory.hostname
        node.status = "ready"
        node.gpu_vendor = inventory.gpu_vendor
        node.last_seen = now

        existing = {
            g.uuid: g
            for g in (
                await self.session.scalars(select(Gpu).where(Gpu.node_id == inventory.node_id))
            ).all()
        }
        result = GpuSyncResult()
        for device in inventory.gpus:
            row = existing.pop(device.uuid, None)
            if row is None:
                row = Gpu(uuid=device.uuid, node_id=inventory.node_id, first_seen=now)
                self.session.add(row)
                result.added.append(device.uuid)
            elif not row.present:
                result.returned.append(device.uuid)
            else:
                result.updated.append(device.uuid)
            row.index = device.index
            row.vendor = device.vendor
            row.name = device.name
            row.pci_bus_id = device.pci_bus_id
            row.memory_total_bytes = device.memory_total_bytes
            row.mig_enabled = device.mig_enabled
            row.present = True
            row.last_seen = now

        for row in existing.values():
            if row.present:
                result.missing.append(row.uuid)
            row.present = False

        await self.session.flush()
        return result


class GpuRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def list_all(self, node_id: str | None = None) -> list[Gpu]:
        stmt = select(Gpu).order_by(Gpu.node_id, Gpu.index, Gpu.uuid)
        if node_id is not None:
            stmt = stmt.where(Gpu.node_id == node_id)
        return list((await self.session.scalars(stmt)).all())

    async def get(self, uuid: str) -> Gpu | None:
        return await self.session.get(Gpu, uuid)
