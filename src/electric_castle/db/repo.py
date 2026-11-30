"""Repositories: the only place that issues ORM queries."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from electric_castle.db.models import (
    ApiKey,
    EventRecord,
    Gpu,
    GpuReservation,
    Instance,
    InstanceRun,
    Node,
)
from electric_castle.domain.gpu import NodeInventory
from electric_castle.domain.runtime import Placement
from electric_castle.domain.specs import looks_like_uuid
from electric_castle.security import generate_token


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
            row.kind = device.kind
            row.parent_uuid = device.parent_uuid
            row.mig_profile = device.mig_profile
            row.mig_gi_id = device.mig_gi_id
            row.mig_ci_id = device.mig_ci_id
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

    async def list_all(
        self,
        node_id: str | None = None,
        *,
        kind: str | None = None,
        parent_uuid: str | None = None,
    ) -> list[Gpu]:
        # Parents sort before their slices: "gpu" < "mig".
        stmt = select(Gpu).order_by(Gpu.node_id, Gpu.index, Gpu.kind, Gpu.uuid)
        if node_id is not None:
            stmt = stmt.where(Gpu.node_id == node_id)
        if kind is not None:
            stmt = stmt.where(Gpu.kind == kind)
        if parent_uuid is not None:
            stmt = stmt.where(Gpu.parent_uuid == parent_uuid)
        return list((await self.session.scalars(stmt)).all())

    async def get(self, uuid: str) -> Gpu | None:
        return await self.session.get(Gpu, uuid)


class InstanceRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get(self, instance_id: str) -> Instance | None:
        return await self.session.get(Instance, instance_id)

    async def get_by_name(self, name: str) -> Instance | None:
        return await self.session.scalar(select(Instance).where(Instance.name == name))

    async def resolve(self, ref: str) -> Instance | None:
        """Look up by id when ``ref`` looks like one, otherwise by name."""
        return await (self.get(ref) if looks_like_uuid(ref) else self.get_by_name(ref))

    async def list_all(self, status: str | None = None, model: str | None = None) -> list[Instance]:
        stmt = select(Instance).order_by(Instance.name)
        if status is not None:
            stmt = stmt.where(Instance.status == status)
        rows = list((await self.session.scalars(stmt)).all())
        if model is not None:
            rows = [r for r in rows if r.spec.get("model") == model]
        return rows

    async def ids(self) -> list[str]:
        return list((await self.session.scalars(select(Instance.id))).all())

    async def used_ports(self) -> set[int]:
        ports = await self.session.scalars(select(Instance.port).where(Instance.port.is_not(None)))
        return {p for p in ports.all() if p is not None}


@dataclass(frozen=True)
class ReservationView:
    gpu_uuid: str
    instance_id: str
    instance_name: str
    memory_fraction: float
    exclusive: bool


class ReservationRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def for_instance(self, instance_id: str) -> list[GpuReservation]:
        stmt = select(GpuReservation).where(GpuReservation.instance_id == instance_id)
        return list((await self.session.scalars(stmt)).all())

    async def all_with_instances(self) -> list[ReservationView]:
        stmt = select(GpuReservation, Instance.name).join(Instance).order_by(GpuReservation.id)
        return [
            ReservationView(r.gpu_uuid, r.instance_id, name, r.memory_fraction, r.exclusive)
            for r, name in (await self.session.execute(stmt)).all()
        ]

    async def replace(self, instance_id: str, placement: Placement) -> None:
        await self.release(instance_id)
        for gpu_uuid in placement.gpu_uuids:
            self.session.add(
                GpuReservation(
                    instance_id=instance_id,
                    gpu_uuid=gpu_uuid,
                    memory_fraction=placement.memory_fraction,
                    exclusive=placement.exclusive,
                )
            )
        await self.session.flush()

    async def release(self, instance_id: str) -> None:
        await self.session.execute(
            delete(GpuReservation).where(GpuReservation.instance_id == instance_id)
        )


class RunRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get(self, instance_id: str, run_no: int) -> InstanceRun | None:
        stmt = select(InstanceRun).where(
            InstanceRun.instance_id == instance_id, InstanceRun.run_no == run_no
        )
        return await self.session.scalar(stmt)

    async def list_for(self, instance_id: str) -> list[InstanceRun]:
        stmt = (
            select(InstanceRun)
            .where(InstanceRun.instance_id == instance_id)
            .order_by(InstanceRun.run_no.desc())
        )
        return list((await self.session.scalars(stmt)).all())

    async def finish(
        self,
        instance_id: str,
        run_no: int,
        *,
        ended_at: datetime,
        end_reason: str,
        exit_code: int | None,
        signal: int | None,
    ) -> None:
        run = await self.get(instance_id, run_no)
        if run is None or run.ended_at is not None:
            return
        run.ended_at = ended_at
        run.end_reason = end_reason
        run.exit_code = exit_code
        run.signal = signal


class EventRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    def add(
        self,
        ts: datetime,
        type: str,
        *,
        instance_id: str | None = None,
        from_status: str | None = None,
        to_status: str | None = None,
        message: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        self.session.add(
            EventRecord(
                ts=ts,
                type=type,
                instance_id=instance_id,
                from_status=from_status,
                to_status=to_status,
                message=message,
                data=data,
            )
        )

    async def list_events(
        self,
        *,
        instance_id: str | None = None,
        types: Sequence[str] | None = None,
        since: datetime | None = None,
        after_id: int | None = None,
        limit: int = 100,
    ) -> list[EventRecord]:
        stmt = select(EventRecord).order_by(EventRecord.id).limit(limit)
        if instance_id is not None:
            stmt = stmt.where(EventRecord.instance_id == instance_id)
        if types:
            stmt = stmt.where(EventRecord.type.in_(types))
        if since is not None:
            stmt = stmt.where(EventRecord.ts >= since)
        if after_id is not None:
            stmt = stmt.where(EventRecord.id > after_id)
        return list((await self.session.scalars(stmt)).all())

    async def delete_before(self, cutoff: datetime) -> int:
        result = await self.session.execute(delete(EventRecord).where(EventRecord.ts < cutoff))
        return int(getattr(result, "rowcount", 0) or 0)


class ApiKeyRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get(self, key_id: str) -> ApiKey | None:
        return await self.session.get(ApiKey, key_id)

    async def by_prefix(self, prefix: str) -> ApiKey | None:
        return await self.session.scalar(select(ApiKey).where(ApiKey.prefix == prefix))

    async def list_all(self) -> list[ApiKey]:
        return list((await self.session.scalars(select(ApiKey).order_by(ApiKey.created_at))).all())

    def create(self, name: str, scopes: Sequence[str], now: datetime) -> tuple[ApiKey, str]:
        """Add a key and return it with its token; the token cannot be recovered later."""
        generated = generate_token()
        key = ApiKey(
            id=str(uuid.uuid4()),
            name=name,
            prefix=generated.prefix,
            secret_hash=generated.secret_hash,
            scopes=sorted(set(scopes)),
            created_at=now,
        )
        self.session.add(key)
        return key, generated.token

    async def resolve(self, ref: str) -> ApiKey | None:
        """Look up by id or by token prefix."""
        return await self.get(ref) or await self.by_prefix(ref)
