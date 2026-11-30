"""Keeps the ``gpus`` table in step with the devices the node reports."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from electric_castle.agent.base import NodeAgent
from electric_castle.db.repo import EventRepo, GpuSyncResult, NodeRepo

log = structlog.get_logger(__name__)


class InventorySync:
    """Syncs the GPU inventory at startup, periodically and on demand.

    A resync asks the vendor library to enumerate devices again, so MIG layouts changed while the
    manager runs are picked up: new slices become schedulable and vanished ones are marked absent.
    ``on_change`` runs after a resync that changed anything.
    """

    def __init__(
        self,
        sessionmaker: async_sessionmaker[AsyncSession],
        agent: NodeAgent,
        *,
        interval_s: float,
        on_change: Callable[[], Awaitable[None]] | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.sessionmaker = sessionmaker
        self.agent = agent
        self.interval_s = interval_s
        self.on_change = on_change
        self.now = clock
        self._lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None

    async def sync_once(self, *, initial: bool = False) -> GpuSyncResult:
        """Sync the inventory. ``initial`` is the startup sync: the provider has just enumerated
        devices, and changes since the last run are logged by the caller, not recorded as events.
        """
        async with self._lock:
            inventory = await self.agent.inventory(rescan=not initial)
            now = self.now()
            async with self.sessionmaker.begin() as session:
                result = await NodeRepo(session).sync_inventory(inventory, now)
                if not initial:
                    events = EventRepo(session)
                    for kind, uuids in (
                        ("gpu.added", result.added),
                        ("gpu.returned", result.returned),
                        ("gpu.removed", result.missing),
                    ):
                        for uuid in uuids:
                            events.add(now, kind, data={"gpu_uuid": uuid})
        if not initial and (result.added or result.returned or result.missing):
            log.info(
                "gpu inventory changed",
                added=result.added,
                returned=result.returned,
                missing=result.missing,
            )
            if self.on_change is not None:
                await self.on_change()
        return result

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self.interval_s)
            try:
                await self.sync_once()
            except Exception:
                log.exception("gpu inventory resync failed")

    def start(self) -> None:
        if self._task is None and self.interval_s > 0:
            self._task = asyncio.create_task(self._run(), name="gpu-inventory")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
