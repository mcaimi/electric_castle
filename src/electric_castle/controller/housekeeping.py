"""Periodic database maintenance."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from electric_castle.db.repo import EventRepo

log = structlog.get_logger(__name__)


class Housekeeper:
    def __init__(
        self,
        sessionmaker: async_sessionmaker[AsyncSession],
        *,
        event_retention_days: float,
        interval_s: float = 3600.0,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.sessionmaker = sessionmaker
        self.event_retention_days = event_retention_days
        self.interval_s = interval_s
        self.now = clock
        self._task: asyncio.Task[None] | None = None

    async def run_once(self) -> int:
        """Delete events past the retention period; return how many were deleted."""
        if self.event_retention_days <= 0:
            return 0
        cutoff = self.now() - timedelta(days=self.event_retention_days)
        async with self.sessionmaker.begin() as session:
            deleted = await EventRepo(session).delete_before(cutoff)
        if deleted:
            log.info("old events pruned", deleted=deleted, before=cutoff.isoformat())
        return deleted

    async def _run(self) -> None:
        while True:
            try:
                await self.run_once()
            except Exception:
                log.exception("housekeeping failed")
            await asyncio.sleep(self.interval_s)

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="housekeeping")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
