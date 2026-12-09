"""Tracks whether each configured vLLM runtime profile is usable."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from electric_castle.agent.base import NodeAgent
from electric_castle.db.repo import EventRepo
from electric_castle.domain.runtime import ProfileStatus

log = structlog.get_logger(__name__)

RESCANNED = "runtime.rescanned"


def _state(status: ProfileStatus | None) -> str | None:
    if status is None:
        return None
    return "unusable" if status.error else "ready"


class RuntimeProber:
    """Runs ``vllm --version`` for runtime profiles and keeps the latest result per profile.

    Probes of the same profile are serialized; different profiles are probed concurrently.
    Rescans record a ``runtime.rescanned`` event per profile; the startup probe does not.
    """

    def __init__(
        self,
        sessionmaker: async_sessionmaker[AsyncSession],
        agent: NodeAgent,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.sessionmaker = sessionmaker
        self.agent = agent
        self.now = clock
        self.status: dict[str, ProfileStatus] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def probe(self, name: str, *, record: bool = True) -> ProfileStatus:
        """Probe one profile. Raises ``KeyError`` for an unknown name."""
        if not self.agent.has_profile(name):
            raise KeyError(name)
        async with self._locks.setdefault(name, asyncio.Lock()):
            previous = self.status.get(name)
            status = await self.agent.probe_runtime(name)
            self.status[name] = status
            if record:
                await self._record(previous, status)
        if status.error:
            log.warning("runtime profile unusable", profile=name, error=status.error)
        else:
            log.info("runtime profile ready", profile=name, version=status.version)
        return status

    async def probe_all(self, *, record: bool = True) -> list[ProfileStatus]:
        """Probe every profile concurrently; results are sorted by name."""
        return list(
            await asyncio.gather(
                *(self.probe(n, record=record) for n in self.agent.profile_names())
            )
        )

    async def _record(self, previous: ProfileStatus | None, status: ProfileStatus) -> None:
        async with self.sessionmaker.begin() as session:
            EventRepo(session).add(
                self.now(),
                RESCANNED,
                from_status=_state(previous),
                to_status=_state(status),
                message=status.error or status.version,
                data={
                    "runtime": status.name,
                    "version": status.version,
                    "error": status.error,
                    "previous_version": previous.version if previous else None,
                    "previous_error": previous.error if previous else None,
                    "changed": previous is None
                    or (previous.version, previous.error) != (status.version, status.error),
                },
            )
