from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from electric_castle.config import RuntimeProfile, RuntimeSettings
from electric_castle.controller import runtimes
from electric_castle.controller.runtimes import RuntimeProber
from electric_castle.db import migrate
from electric_castle.db.engine import create_engine, create_session_factory
from electric_castle.db.repo import EventRepo
from electric_castle.domain.runtime import ProfileStatus
from electric_castle.runtime.profiles import probe_profile


@pytest.fixture
async def sessions(tmp_path: Path) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    url = f"sqlite+aiosqlite:///{tmp_path / 'ec.db'}"
    migrate.upgrade(url)
    engine = create_engine(url)
    yield create_session_factory(engine)
    await engine.dispose()


class _ProbeAgent:
    """Minimal agent that only implements the surface RuntimeProber uses."""

    def __init__(self, profiles: dict[str, RuntimeProfile]) -> None:
        self.runtime = RuntimeSettings(profiles=profiles)

    def has_profile(self, name: str) -> bool:
        return name in self.runtime.profiles

    def profile_names(self) -> list[str]:
        return sorted(self.runtime.profiles)

    async def probe_runtime(self, name: str) -> ProfileStatus:
        return await asyncio.to_thread(probe_profile, name, self.runtime.profiles[name])


def _profiles(*names: str) -> dict[str, RuntimeProfile]:
    return {n: RuntimeProfile(vllm_executable=Path(f"/opt/{n}/bin/vllm")) for n in names}


def _agent(*names: str) -> _ProbeAgent:
    return _ProbeAgent(_profiles(*names))


async def _events(sessions: async_sessionmaker[AsyncSession]) -> list[str]:
    async with sessions() as session:
        rows = await EventRepo(session).list_events(types=[runtimes.RESCANNED])
    return [str((r.data or {})["runtime"]) for r in rows]


async def test_startup_probe_records_no_events(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    prober = RuntimeProber(sessions, _agent("b", "a"))
    statuses = await prober.probe_all(record=False)
    assert [s.name for s in statuses] == ["a", "b"]
    assert all(s.error == "executable not found" for s in statuses)
    assert set(prober.status) == {"a", "b"}
    assert await _events(sessions) == []

    await prober.probe_all()
    assert sorted(await _events(sessions)) == ["a", "b"]


async def test_unknown_profile(sessions: async_sessionmaker[AsyncSession]) -> None:
    with pytest.raises(KeyError):
        await RuntimeProber(sessions, _agent("a")).probe("nope")


async def test_probes_of_one_profile_are_serialized(
    sessions: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    active: dict[str, int] = {}
    peak: dict[str, int] = {}
    lock = threading.Lock()
    agent = _agent("a", "b")

    async def fake_probe(name: str) -> ProfileStatus:
        with lock:
            active[name] = active.get(name, 0) + 1
            peak[name] = max(peak.get(name, 0), active[name])
        await asyncio.sleep(0.05)
        with lock:
            active[name] -= 1
        profile = agent.runtime.profiles[name]
        return ProfileStatus(
            name=name, vllm_executable=str(profile.vllm_executable), version="1", error=None
        )

    monkeypatch.setattr(agent, "probe_runtime", fake_probe)
    prober = RuntimeProber(sessions, agent)
    await asyncio.gather(prober.probe("a"), prober.probe("a"), prober.probe_all())
    assert peak == {"a": 1, "b": 1}
    assert sorted(await _events(sessions)) == ["a", "a", "a", "b"]
