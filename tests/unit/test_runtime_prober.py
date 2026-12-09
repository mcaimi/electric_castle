from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from electric_castle.config import RuntimeProfile
from electric_castle.controller import runtimes
from electric_castle.controller.runtimes import RuntimeProber
from electric_castle.db import migrate
from electric_castle.db.engine import create_engine, create_session_factory
from electric_castle.db.repo import EventRepo
from electric_castle.runtime.profiles import ProfileStatus


@pytest.fixture
async def sessions(tmp_path: Path) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    url = f"sqlite+aiosqlite:///{tmp_path / 'ec.db'}"
    migrate.upgrade(url)
    engine = create_engine(url)
    yield create_session_factory(engine)
    await engine.dispose()


def _profiles(*names: str) -> dict[str, RuntimeProfile]:
    return {n: RuntimeProfile(vllm_executable=Path(f"/opt/{n}/bin/vllm")) for n in names}


async def _events(sessions: async_sessionmaker[AsyncSession]) -> list[str]:
    async with sessions() as session:
        rows = await EventRepo(session).list_events(types=[runtimes.RESCANNED])
    return [str((r.data or {})["runtime"]) for r in rows]


async def test_startup_probe_records_no_events(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    prober = RuntimeProber(sessions, _profiles("b", "a"))
    statuses = await prober.probe_all(record=False)
    assert [s.name for s in statuses] == ["a", "b"]
    assert all(s.error == "executable not found" for s in statuses)
    assert set(prober.status) == {"a", "b"}
    assert await _events(sessions) == []

    await prober.probe_all()
    assert sorted(await _events(sessions)) == ["a", "b"]


async def test_unknown_profile(sessions: async_sessionmaker[AsyncSession]) -> None:
    with pytest.raises(KeyError):
        await RuntimeProber(sessions, _profiles("a")).probe("nope")


async def test_probes_of_one_profile_are_serialized(
    sessions: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    active: dict[str, int] = {}
    peak: dict[str, int] = {}
    lock = threading.Lock()

    def fake_probe(name: str, profile: RuntimeProfile) -> ProfileStatus:
        with lock:
            active[name] = active.get(name, 0) + 1
            peak[name] = max(peak.get(name, 0), active[name])
        time.sleep(0.05)
        with lock:
            active[name] -= 1
        return ProfileStatus(
            name=name, vllm_executable=str(profile.vllm_executable), version="1", error=None
        )

    monkeypatch.setattr(runtimes, "probe_profile", fake_probe)
    prober = RuntimeProber(sessions, _profiles("a", "b"))
    await asyncio.gather(prober.probe("a"), prober.probe("a"), prober.probe_all())
    assert peak == {"a": 1, "b": 1}
    assert sorted(await _events(sessions)) == ["a", "a", "a", "b"]
