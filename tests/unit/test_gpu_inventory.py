from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from electric_castle.db import migrate
from electric_castle.db.engine import create_engine, create_session_factory
from electric_castle.db.repo import GpuRepo, NodeRepo
from electric_castle.domain.gpu import GpuDevice, NodeInventory


@pytest.fixture
async def sessions(tmp_path: Path) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    url = f"sqlite+aiosqlite:///{tmp_path / 'ec.db'}"
    migrate.upgrade(url)
    engine = create_engine(url)
    yield create_session_factory(engine)
    await engine.dispose()


def _dev(uuid: str, index: int, mem: int = 1000) -> GpuDevice:
    return GpuDevice(
        uuid=uuid,
        index=index,
        vendor="fake",
        name="G",
        pci_bus_id=f"0000:0{index}:00.0",
        memory_total_bytes=mem,
    )


def _inv(*devices: GpuDevice) -> NodeInventory:
    return NodeInventory(node_id="n1", hostname="h", gpu_vendor="fake", gpus=list(devices))


async def test_sync_lifecycle(sessions: async_sessionmaker[AsyncSession]) -> None:
    t0 = datetime(2026, 1, 1, tzinfo=UTC)

    async with sessions.begin() as s:
        r = await NodeRepo(s).sync_inventory(_inv(_dev("a", 0), _dev("b", 1)), t0)
    assert (r.added, r.updated, r.missing) == (["a", "b"], [], [])

    t1 = t0 + timedelta(hours=1)
    async with sessions.begin() as s:
        r = await NodeRepo(s).sync_inventory(_inv(_dev("a", 0, mem=2000)), t1)
    assert (r.added, r.updated, r.missing) == ([], ["a"], ["b"])

    async with sessions() as s:
        rows = {g.uuid: g for g in await GpuRepo(s).list_all()}
    assert rows["a"].present
    assert rows["a"].memory_total_bytes == 2000
    assert (rows["a"].first_seen, rows["a"].last_seen) == (t0, t1)
    assert not rows["b"].present
    assert rows["b"].last_seen == t0
    assert rows["a"].last_seen.tzinfo is not None

    async with sessions.begin() as s:
        r = await NodeRepo(s).sync_inventory(_inv(_dev("a", 0), _dev("b", 1)), t1)
    assert r.returned == ["b"]

    async with sessions() as s:
        assert (await GpuRepo(s).get("b")).present  # type: ignore[union-attr]
        assert await GpuRepo(s).get("zzz") is None
        assert len(await GpuRepo(s).list_all(node_id="other")) == 0
