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


def _slice(uuid: str, parent: str, profile: str = "3g.40gb", mem: int = 500) -> GpuDevice:
    return GpuDevice(
        uuid=uuid,
        index=0,
        vendor="fake",
        name=f"G MIG {profile}",
        pci_bus_id="0000:00:00.0",
        memory_total_bytes=mem,
        kind="mig",
        parent_uuid=parent,
        mig_profile=profile,
        mig_gi_id=1,
        mig_ci_id=0,
    )


def test_mig_slice_requires_parent_and_profile() -> None:
    with pytest.raises(ValueError, match="parent_uuid and mig_profile"):
        GpuDevice(
            uuid="MIG-x", index=0, vendor="fake", name="G", pci_bus_id="p",
            memory_total_bytes=1, kind="mig",
        )  # fmt: skip
    with pytest.raises(ValueError, match="kind='mig' only"):
        GpuDevice(
            uuid="GPU-x", index=0, vendor="fake", name="G", pci_bus_id="p",
            memory_total_bytes=1, mig_profile="1g.10gb",
        )  # fmt: skip
    assert _slice("MIG-a", "GPU-a").is_mig
    assert not _dev("GPU-a", 0).is_mig


async def test_sync_mig_slices(sessions: async_sessionmaker[AsyncSession]) -> None:
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    parent = _dev("GPU-p", 0).model_copy(update={"mig_enabled": True})
    async with sessions.begin() as s:
        await NodeRepo(s).sync_inventory(_inv(parent, _slice("MIG-a", "GPU-p")), t0)

    async with sessions() as s:
        row = await GpuRepo(s).get("MIG-a")
        assert row is not None
        assert (row.kind, row.parent_uuid, row.mig_profile) == ("mig", "GPU-p", "3g.40gb")
        assert (row.mig_gi_id, row.mig_ci_id) == (1, 0)
        p = await GpuRepo(s).get("GPU-p")
        assert p is not None
        assert (p.kind, p.parent_uuid, p.mig_enabled) == ("gpu", None, True)

    # Layout recreated: new slice UUIDs, the old one is marked absent.
    async with sessions.begin() as s:
        r = await NodeRepo(s).sync_inventory(_inv(parent, _slice("MIG-b", "GPU-p")), t0)
    assert (r.added, r.missing) == (["MIG-b"], ["MIG-a"])
