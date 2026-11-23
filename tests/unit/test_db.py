from __future__ import annotations

import asyncio
from pathlib import Path

from sqlalchemy import text

from electric_castle.db import migrate
from electric_castle.db.engine import create_engine


def _url(tmp_path: Path) -> str:
    return f"sqlite+aiosqlite:///{tmp_path / 'nested' / 'ec.db'}"


async def test_sqlite_pragmas_applied(tmp_path: Path) -> None:
    engine = create_engine(_url(tmp_path))
    try:
        async with engine.connect() as conn:
            assert (await conn.execute(text("PRAGMA journal_mode"))).scalar() == "wal"
            assert (await conn.execute(text("PRAGMA foreign_keys"))).scalar() == 1
            assert (await conn.execute(text("PRAGMA busy_timeout"))).scalar() == 5000
    finally:
        await engine.dispose()
    assert (tmp_path / "nested" / "ec.db").exists()


async def test_upgrade_to_head(tmp_path: Path) -> None:
    url = _url(tmp_path)
    assert await migrate.current_revision(url) is None
    await asyncio.to_thread(migrate.upgrade, url)
    head = migrate.head_revision()
    assert head is not None
    assert await migrate.current_revision(url) == head


def test_models_match_migrations(tmp_path: Path) -> None:
    url = _url(tmp_path)
    migrate.upgrade(url)
    migrate.check(url)


async def test_upgrade_is_safe_inside_running_loop(tmp_path: Path) -> None:
    url = _url(tmp_path)
    migrate.upgrade(url)  # would fail with "asyncio.run() cannot be called from a running loop"
    assert await migrate.current_revision(url) == migrate.head_revision()


async def test_upgrade_errors_propagate_from_helper_thread(tmp_path: Path) -> None:
    import pytest
    from alembic.util import CommandError

    with pytest.raises(CommandError):
        migrate.upgrade(_url(tmp_path), "nonexistent")
