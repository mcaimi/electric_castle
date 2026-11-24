"""Node-wide start limit, restart storm breaker, event retention."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import httpx
from fastapi import FastAPI

from electric_castle.controller.housekeeping import Housekeeper
from electric_castle.db.repo import EventRepo

from .helpers import spec, wait_status


async def test_node_start_limit(client: httpx.AsyncClient, running_app: FastAPI) -> None:
    running_app.state.manager.config.max_concurrent_starts = 1
    for i, name in enumerate(("one", "two")):
        await client.post(
            "/api/v1/instances",
            json=spec(
                name,
                gpu={"memory_fraction": 0.2, "pin_uuids": [f"GPU-fake-000{i}"]},
                extra_args=["--fake-startup-delay", "0.8"],
            ),
        )
    seen_limit = False
    for _ in range(100):
        bodies = [(await client.get(f"/api/v1/instances/{n}")).json() for n in ("one", "two")]
        statuses = sorted(b["status"] for b in bodies)
        assert statuses != ["starting", "starting"], "node limit exceeded"
        if any("node limit 1" in (b["status_reason"] or "") for b in bodies):
            seen_limit = True
        if statuses == ["running", "running"]:
            break
        await asyncio.sleep(0.05)
    assert seen_limit
    await wait_status(client, "one", "running")
    await wait_status(client, "two", "running")


async def test_restart_storm_delays_restarts(
    client: httpx.AsyncClient, anon_client: httpx.AsyncClient, running_app: FastAPI
) -> None:
    config = running_app.state.manager.config
    config.storm_restarts = 3
    config.storm_backoff_s = 60
    restart = {"backoff_base_s": 0.05, "backoff_max_s": 0.1, "max_restarts": 10}
    for name in ("s1", "s2"):
        await client.post(
            "/api/v1/instances",
            json=spec(name, extra_args=["--fake-crash-after", "0.1"], restart=restart),
        )

    async def delayed() -> list[dict[str, object]]:
        bodies = [(await client.get(f"/api/v1/instances/{n}")).json() for n in ("s1", "s2")]
        return [b for b in bodies if "restart storm" in (b["status_reason"] or "")]

    for _ in range(200):
        if await delayed():
            break
        await asyncio.sleep(0.05)
    stormy = await delayed()
    assert stormy
    body = stormy[0]
    assert body["status"] == "backoff"
    until = datetime.fromisoformat(str(body["backoff_until"]))
    assert until - datetime.now(UTC) > timedelta(seconds=30)

    events = (await client.get("/api/v1/events?type=node.restart_storm")).json()["items"]
    assert len(events) == 1
    text = (await anon_client.get("/metrics")).text
    assert "ec_restart_storm 1.0" in text
    assert "ec_automatic_restarts_total 3.0" in text or "ec_automatic_restarts_total 4.0" in text


async def test_event_retention(running_app: FastAPI) -> None:
    sessions = running_app.state.sessionmaker
    now = datetime.now(UTC)
    async with sessions.begin() as session:
        repo = EventRepo(session)
        repo.add(now - timedelta(days=40), "test.old")
        repo.add(now - timedelta(days=1), "test.recent")
    keeper = Housekeeper(sessions, event_retention_days=30)
    assert await keeper.run_once() == 1
    async with sessions() as session:
        rows = await EventRepo(session).list_events(types=["test.old", "test.recent"])
        kinds = [e.type for e in rows]
    assert kinds == ["test.recent"]
    assert await Housekeeper(sessions, event_retention_days=0).run_once() == 0
