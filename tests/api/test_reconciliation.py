"""What a starting manager does with the state an earlier manager left behind."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import socket
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import psutil
import pytest
from asgi_lifespan import LifespanManager
from fastapi import FastAPI
from sqlalchemy import text

from electric_castle.api.app import create_app
from electric_castle.config import FakeDeviceSettings, Settings
from electric_castle.db.engine import create_engine
from electric_castle.domain.runtime import LaunchSpec, RuntimeHandle
from electric_castle.runtime.subprocess import SubprocessBackend

from ..conftest import BOOTSTRAP_TOKEN
from .helpers import spec, wait_status


@contextlib.asynccontextmanager
async def manager(settings: Settings) -> AsyncIterator[tuple[FastAPI, httpx.AsyncClient]]:
    """Run one manager lifetime. Exiting leaves instance processes running."""
    app = create_app(settings)
    async with LifespanManager(app, startup_timeout=30, shutdown_timeout=30):
        config = app.state.ec.manager.config
        config.tick_s = 0.05
        config.schedule_retry_s = 0.2
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={"Authorization": f"Bearer {BOOTSTRAP_TOKEN}"},
            timeout=30,
        ) as client:
            yield app, client


def with_runtime(settings: Settings, **changes: Any) -> Settings:
    return settings.model_copy(update={"runtime": settings.runtime.model_copy(update=changes)})


@pytest.fixture(autouse=True)
def _kill_leftovers(settings: Settings) -> Iterator[None]:
    yield
    root = str(settings.data_dir)
    for proc in psutil.process_iter():
        try:
            if proc.environ().get("EC_LAUNCH_TOKEN") and proc.cwd().startswith(root):
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                proc.kill()
        except psutil.Error:
            continue


def alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def kill_and_reap(pid: int) -> None:
    """Kill an instance; reap it as init would once its manager is gone."""
    os.killpg(pid, signal.SIGKILL)
    with contextlib.suppress(ChildProcessError):
        os.waitpid(pid, 0)


async def start_orphan(settings: Settings, executable: Path, instance_id: str) -> RuntimeHandle:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    backend = SubprocessBackend(settings.instances_dir)
    handle = await backend.start(
        LaunchSpec(
            instance_id=instance_id,
            run_no=1,
            argv=[str(executable), "serve", "m", "--port", str(port)],
        )
    )
    # Orphans found at startup are long-lived; wait until this one is fully up.
    for _ in range(200):
        if "ready" in Path(handle.log_path).read_text():
            return handle
        await asyncio.sleep(0.05)
    raise AssertionError("orphan never became ready")


async def events(client: httpx.AsyncClient, kind: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = (await client.get(f"/api/v1/events?type={kind}")).json()["items"]
    return items


async def test_running_instance_survives_manager_restart(settings: Settings) -> None:
    async with manager(settings) as (_, client):
        await client.post("/api/v1/instances", json=spec("durable"))
        before = await wait_status(client, "durable", "running")

    assert alive(before["last_run"]["pid"])
    async with manager(settings) as (_, client):
        after = await wait_status(client, "durable", "running")
        assert after["last_run"]["pid"] == before["last_run"]["pid"]
        assert after["run_count"] == 1
        await client.post("/api/v1/instances/durable/stop")
        await wait_status(client, "durable", "stopped")
    assert not alive(before["last_run"]["pid"])


async def test_process_lost_while_down_follows_restart_policy(settings: Settings) -> None:
    async with manager(settings) as (_, client):
        await client.post(
            "/api/v1/instances",
            json=spec("fragile", restart={"backoff_base_s": 0.05, "backoff_max_s": 0.1}),
        )
        await client.post("/api/v1/instances", json=spec("brittle", restart={"policy": "never"}))
        fragile = await wait_status(client, "fragile", "running")
        brittle = await wait_status(client, "brittle", "running")

    kill_and_reap(fragile["last_run"]["pid"])
    kill_and_reap(brittle["last_run"]["pid"])

    async with manager(settings) as (_, client):
        body = await wait_status(client, "brittle", "failed")
        assert body["status_reason"].endswith("while the manager was down")
        assert body["last_run"]["end_reason"] == "lost"

        body = await wait_status(client, "fragile", "running")
        assert body["run_count"] == 2
        runs = (await client.get("/api/v1/instances/fragile/runs")).json()["items"]
        assert runs[1]["end_reason"] == "lost"


async def test_orphan_is_killed(settings: Settings, fake_vllm_executable: Path) -> None:
    orphan = await start_orphan(settings, fake_vllm_executable, "ghost")
    assert alive(orphan.pid)
    async with manager(settings) as (_, client):
        assert not alive(orphan.pid)
        killed = await events(client, "orphan.killed")
        assert [(e["instance_id"], e["data"]["pid"]) for e in killed] == [("ghost", orphan.pid)]


async def test_orphan_is_ignored(settings: Settings, fake_vllm_executable: Path) -> None:
    orphan = await start_orphan(settings, fake_vllm_executable, "ghost")
    async with manager(with_runtime(settings, orphan_policy="ignore")) as (_, client):
        assert alive(orphan.pid)
        assert len(await events(client, "orphan.ignored")) == 1


async def _forget_launch(settings: Settings, instance_id: str) -> None:
    """Make the DB look like the manager crashed right after launching run 1."""
    engine = create_engine(settings.database_url)
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "UPDATE instances SET status='scheduled', runtime_handle=NULL, "
                    "run_count=0, running_since=NULL WHERE id=:id"
                ),
                {"id": instance_id},
            )
            await conn.execute(
                text("DELETE FROM instance_runs WHERE instance_id=:id"), {"id": instance_id}
            )
    finally:
        await engine.dispose()


async def test_unrecorded_launch_is_adopted(settings: Settings) -> None:
    async with manager(settings) as (_, client):
        created = (await client.post("/api/v1/instances", json=spec("lucky"))).json()
        before = await wait_status(client, "lucky", "running")
    await _forget_launch(settings, created["id"])

    async with manager(with_runtime(settings, orphan_policy="adopt")) as (_, client):
        after = await wait_status(client, "lucky", "running")
        assert after["last_run"]["pid"] == before["last_run"]["pid"]
        assert after["run_count"] == 1
        adopted = await events(client, "orphan.adopted")
        assert [e["instance_id"] for e in adopted] == [created["id"]]


async def test_unrecorded_launch_is_replaced_under_kill_policy(settings: Settings) -> None:
    async with manager(settings) as (_, client):
        created = (await client.post("/api/v1/instances", json=spec("unlucky"))).json()
        before = await wait_status(client, "unlucky", "running")
    await _forget_launch(settings, created["id"])

    async with manager(settings) as (_, client):
        after = await wait_status(client, "unlucky", "running")
        assert after["last_run"]["pid"] != before["last_run"]["pid"]
        assert not alive(before["last_run"]["pid"])
        assert len(await events(client, "orphan.killed")) == 1


async def test_instances_on_missing_gpus_fail(settings: Settings) -> None:
    async with manager(settings) as (_, client):
        await client.post(
            "/api/v1/instances",
            json=spec("stranded", gpu={"memory_fraction": 0.2, "pin_uuids": ["GPU-fake-0001"]}),
        )
        body = await wait_status(client, "stranded", "running")

    one_gpu = settings.model_copy(
        update={"gpu": settings.gpu.model_copy(update={"fake_devices": [FakeDeviceSettings()]})}
    )
    async with manager(one_gpu) as (_, client):
        failed = await wait_status(client, "stranded", "failed")
        assert failed["status_reason"] == "GPU(s) no longer present: GPU-fake-0001"
        assert failed["last_run"]["end_reason"] == "gpu_missing"
        assert not alive(body["last_run"]["pid"])
        gpus = {g["uuid"]: g for g in (await client.get("/api/v1/gpus")).json()["items"]}
        assert gpus["GPU-fake-0001"]["present"] is False
        assert gpus["GPU-fake-0001"]["reservations"] == []
