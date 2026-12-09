from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import psutil
import pytest
from fastapi import FastAPI

from electric_castle.config import GpuSettings, Settings
from electric_castle.gpu.fake import GIB, FakeProvider

from .helpers import spec, wait_status


@pytest.fixture
def settings(settings: Settings) -> Settings:
    gpu = GpuSettings(
        provider="fake",
        sample_interval_s=3600,
        inventory_resync_s=0,
        fake_devices=[
            {
                "name": "Fake A100 80GB",
                "memory_gib": 80,
                "mig_slices": [
                    {"profile": "3g.40gb", "memory_gib": 40},
                    {"profile": "2g.20gb", "memory_gib": 20},
                ],
            },
            {"name": "Fake A100 80GB", "memory_gib": 80},
        ],
    )
    return settings.model_copy(update={"gpu": gpu})


def _fake(app: FastAPI) -> FakeProvider:
    fake: FakeProvider = app.state.ec.agent.gpu
    return fake


async def test_slices_are_listed_and_filterable(client: httpx.AsyncClient) -> None:
    items = (await client.get("/api/v1/gpus")).json()["items"]
    assert [(g["uuid"], g["kind"], g["parent_uuid"], g["mig_profile"]) for g in items] == [
        ("GPU-fake-0000", "gpu", None, None),
        ("MIG-fake-0000-00", "mig", "GPU-fake-0000", "3g.40gb"),
        ("MIG-fake-0000-01", "mig", "GPU-fake-0000", "2g.20gb"),
        ("GPU-fake-0001", "gpu", None, None),
    ]
    assert items[0]["mig_enabled"] is True
    assert items[1]["memory_total_bytes"] == 40 * GIB
    assert items[1]["telemetry"]["utilization_ratio"] is None

    slices = (await client.get("/api/v1/gpus?kind=mig")).json()["items"]
    assert [g["uuid"] for g in slices] == ["MIG-fake-0000-00", "MIG-fake-0000-01"]
    children = (await client.get("/api/v1/gpus?parent_uuid=GPU-fake-0000")).json()["items"]
    assert len(children) == 2
    assert (await client.get("/api/v1/gpus?kind=bogus")).status_code == 422


async def test_instance_runs_on_a_slice(client: httpx.AsyncClient) -> None:
    gpu = {"memory_fraction": 0.5, "mig_profile": "2g.20gb"}
    r = await client.post("/api/v1/instances", json=spec("on-mig", gpu=gpu))
    assert r.status_code == 201, r.text
    body = await wait_status(client, "on-mig", "running")
    assert [g["uuid"] for g in body["placement"]["gpus"]] == ["MIG-fake-0000-01"]
    log = Path(body["last_run"]["log_path"]).read_text()
    assert "visible='MIG-fake-0000-01'" in log

    slice_ = (await client.get("/api/v1/gpus/MIG-fake-0000-01")).json()
    assert slice_["reserved_fraction"] == 0.5


async def test_plain_requests_avoid_mig(client: httpx.AsyncClient) -> None:
    await client.post("/api/v1/instances", json=spec("plain", gpu={"memory_fraction": 0.2}))
    body = await wait_status(client, "plain", "running")
    assert [g["uuid"] for g in body["placement"]["gpus"]] == ["GPU-fake-0001"]


async def test_mig_request_validation(client: httpx.AsyncClient) -> None:
    gpu = {"memory_fraction": 0.5, "count": 2, "mig_profile": "any"}
    r = await client.post("/api/v1/instances", json=spec("tp-mig", gpu=gpu))
    assert r.status_code == 422


async def test_rescan_picks_up_a_new_layout(
    client: httpx.AsyncClient, running_app: FastAPI
) -> None:
    gpu = {"mode": "whole", "mig_profile": "1g.10gb"}
    await client.post("/api/v1/instances", json=spec("small-slice", gpu=gpu))
    await wait_status(client, "small-slice", "pending")
    plan = await client.post("/api/v1/scheduling/plan", json=gpu)
    assert "1g.10gb" in plan.json()["reason"]

    _fake(running_app).reconfigure_mig(0, [("1g.10gb", 10), ("1g.10gb", 10)])
    r = await client.post("/api/v1/gpus/rescan")
    assert r.status_code == 200, r.text
    result = r.json()
    assert sorted(result["added"]) == ["MIG-fake-0000-00-g1", "MIG-fake-0000-01-g1"]
    assert sorted(result["missing"]) == ["MIG-fake-0000-00", "MIG-fake-0000-01"]

    body = await wait_status(client, "small-slice", "running")
    assert body["placement"]["gpus"][0]["uuid"] == "MIG-fake-0000-00-g1"

    old = (await client.get("/api/v1/gpus/MIG-fake-0000-00")).json()
    assert old["present"] is False
    events = (await client.get("/api/v1/events?type=gpu.added&type=gpu.removed")).json()
    assert sorted((e["type"], e["data"]["gpu_uuid"]) for e in events["items"]) == [
        ("gpu.added", "MIG-fake-0000-00-g1"),
        ("gpu.added", "MIG-fake-0000-01-g1"),
        ("gpu.removed", "MIG-fake-0000-00"),
        ("gpu.removed", "MIG-fake-0000-01"),
    ]


async def test_rescan_needs_admin(anon_client: httpx.AsyncClient) -> None:
    assert (await anon_client.post("/api/v1/gpus/rescan")).status_code == 401


async def test_vanished_slice_fails_its_instance(
    client: httpx.AsyncClient, running_app: FastAPI
) -> None:
    gpu = {"memory_fraction": 0.5, "mig_profile": "any"}
    await client.post("/api/v1/instances", json=spec("doomed", gpu=gpu))
    body = await wait_status(client, "doomed", "running")
    first = body["placement"]["gpus"][0]["uuid"]
    pid = body["last_run"]["pid"]

    _fake(running_app).reconfigure_mig(0, [("3g.40gb", 40)])
    await client.post("/api/v1/gpus/rescan")

    body = await wait_status(client, "doomed", "failed")
    assert body["status_reason"] == f"GPU(s) no longer present: {first}"
    assert body["placement"] is None
    assert body["last_run"]["end_reason"] == "gpu_missing"
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == "zombie"

    # Started again, it is placed on the new layout.
    await client.post("/api/v1/instances/doomed/start")
    body = await wait_status(client, "doomed", "running")
    assert body["placement"]["gpus"][0]["uuid"] == "MIG-fake-0000-00-g1"


async def test_periodic_resync(client: httpx.AsyncClient, running_app: FastAPI) -> None:
    sync = running_app.state.ec.inventory_sync
    sync.interval_s = 0.05
    sync.start()
    _fake(running_app).reconfigure_mig(0, [])  # MIG mode off

    deadline = asyncio.get_running_loop().time() + 5
    while asyncio.get_running_loop().time() < deadline:
        parent = (await client.get("/api/v1/gpus/GPU-fake-0000")).json()
        if not parent["mig_enabled"]:
            break
        await asyncio.sleep(0.05)
    assert parent["mig_enabled"] is False
    assert (await client.get("/api/v1/gpus?kind=mig")).json()["items"][0]["present"] is False


async def test_node_counts_and_gpu_info_metric(
    client: httpx.AsyncClient, anon_client: httpx.AsyncClient
) -> None:
    node = (await client.get("/api/v1/nodes")).json()["items"][0]
    assert (node["gpu_count"], node["mig_slice_count"]) == (2, 2)

    text = (await anon_client.get("/metrics")).text
    assert (
        'ec_gpu_info{gpu_uuid="MIG-fake-0000-01",kind="mig",mig_profile="2g.20gb",'
        'node="test-node",parent_uuid="GPU-fake-0000"} 1.0'
    ) in text
    assert (
        'ec_gpu_info{gpu_uuid="GPU-fake-0001",kind="gpu",mig_profile="",'
        'node="test-node",parent_uuid=""} 1.0'
    ) in text
    # Slices have no utilization, so no series is exported for them.
    assert 'ec_gpu_utilization_ratio{gpu_index="0",gpu_name="Fake A100 80GB MIG' not in text
