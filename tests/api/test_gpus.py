from __future__ import annotations

import httpx
from fastapi import FastAPI

from electric_castle.gpu.fake import GIB, FakeProvider


async def test_list_gpus(client: httpx.AsyncClient) -> None:
    r = await client.get("/api/v1/gpus")
    assert r.status_code == 200
    items = r.json()["items"]
    assert [g["uuid"] for g in items] == ["GPU-fake-0000", "GPU-fake-0001"]
    g = items[0]
    assert g["node_id"] == "test-node"
    assert g["vendor"] == "fake"
    assert g["present"] is True
    assert g["memory_total_bytes"] == 80 * GIB
    assert g["telemetry"]["memory_used_bytes"] == 0
    assert g["telemetry"]["memory_used_ratio"] == 0.0
    assert g["processes"] == []
    assert g["reservations"] == []
    assert g["reserved_fraction"] == 0.0


async def test_filter_by_node(client: httpx.AsyncClient) -> None:
    assert len((await client.get("/api/v1/gpus?node_id=test-node")).json()["items"]) == 2
    assert (await client.get("/api/v1/gpus?node_id=elsewhere")).json()["items"] == []


async def test_get_gpu_with_live_processes(client: httpx.AsyncClient, running_app: FastAPI) -> None:
    app = running_app
    fake: FakeProvider = app.state.ec.agent.gpu
    fake.set_process_usage(4242, "GPU-fake-0001", 20 * GIB)
    fake.set_utilization("GPU-fake-0001", 0.75)
    await app.state.ec.gpu_sampler.sample_once()

    r = await client.get("/api/v1/gpus/GPU-fake-0001")
    assert r.status_code == 200
    body = r.json()
    assert body["processes"] == [{"pid": 4242, "used_bytes": 20 * GIB}]
    assert body["telemetry"]["memory_used_ratio"] == 0.25
    assert body["telemetry"]["utilization_ratio"] == 0.75


async def test_unknown_gpu(client: httpx.AsyncClient) -> None:
    r = await client.get("/api/v1/gpus/GPU-nope")
    assert r.status_code == 404
    assert r.json() == {
        "error": {
            "code": "gpu_not_found",
            "message": "GPU 'GPU-nope' not found",
            "details": {"uuid": "GPU-nope"},
        }
    }
