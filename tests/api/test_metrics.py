from __future__ import annotations

import httpx
from asgi_lifespan import LifespanManager
from fastapi import FastAPI

from electric_castle.api.app import create_app
from electric_castle.config import Settings
from electric_castle.gpu.fake import GIB, FakeProvider

from .helpers import spec, wait_status


async def _collect(app: FastAPI) -> None:
    await app.state.ec.gpu_sampler.sample_once()
    await app.state.ec.metrics_collector.collect_once()


async def test_instance_metrics(client: httpx.AsyncClient, running_app: FastAPI) -> None:
    await client.post("/api/v1/instances", json=spec("measured"))
    body = await wait_status(client, "measured", "running")
    await _collect(running_app)
    await _collect(running_app)

    m = (await client.get("/api/v1/instances/measured/metrics")).json()
    assert m["status"] == "running"
    assert m["run_no"] == 1
    assert body["last_run"]["pid"] in m["pids"]
    assert m["rss_bytes"] > 0
    assert m["cpu_seconds"] >= 0
    assert m["vllm"]["requests_running"] == 0.0
    assert m["vllm"]["kv_cache_usage_ratio"] == 0.0
    assert m["vllm"]["request_success_total"] > 0
    assert m["mean_time_to_first_token_s"] is not None
    assert m["prompt_tokens_per_s"] > 0  # fake counters grow with every request
    assert m["generation_tokens_per_s"] > m["prompt_tokens_per_s"]


async def test_gpu_memory_attribution(client: httpx.AsyncClient, running_app: FastAPI) -> None:
    await client.post(
        "/api/v1/instances",
        json=spec("holder", gpu={"memory_fraction": 0.2, "pin_uuids": ["GPU-fake-0000"]}),
    )
    body = await wait_status(client, "holder", "running")
    fake: FakeProvider = running_app.state.ec.agent.gpu
    fake.set_process_usage(body["last_run"]["pid"], "GPU-fake-0000", 5 * GIB)
    fake.set_process_usage(999_999, "GPU-fake-0000", 3 * GIB)  # someone else's process
    await _collect(running_app)

    m = (await client.get("/api/v1/instances/holder/metrics")).json()
    assert m["gpu_memory_bytes"] == 5 * GIB
    assert m["gpu_memory_by_gpu"] == {"GPU-fake-0000": 5 * GIB}

    gpu = (await client.get("/api/v1/gpus/GPU-fake-0000")).json()
    assert gpu["foreign_memory_bytes"] == 3 * GIB
    summary = (await client.get("/api/v1/metrics/summary")).json()
    g0 = next(g for g in summary["gpus"] if g["uuid"] == "GPU-fake-0000")
    assert g0["foreign_memory_bytes"] == 3 * GIB
    assert g0["memory_used_bytes"] == 8 * GIB
    assert g0["memory_reserved_ratio"] == 0.2
    fake.clear_process(999_999)
    fake.clear_process(body["last_run"]["pid"])


async def test_summary_and_targets(client: httpx.AsyncClient, running_app: FastAPI) -> None:
    await client.post("/api/v1/instances", json=spec("up"))
    await client.post("/api/v1/instances?start=false", json=spec("down"))
    up = await wait_status(client, "up", "running")
    await _collect(running_app)

    summary = (await client.get("/api/v1/metrics/summary")).json()
    assert summary["node_id"] == "test-node"
    assert summary["totals"]["instances_by_status"] == {"running": 1, "stopped": 1}
    assert summary["totals"]["gpu_memory_total_bytes"] == 160 * GIB
    names = {i["name"]: i for i in summary["instances"]}
    assert names["down"]["sampled_at"] is None
    assert names["up"]["vllm"] is not None

    down = (await client.get("/api/v1/instances/down/metrics")).json()
    assert down["status"] == "stopped"
    assert down["pids"] == []
    assert down["vllm"] is None

    targets = (await client.get("/api/v1/prometheus/targets")).json()
    assert targets == [
        {
            "targets": [f"127.0.0.1:{up['port']}"],
            "labels": {
                "node": "test-node",
                "instance_id": up["id"],
                "instance_name": "up",
                "model": "test/model",
            },
        }
    ]


async def test_prometheus_exposition(
    client: httpx.AsyncClient, anon_client: httpx.AsyncClient, running_app: FastAPI
) -> None:
    await client.post("/api/v1/instances", json=spec("scraped"))
    body = await wait_status(client, "scraped", "running")
    await _collect(running_app)

    r = await anon_client.get("/metrics")  # no auth by default
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    text = r.text
    assert 'ec_gpu_memory_total_bytes{gpu_index="0",gpu_name="Fake GPU 80GB"' in text
    assert "ec_gpu_memory_reserved_ratio{" in text
    status_line = (
        f'ec_instance_status{{instance_id="{body["id"]}",instance_name="scraped",'
        f'model="test/model",node="test-node",status="running"}} 1.0'
    )
    assert status_line in text
    assert "ec_instance_requests_running{" in text
    assert "ec_instance_prompt_tokens_total{" in text
    assert "ec_instance_rss_bytes{" in text
    assert "ec_instance_restarts_total{" in text
    assert "ec_health_check_failures_total 0.0" in text
    http = 'ec_http_requests_total{method="GET",route="/api/v1/instances/{ref}",status="200"}'
    assert http in text
    assert "_created" not in text


async def test_metrics_can_require_auth(settings: Settings) -> None:
    locked = settings.model_copy(
        update={"auth": settings.auth.model_copy(update={"metrics_require_auth": True})}
    )
    app = create_app(locked)
    async with (
        LifespanManager(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c,
    ):
        assert (await c.get("/metrics")).status_code == 401
        token = locked.auth.bootstrap_keys[0].get_secret_value()
        r = await c.get("/metrics", headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 200
