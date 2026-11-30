"""Smoke tests on a real GPU host. Deselected by default.

Run on a host with GPUs and a vLLM installation::

    ELECTRIC_CASTLE_HW_VLLM=/opt/vllm/.venv/bin/vllm \\
    uv run --extra nvidia pytest -m gpu tests/hardware -v      # or --extra amd

Optional: ``ELECTRIC_CASTLE_HW_MODEL`` (default ``Qwen/Qwen2.5-0.5B-Instruct``) and
``ELECTRIC_CASTLE_HW_HF_HOME`` (model cache). The model is downloaded if not cached.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from asgi_lifespan import LifespanManager

from electric_castle.api.app import create_app
from electric_castle.config import GpuSettings, Settings
from electric_castle.gpu.factory import create_provider

from ..conftest import BOOTSTRAP_TOKEN

pytestmark = pytest.mark.gpu

VLLM = os.environ.get("ELECTRIC_CASTLE_HW_VLLM")
MODEL = os.environ.get("ELECTRIC_CASTLE_HW_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
HF_HOME = os.environ.get("ELECTRIC_CASTLE_HW_HF_HOME")
STARTUP_TIMEOUT_S = 1200.0

needs_vllm = pytest.mark.skipif(not VLLM, reason="set ELECTRIC_CASTLE_HW_VLLM")


@pytest.fixture
def hw_settings(tmp_path: Path) -> Settings:
    env = {"HF_HOME": HF_HOME} if HF_HOME else {}
    return Settings(
        data_dir=tmp_path / "data",
        node_name="hw-test",
        auth={"bootstrap_keys": [BOOTSTRAP_TOKEN]},
        health={"startup_timeout_s": STARTUP_TIMEOUT_S},
        restart={"policy": "never"},
        gpu={"provider": "auto", "sample_interval_s": 2},
        metrics={"interval_s": 2},
        runtime={"profiles": {"default": {"vllm_executable": VLLM or "/missing", "env": env}}},
    )


@pytest.fixture
async def hw_client(hw_settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(hw_settings)
    async with (
        LifespanManager(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={"Authorization": f"Bearer {BOOTSTRAP_TOKEN}"},
            timeout=60,
        ) as client,
    ):
        yield client
        for inst in (await client.get("/api/v1/instances")).json()["items"]:
            await client.delete(f"/api/v1/instances/{inst['id']}?force=true")


async def wait_running(client: httpx.AsyncClient, ref: str) -> dict[str, Any]:
    deadline = time.monotonic() + STARTUP_TIMEOUT_S + 60
    body: dict[str, Any] = {}
    while time.monotonic() < deadline:
        body = (await client.get(f"/api/v1/instances/{ref}")).json()
        if body["status"] == "running":
            return body
        if body["status"] == "failed":
            logs = (await client.get(f"/api/v1/instances/{ref}/logs?tail=80")).json()
            pytest.fail(f"{ref} failed: {body['status_reason']}\n" + "\n".join(logs["lines"]))
        await asyncio.sleep(2)
    pytest.fail(f"{ref} not running in time: {body}")


async def chat(endpoint: str, model: str) -> str:
    async with httpx.AsyncClient(timeout=120) as raw:
        r = await raw.post(
            f"{endpoint}/chat/completions",
            json={"model": model, "messages": [{"role": "user", "content": "Say hi."}],
                  "max_tokens": 8},
        )  # fmt: skip
        r.raise_for_status()
        return str(r.json()["choices"][0]["message"]["content"])


def test_gpus_are_detected() -> None:
    provider = create_provider(GpuSettings(provider="auto"))
    try:
        devices = provider.list_devices()
        assert devices, "no GPUs detected by NVML or amdsmi"
        samples = provider.sample()
        assert {s.uuid for s in samples} == {d.uuid for d in devices}
        assert all(s.memory_total_bytes > 0 for s in samples)
        gpus = [d for d in devices if d.kind == "gpu"]  # MIG slices share their parent's index
        assert sorted(d.index for d in gpus) == list(range(len(gpus)))
    finally:
        provider.shutdown()


@needs_vllm
async def test_two_fractional_instances_share_a_gpu(hw_client: httpx.AsyncClient) -> None:
    gpus = (await hw_client.get("/api/v1/gpus?kind=gpu")).json()["items"]
    usable = [g for g in gpus if not g["mig_enabled"]]
    if not usable:
        pytest.skip("every GPU is in MIG mode")
    first = usable[0]["uuid"]
    for name in ("share-a", "share-b"):
        r = await hw_client.post(
            "/api/v1/instances",
            json={
                "name": name,
                "model": MODEL,
                "gpu": {"memory_fraction": 0.3, "pin_uuids": [first]},
                "max_model_len": 2048,
            },
        )
        assert r.status_code == 201, r.text
    a = await wait_running(hw_client, "share-a")
    b = await wait_running(hw_client, "share-b")
    assert a["placement"]["gpus"][0]["uuid"] == b["placement"]["gpus"][0]["uuid"] == first
    assert await chat(a["endpoint"], MODEL)
    assert await chat(b["endpoint"], MODEL)

    await asyncio.sleep(5)  # let the collector attribute GPU memory
    for ref in ("share-a", "share-b"):
        m = (await hw_client.get(f"/api/v1/instances/{ref}/metrics")).json()
        assert m["vllm"] is not None
        if m["gpu_memory_bytes"] is not None:  # absent when the driver hides per-process usage
            assert m["gpu_memory_bytes"] > 0

    await hw_client.post("/api/v1/instances/share-a/stop")
    await hw_client.post("/api/v1/instances/share-b/stop")
    for ref in ("share-a", "share-b"):
        for _ in range(120):
            if (await hw_client.get(f"/api/v1/instances/{ref}")).json()["status"] == "stopped":
                break
            await asyncio.sleep(1)
    gpu = (await hw_client.get(f"/api/v1/gpus/{first}")).json()
    assert gpu["reservations"] == []


@needs_vllm
async def test_tensor_parallel_on_whole_gpus(hw_client: httpx.AsyncClient) -> None:
    gpus = (await hw_client.get("/api/v1/gpus?kind=gpu")).json()["items"]
    if len([g for g in gpus if not g["mig_enabled"]]) < 2:
        pytest.skip("needs at least 2 GPUs not in MIG mode")
    r = await hw_client.post(
        "/api/v1/instances",
        json={"name": "tp2", "model": MODEL, "gpu": {"mode": "whole", "count": 2},
              "max_model_len": 2048},
    )  # fmt: skip
    assert r.status_code == 201, r.text
    body = await wait_running(hw_client, "tp2")
    assert body["placement"]["tensor_parallel_size"] == 2
    assert body["placement"]["exclusive"] is True
    assert await chat(body["endpoint"], MODEL)
