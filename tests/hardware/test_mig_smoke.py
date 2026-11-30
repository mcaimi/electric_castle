"""MIG smoke tests on a real NVIDIA host with a MIG layout. Deselected by default.

Partition at least one GPU first (two or more slices for the concurrency test), then::

    ELECTRIC_CASTLE_HW_VLLM=/opt/vllm/.venv/bin/vllm \\
    uv run --extra nvidia pytest -m mig tests/hardware -v

Per-process memory on MIG needs the privileges NVML asks for; without them the attribution checks
are skipped and only placement and serving are verified.
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from electric_castle.config import GpuSettings
from electric_castle.gpu.base import GpuProvider, GpuProviderError
from electric_castle.gpu.factory import create_provider

from .test_gpu_smoke import MODEL, chat, hw_client, hw_settings, needs_vllm, wait_running

__all__ = ["hw_client", "hw_settings"]  # fixtures re-exported for this module

pytestmark = [pytest.mark.gpu, pytest.mark.nvidia, pytest.mark.mig]


def _nvidia() -> GpuProvider:
    try:
        return create_provider(GpuSettings(provider="nvidia"))
    except GpuProviderError as exc:
        pytest.skip(f"no NVIDIA GPU: {exc}")


def test_slices_are_discovered() -> None:
    provider = _nvidia()
    try:
        slices = [d for d in provider.list_devices() if d.is_mig]
        if not slices:
            pytest.skip("no MIG slices configured")
        devices = {d.uuid: d for d in provider.list_devices()}
        samples = {s.uuid: s for s in provider.sample()}
    finally:
        provider.shutdown()
    for s in slices:
        assert s.uuid.startswith("MIG-")
        assert s.mig_profile not in (None, "unknown"), s.name
        assert s.parent_uuid is not None
        parent = devices[s.parent_uuid]
        assert parent.mig_enabled
        assert 0 < s.memory_total_bytes < parent.memory_total_bytes
        assert samples[s.uuid].memory_total_bytes == s.memory_total_bytes
        assert samples[s.uuid].utilization_ratio is None


async def _create(client: httpx.AsyncClient, name: str, gpu: dict[str, Any]) -> None:
    r = await client.post(
        "/api/v1/instances",
        json={"name": name, "model": MODEL, "gpu": gpu, "max_model_len": 2048},
    )
    assert r.status_code == 201, r.text


@needs_vllm
async def test_instance_serves_from_a_slice(hw_client: httpx.AsyncClient) -> None:
    slices = (await hw_client.get("/api/v1/gpus?kind=mig")).json()["items"]
    if not slices:
        pytest.skip("no MIG slices configured")
    target = max(slices, key=lambda g: g["memory_total_bytes"])
    await _create(hw_client, "mig-one", {"mode": "whole", "pin_uuids": [target["uuid"]]})
    body = await wait_running(hw_client, "mig-one")
    assert body["placement"]["gpus"][0]["uuid"] == target["uuid"]
    assert await chat(body["endpoint"], MODEL)

    await asyncio.sleep(5)
    gpu = (await hw_client.get(f"/api/v1/gpus/{target['uuid']}")).json()
    assert gpu["telemetry"]["memory_used_bytes"] > 0
    m = (await hw_client.get("/api/v1/instances/mig-one/metrics")).json()
    if m["gpu_memory_bytes"] is not None:  # absent when NVML hides per-process usage
        assert m["gpu_memory_bytes"] > 0

    await hw_client.post("/api/v1/instances/mig-one/stop")
    for _ in range(120):
        if (await hw_client.get("/api/v1/instances/mig-one")).json()["status"] == "stopped":
            break
        await asyncio.sleep(1)
    gpu = (await hw_client.get(f"/api/v1/gpus/{target['uuid']}")).json()
    assert gpu["reservations"] == []
    assert gpu["processes"] == []


@needs_vllm
async def test_sibling_slices_start_concurrently(hw_client: httpx.AsyncClient) -> None:
    slices = (await hw_client.get("/api/v1/gpus?kind=mig")).json()["items"]
    by_parent: dict[str, list[dict[str, Any]]] = {}
    for s in slices:
        by_parent.setdefault(s["parent_uuid"], []).append(s)
    siblings = next((v for v in by_parent.values() if len(v) >= 2), None)
    if siblings is None:
        pytest.skip("needs a GPU with at least 2 MIG slices")
    a, b = siblings[:2]
    await _create(hw_client, "sib-a", {"mode": "whole", "pin_uuids": [a["uuid"]]})
    await _create(hw_client, "sib-b", {"mode": "whole", "pin_uuids": [b["uuid"]]})
    body_a, body_b = await asyncio.gather(
        wait_running(hw_client, "sib-a"), wait_running(hw_client, "sib-b")
    )
    assert await chat(body_a["endpoint"], MODEL)
    assert await chat(body_b["endpoint"], MODEL)
