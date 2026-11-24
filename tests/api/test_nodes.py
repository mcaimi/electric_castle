from __future__ import annotations

import asyncio

import httpx

from .helpers import spec


async def test_nodes(client: httpx.AsyncClient) -> None:
    await client.post("/api/v1/instances?start=false", json=spec("counted"))
    node: dict[str, object] = {}
    for _ in range(100):  # profiles are probed in the background at startup
        node = (await client.get("/api/v1/nodes/test-node")).json()
        profiles = node["profiles"]
        assert isinstance(profiles, list)
        if profiles and profiles[0]["checked"]:
            break
        await asyncio.sleep(0.05)
    assert node["hostname"]
    assert node["status"] == "ready"
    assert node["gpu_vendor"] == "fake"
    assert node["agent_url"] is None
    assert node["gpu_count"] == 2
    assert node["instance_count"] == 1
    assert node["profiles"] == [
        {
            "name": "default",
            "vllm_executable": node["profiles"][0]["vllm_executable"],  # type: ignore[index]
            "checked": True,
            "version": "0.0.0+fake",
            "error": None,
        }
    ]
    listed = (await client.get("/api/v1/nodes")).json()["items"]
    assert [n["id"] for n in listed] == ["test-node"]
    r = await client.get("/api/v1/nodes/elsewhere")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "node_not_found"
