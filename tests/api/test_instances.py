from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import psutil
from fastapi import FastAPI

from .helpers import spec, wait_status


async def test_full_lifecycle(client: httpx.AsyncClient) -> None:
    r = await client.post("/api/v1/instances", json=spec(served_model_name="qwen-small"))
    assert r.status_code == 201, r.text
    created = r.json()
    assert r.headers["location"] == f"/api/v1/instances/{created['id']}"
    assert created["desired_state"] == "running"
    assert created["generation"] == 1

    body = await wait_status(client, "qwen", "running")
    assert body["placement"]["memory_fraction"] == 0.3
    assert body["placement"]["tensor_parallel_size"] == 1
    assert body["placement"]["exclusive"] is False
    assert body["endpoint"] == f"http://127.0.0.1:{body['port']}/v1"
    run = body["last_run"]
    assert run["run_no"] == 1
    assert run["ended_at"] is None

    # The process really is the fake vLLM, with the placement applied.
    log = Path(run["log_path"]).read_text()
    assert "gpu_memory_utilization=0.3" in log
    assert f"port={body['port']}" in log
    gpu_index = body["placement"]["gpus"][0]["index"]
    assert f"visible='{gpu_index}'" in log
    async with httpx.AsyncClient() as raw:
        models = (await raw.get(f"{body['endpoint']}/models")).json()
    assert models["data"][0]["id"] == "qwen-small"

    gpus = (await client.get("/api/v1/gpus")).json()["items"]
    reserved = {g["uuid"]: g["reservations"] for g in gpus}
    assert reserved[body["placement"]["gpus"][0]["uuid"]] == [
        {"instance_id": created["id"], "instance_name": "qwen", "memory_fraction": 0.3,
         "exclusive": False}
    ]  # fmt: skip

    r = await client.post("/api/v1/instances/qwen/stop")
    assert r.status_code == 202
    body = await wait_status(client, "qwen", "stopped")
    assert body["placement"] is None
    assert body["last_run"]["end_reason"] == "stopped"
    assert body["last_run"]["exit_code"] == 0
    assert not psutil.pid_exists(run["pid"]) or psutil.Process(run["pid"]).status() == "zombie"

    await client.post("/api/v1/instances/qwen/start")
    body = await wait_status(client, "qwen", "running")
    assert body["run_count"] == 2
    assert body["port"] == run["port"]  # ports are sticky across runs
    runs = (await client.get("/api/v1/instances/qwen/runs")).json()["items"]
    assert [(r["run_no"], r["end_reason"]) for r in runs] == [(2, None), (1, "stopped")]

    r = await client.delete("/api/v1/instances/qwen")
    assert r.status_code == 204
    assert (await client.get("/api/v1/instances/qwen")).status_code == 404
    events = (await client.get(f"/api/v1/events?instance_id={created['id']}")).json()["items"]
    types = [e["type"] for e in events]
    assert types[0] == "instance.created"
    assert types[-1] == "instance.deleted"
    transitions = [
        (e["from_status"], e["to_status"]) for e in events if e["type"] == "instance.status"
    ]
    assert transitions[:4] == [
        ("pending", "scheduled"), ("scheduled", "starting"), ("starting", "running"),
        ("running", "stopping"),
    ]  # fmt: skip


async def test_create_stopped_and_lookup_by_id(client: httpx.AsyncClient) -> None:
    r = await client.post("/api/v1/instances?start=false", json=spec("idle"))
    body = r.json()
    assert body["status"] == "stopped"
    assert body["desired_state"] == "stopped"
    assert (await client.get(f"/api/v1/instances/{body['id']}")).json()["name"] == "idle"
    listed = (await client.get("/api/v1/instances?status=stopped")).json()["items"]
    assert [i["name"] for i in listed] == ["idle"]


async def test_validation_and_conflicts(client: httpx.AsyncClient) -> None:
    await client.post("/api/v1/instances?start=false", json=spec("dup"))
    r = await client.post("/api/v1/instances?start=false", json=spec("dup"))
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "name_taken"

    r = await client.post("/api/v1/instances", json=spec("p", runtime_profile="nope"))
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "unknown_profile"

    r = await client.post("/api/v1/instances", json=spec("x", extra_args=["--port", "1"]))
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"

    assert (await client.get("/api/v1/instances/missing")).status_code == 404
    assert (await client.post("/api/v1/instances/missing/start")).status_code == 404


async def test_unschedulable_waits_for_capacity(client: httpx.AsyncClient) -> None:
    # Two fake 80 GiB GPUs: two whole-GPU instances take everything.
    for name in ("big-a", "big-b"):
        await client.post("/api/v1/instances", json=spec(name, gpu={"mode": "whole"}))
    for name in ("big-a", "big-b"):
        await wait_status(client, name, "running")
    a, b = [(await client.get(f"/api/v1/instances/{n}")).json() for n in ("big-a", "big-b")]
    assert a["placement"]["gpus"][0]["uuid"] != b["placement"]["gpus"][0]["uuid"]
    assert a["placement"]["memory_fraction"] == 0.9

    await client.post("/api/v1/instances", json=spec("small"))
    body = await wait_status(client, "small", "pending")
    for _ in range(40):
        body = (await client.get("/api/v1/instances/small")).json()
        if body["status_reason"]:
            break
        await asyncio.sleep(0.05)
    assert "free" in body["status_reason"]

    plan = (await client.post("/api/v1/scheduling/plan", json={"memory_fraction": 0.3})).json()
    assert plan == {"schedulable": False, "placement": None, "reason": body["status_reason"]}

    await client.post("/api/v1/instances/big-a/stop")
    body = await wait_status(client, "small", "running")
    assert body["placement"]["gpus"][0]["uuid"] == a["placement"]["gpus"][0]["uuid"]


async def test_crash_marks_failed_and_start_recovers(client: httpx.AsyncClient) -> None:
    await client.post(
        "/api/v1/instances",
        json=spec(
            "crashy",
            extra_args=["--fake-crash-after", "0.3", "--fake-exit-code", "9"],
            restart={"policy": "never"},
        ),
    )
    body = await wait_status(client, "crashy", "failed")
    assert body["status_reason"] == "process exited with code 9"
    assert body["restart_count"] == 0
    assert body["placement"] is None
    assert body["last_run"]["end_reason"] == "exited"
    assert body["last_run"]["exit_code"] == 9
    assert body["desired_state"] == "running"

    await client.patch("/api/v1/instances/crashy", json={"extra_args": []})
    await client.post("/api/v1/instances/crashy/start")
    body = await wait_status(client, "crashy", "running")
    assert body["generation"] == 2
    assert body["run_count"] == 2


async def test_startup_timeout(client: httpx.AsyncClient) -> None:
    await client.post(
        "/api/v1/instances",
        json=spec(
            "slow",
            extra_args=["--fake-startup-delay", "30"],
            health={"startup_timeout_s": 0.5},
            restart={"policy": "never"},
        ),
    )
    body = await wait_status(client, "slow", "failed")
    assert body["status_reason"] == "not healthy within 0.5s"
    assert body["last_run"]["end_reason"] == "startup_timeout"


async def test_launch_failure(client: httpx.AsyncClient, running_app: FastAPI) -> None:
    from pathlib import Path

    from electric_castle.config import RuntimeProfile

    running_app.state.ec.agent.runtime.profiles["broken"] = RuntimeProfile(
        vllm_executable=Path("/nonexistent/vllm")
    )
    await client.post("/api/v1/instances", json=spec("broken", runtime_profile="broken"))
    body = await wait_status(client, "broken", "failed")
    assert body["status_reason"].startswith("launch failed:")
    assert body["run_count"] == 0
    assert body["placement"] is None


async def test_restart_and_update_while_running(client: httpx.AsyncClient) -> None:
    await client.post("/api/v1/instances", json=spec("svc"))
    first = await wait_status(client, "svc", "running")

    r = await client.post("/api/v1/instances/svc/restart")
    assert r.status_code == 202
    body = await _wait_run(client, "svc", 2)
    assert body["port"] == first["port"]
    events = (await client.get("/api/v1/instances/svc/events")).json()["items"]
    stopping = [e for e in events if e["to_status"] == "stopping"]
    assert [e["message"] for e in stopping] == ["restart requested"]

    r = await client.patch("/api/v1/instances/svc", json={"gpu": {"memory_fraction": 0.5}})
    assert r.status_code == 200
    assert r.json()["generation"] == 2
    body = await _wait_run(client, "svc", 3)
    assert body["placement"]["memory_fraction"] == 0.5
    log = Path(body["last_run"]["log_path"]).read_text()
    assert "gpu_memory_utilization=0.5" in log


async def _wait_run(client: httpx.AsyncClient, ref: str, run_no: int) -> dict[str, Any]:
    import time

    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        body: dict[str, Any] = (await client.get(f"/api/v1/instances/{ref}")).json()
        if body["status"] == "running" and body["run_count"] == run_no:
            return body
        await asyncio.sleep(0.05)
    raise AssertionError(f"run {run_no} of {ref} never became healthy: {body}")


async def test_rename_via_patch(client: httpx.AsyncClient) -> None:
    await client.post("/api/v1/instances?start=false", json=spec("old"))
    await client.post("/api/v1/instances?start=false", json=spec("taken"))
    r = await client.patch("/api/v1/instances/old", json={"name": "taken"})
    assert r.status_code == 409
    r = await client.patch("/api/v1/instances/old", json={"name": "new"})
    assert r.status_code == 200
    assert r.json()["name"] == "new"
    r = await client.patch("/api/v1/instances/new", json={"gpu": {"memory_fraction": 2}})
    assert r.status_code == 422


async def test_plan_tensor_parallel(client: httpx.AsyncClient) -> None:
    plan = (
        await client.post("/api/v1/scheduling/plan", json={"memory_fraction": 0.4, "count": 2})
    ).json()
    assert plan["schedulable"] is True
    assert [g["index"] for g in plan["placement"]["gpus"]] == [0, 1]
    assert plan["placement"]["tensor_parallel_size"] == 2


async def test_delete_force(client: httpx.AsyncClient) -> None:
    await client.post(
        "/api/v1/instances", json=spec("stubborn", extra_args=["--fake-ignore-sigterm"])
    )
    body = await wait_status(client, "stubborn", "running")
    r = await client.delete("/api/v1/instances/stubborn?force=true")
    assert r.status_code == 204
    pid = body["last_run"]["pid"]
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == "zombie"
