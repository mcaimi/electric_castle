"""Health checks, restart policy, startup gate, GPU-release wait and logs."""

from __future__ import annotations

import asyncio
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI

from electric_castle.gpu.fake import GIB, FakeProvider

from .helpers import spec, wait_status

FAST_RESTART = {"backoff_base_s": 0.05, "backoff_max_s": 0.2}


async def _events(client: httpx.AsyncClient, ref: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = (
        await client.get(f"/api/v1/instances/{ref}/events?limit=1000")
    ).json()["items"]
    return items


async def _wait(
    client: httpx.AsyncClient, ref: str, predicate: Any, timeout_s: float = 15
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    body: dict[str, Any] = {}
    while time.monotonic() < deadline:
        body = (await client.get(f"/api/v1/instances/{ref}")).json()
        if predicate(body):
            return body
        await asyncio.sleep(0.05)
    raise AssertionError(f"condition not met for {ref}: {body}")


async def test_crash_backs_off_and_relaunches(client: httpx.AsyncClient, tmp_path: Path) -> None:
    marker = tmp_path / "crashed-once"
    await client.post(
        "/api/v1/instances",
        json=spec(
            "phoenix",
            extra_args=["--fake-crash-after", "0.2", "--fake-crash-once", str(marker)],
            restart=FAST_RESTART,
        ),
    )
    first = await wait_status(client, "phoenix", "running")
    body = await _wait(
        client, "phoenix", lambda b: b["status"] == "running" and b["run_count"] == 2
    )
    assert body["restart_count"] == 1
    assert body["restart_streak"] == 1
    assert body["port"] == first["port"]
    assert body["placement"] == first["placement"]  # kept through backoff
    transitions = [
        (e["from_status"], e["to_status"])
        for e in await _events(client, "phoenix")
        if e["type"] == "instance.status"
    ]
    assert ("running", "backoff") in transitions
    assert ("backoff", "scheduled") in transitions
    backoff = next(e for e in await _events(client, "phoenix") if e["to_status"] == "backoff")
    assert backoff["message"].startswith("process exited with code 3; restarting in")
    runs = (await client.get("/api/v1/instances/phoenix/runs")).json()["items"]
    assert [(r["run_no"], r["end_reason"], r["exit_code"]) for r in runs] == [
        (2, None, None),
        (1, "exited", 3),
    ]


async def test_gives_up_after_max_restarts(client: httpx.AsyncClient) -> None:
    await client.post(
        "/api/v1/instances",
        json=spec(
            "doomed",
            extra_args=["--fake-crash-after", "0.1"],
            restart={**FAST_RESTART, "max_restarts": 2},
        ),
    )
    body = await wait_status(client, "doomed", "failed")
    assert body["status_reason"] == (
        "process exited with code 3; gave up after 2 restart(s) within 600s"
    )
    assert body["run_count"] == 3
    assert body["restart_count"] == 2
    assert body["placement"] is None

    # A manual start resets the streak.
    await client.post("/api/v1/instances/doomed/start")
    body = await _wait(client, "doomed", lambda b: b["run_count"] >= 4)
    assert body["restart_streak"] <= 1


async def test_unhealthy_instance_is_killed_and_restarted(client: httpx.AsyncClient) -> None:
    await client.post(
        "/api/v1/instances",
        json=spec(
            "sick",
            extra_args=["--fake-health-fail-after", "0.3"],
            health={"interval_s": 0.1, "failure_threshold": 2},
            restart={**FAST_RESTART, "max_restarts": 1},
        ),
    )
    body = await wait_status(client, "sick", "failed")
    assert body["status_reason"].startswith("health check failed 2 time(s): HTTP 500")
    assert body["status_reason"].endswith("gave up after 1 restart(s) within 600s")
    runs = (await client.get("/api/v1/instances/sick/runs")).json()["items"]
    assert [r["end_reason"] for r in runs] == ["unhealthy", "unhealthy"]
    assert all(r["exit_code"] == 0 for r in runs)  # killed gracefully
    statuses = [e["to_status"] for e in await _events(client, "sick")]
    assert statuses.count("unhealthy") == 2
    assert "backoff" in statuses


async def test_on_failure_does_not_restart_clean_exit(client: httpx.AsyncClient) -> None:
    await client.post(
        "/api/v1/instances",
        json=spec(
            "clean",
            extra_args=["--fake-crash-after", "0.1", "--fake-exit-code", "0"],
            restart={**FAST_RESTART, "policy": "on-failure"},
        ),
    )
    body = await wait_status(client, "clean", "failed")
    assert body["status_reason"] == ("process exited with code 0; clean exit under 'on-failure'")
    assert body["run_count"] == 1


async def test_stable_run_resets_streak(client: httpx.AsyncClient, tmp_path: Path) -> None:
    await client.post(
        "/api/v1/instances",
        json=spec(
            "steady",
            extra_args=["--fake-crash-after", "0.2", "--fake-crash-once", str(tmp_path / "m")],
            restart={**FAST_RESTART, "stable_reset_s": 0.5},
        ),
    )
    await _wait(client, "steady", lambda b: b["run_count"] == 2 and b["restart_streak"] == 1)
    body = await _wait(client, "steady", lambda b: b["restart_streak"] == 0)
    assert body["status"] == "running"
    assert body["restart_count"] == 1


async def test_startup_gate_serializes_starts_per_gpu(client: httpx.AsyncClient) -> None:
    pinned = {"memory_fraction": 0.2, "pin_uuids": ["GPU-fake-0000"]}
    for name in ("first", "second"):
        await client.post(
            "/api/v1/instances",
            json=spec(name, gpu=pinned, extra_args=["--fake-startup-delay", "0.6"]),
        )
    await wait_status(client, "first", "running")
    await wait_status(client, "second", "running")

    def ts(events: list[dict[str, Any]], to: str) -> datetime:
        return datetime.fromisoformat(next(e["ts"] for e in events if e["to_status"] == to))

    first, second = await _events(client, "first"), await _events(client, "second")
    a_start, a_ready = ts(first, "starting"), ts(first, "running")
    b_start, b_ready = ts(second, "starting"), ts(second, "running")
    # Whichever launched first, the other only launched after it became healthy.
    assert b_start >= a_ready or a_start >= b_ready


async def test_unrelated_gpus_start_in_parallel(client: httpx.AsyncClient) -> None:
    for i, name in enumerate(("left", "right")):
        await client.post(
            "/api/v1/instances",
            json=spec(
                name,
                gpu={"memory_fraction": 0.2, "pin_uuids": [f"GPU-fake-000{i}"]},
                extra_args=["--fake-startup-delay", "0.6"],
            ),
        )
    await wait_status(client, "left", "starting")
    await wait_status(client, "right", "starting")


async def test_stop_waits_for_gpu_memory_release(
    client: httpx.AsyncClient, running_app: FastAPI
) -> None:
    await client.post("/api/v1/instances", json=spec("holder"))
    body = await wait_status(client, "holder", "running")
    fake: FakeProvider = running_app.state.ec.agent.gpu
    gpu = body["placement"]["gpus"][0]["uuid"]
    pid = body["last_run"]["pid"]
    fake.set_process_usage(pid, gpu, 10 * GIB)  # the driver still lists the dead process

    await client.post("/api/v1/instances/holder/stop")
    await asyncio.sleep(0.6)
    assert (await client.get("/api/v1/instances/holder")).json()["status"] == "stopping"
    fake.clear_process(pid)
    body = await wait_status(client, "holder", "stopped")
    assert body["placement"] is None


async def test_gpu_release_timeout_is_recorded(
    client: httpx.AsyncClient, running_app: FastAPI
) -> None:
    await client.post("/api/v1/instances", json=spec("leaky"))
    body = await wait_status(client, "leaky", "running")
    fake: FakeProvider = running_app.state.ec.agent.gpu
    fake.set_process_usage(body["last_run"]["pid"], body["placement"]["gpus"][0]["uuid"], GIB)
    await client.post("/api/v1/instances/leaky/stop")
    await wait_status(client, "leaky", "stopped", timeout_s=10)
    kinds = [e["type"] for e in await _events(client, "leaky")]
    assert "instance.gpu_release_timeout" in kinds


async def test_logs(client: httpx.AsyncClient) -> None:
    r = await client.post("/api/v1/instances?start=false", json=spec("chatty"))
    assert r.status_code == 201
    assert (await client.get("/api/v1/instances/chatty/logs")).json() == {
        "run_no": None,
        "lines": [],
    }
    await client.post("/api/v1/instances/chatty/start")
    await wait_status(client, "chatty", "running")
    logs = (await client.get("/api/v1/instances/chatty/logs?tail=500")).json()
    assert logs["run_no"] == 1
    assert logs["lines"][0].startswith("==> run 1 starting at")
    assert any("ready" in line for line in logs["lines"])
    tail = (await client.get("/api/v1/instances/chatty/logs?tail=1")).json()["lines"]
    assert len(tail) == 1
    r = await client.get("/api/v1/instances/chatty/logs?run=5")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "run_not_found"
