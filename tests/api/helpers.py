from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx


async def wait_status(
    client: httpx.AsyncClient, ref: str, status: str, timeout_s: float = 15.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    body: dict[str, Any] = {}
    while time.monotonic() < deadline:
        r = await client.get(f"/api/v1/instances/{ref}")
        assert r.status_code == 200, r.text
        body = r.json()
        if body["status"] == status:
            return body
        await asyncio.sleep(0.05)
    raise AssertionError(
        f"{ref} never reached {status!r}; last: {body.get('status')} ({body.get('status_reason')})"
    )


def spec(name: str = "qwen", **kw: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "name": name,
        "model": "test/model",
        "gpu": {"memory_fraction": 0.3},
    }
    body.update(kw)
    return body
