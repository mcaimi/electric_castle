from __future__ import annotations

import httpx
from fastapi import FastAPI

from electric_castle import __version__
from electric_castle.api.app import create_app
from electric_castle.config import Settings


async def test_healthz(client: httpx.AsyncClient) -> None:
    r = await client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


async def test_readyz_after_startup(client: httpx.AsyncClient) -> None:
    r = await client.get("/readyz")
    assert r.status_code == 200
    assert r.json() == {"status": "ready", "checks": {"startup": True, "database": True}}


async def test_readyz_before_startup(app: FastAPI) -> None:
    # No lifespan: startup never ran and there is no engine.
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as c:
        r = await c.get("/readyz")
    assert r.status_code == 503
    assert r.json()["status"] == "not_ready"
    assert r.json()["checks"] == {"startup": False, "database": False}


async def test_startup_migrates_database(client: httpx.AsyncClient, settings: Settings) -> None:
    assert (settings.data_dir / "ec.db").exists()


async def test_unknown_route_uses_error_envelope(client: httpx.AsyncClient) -> None:
    r = await client.get("/nope")
    assert r.status_code == 404
    assert r.json() == {"error": {"code": "not_found", "message": "Not Found"}}


async def test_openapi_served(anon_client: httpx.AsyncClient) -> None:
    client = anon_client
    r = await client.get("/api/v1/openapi.json")
    assert r.status_code == 200
    schema = r.json()
    assert schema["info"]["version"] == __version__
    ops = {op["operationId"] for path in schema["paths"].values() for op in path.values()}
    assert {"system_healthz", "system_readyz"} <= ops
    assert "ErrorResponse" in schema["components"]["schemas"]
    for path in ("/api/v1/docs", "/api/v1/redoc"):
        assert (await client.get(path)).status_code == 200


async def test_openapi_can_be_disabled(settings: Settings) -> None:
    disabled = settings.model_copy(
        update={"server": settings.server.model_copy(update={"openapi_enabled": False})}
    )
    app = create_app(disabled)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as c:
        for path in ("/api/v1/openapi.json", "/api/v1/docs", "/api/v1/redoc"):
            assert (await c.get(path)).status_code == 404
