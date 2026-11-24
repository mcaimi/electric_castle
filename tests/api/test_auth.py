from __future__ import annotations

import httpx
from fastapi import FastAPI

from electric_castle.api.app import create_app
from electric_castle.config import Settings


async def test_missing_token(anon_client: httpx.AsyncClient) -> None:
    r = await anon_client.get("/api/v1/gpus")
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    assert r.json()["error"]["code"] == "unauthenticated"


async def test_invalid_token(anon_client: httpx.AsyncClient) -> None:
    for token in ["nonsense", "ec_00000000_" + "x" * 43]:
        r = await anon_client.get("/api/v1/gpus", headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 401


async def test_probes_need_no_token(anon_client: httpx.AsyncClient) -> None:
    assert (await anon_client.get("/healthz")).status_code == 200
    assert (await anon_client.get("/readyz")).status_code == 200


async def test_key_lifecycle_and_scopes(
    client: httpx.AsyncClient, anon_client: httpx.AsyncClient
) -> None:
    r = await client.post("/api/v1/api-keys", json={"name": "ci", "scopes": ["read"]})
    assert r.status_code == 201
    created = r.json()
    token = created["token"]
    assert token.startswith(f"ec_{created['prefix']}_")
    auth = {"Authorization": f"Bearer {token}"}

    assert (await anon_client.get("/api/v1/gpus", headers=auth)).status_code == 200
    r = await anon_client.post(
        "/api/v1/instances",
        headers=auth,
        json={"name": "x", "model": "m", "gpu": {"memory_fraction": 0.1}},
    )
    assert r.status_code == 403
    assert r.json()["error"]["details"]["required_scope"] == "write"
    assert (await anon_client.get("/api/v1/api-keys", headers=auth)).status_code == 403

    listed = (await client.get("/api/v1/api-keys")).json()["items"]
    assert [k["name"] for k in listed] == ["ci"]
    assert "token" not in listed[0]
    assert listed[0]["last_used_at"] is not None

    assert (await client.delete(f"/api/v1/api-keys/{created['id']}")).status_code == 204
    assert (await client.delete(f"/api/v1/api-keys/{created['id']}")).status_code == 204
    assert (await anon_client.get("/api/v1/gpus", headers=auth)).status_code == 401
    assert (await client.delete("/api/v1/api-keys/nope")).status_code == 404


async def test_admin_implies_write(
    client: httpx.AsyncClient, anon_client: httpx.AsyncClient
) -> None:
    token = (
        await client.post("/api/v1/api-keys", json={"name": "ops", "scopes": ["write"]})
    ).json()["token"]
    r = await anon_client.post(
        "/api/v1/scheduling/plan",
        headers={"Authorization": f"Bearer {token}"},
        json={"memory_fraction": 0.1},
    )
    assert r.status_code == 200


async def test_openapi_documents_scopes(client: httpx.AsyncClient) -> None:
    schema = (await client.get("/api/v1/openapi.json")).json()
    ops = {op["operationId"]: op for path in schema["paths"].values() for op in path.values()}
    assert ops["instances_create"]["x-required-scope"] == "write"
    assert ops["instances_list"]["x-required-scope"] == "read"
    assert ops["api_keys_create"]["x-required-scope"] == "admin"
    assert "x-required-scope" not in ops["system_healthz"]
    assert schema["components"]["securitySchemes"]["bearerAuth"]["scheme"] == "bearer"


async def test_auth_disabled(settings: Settings) -> None:
    from asgi_lifespan import LifespanManager

    open_settings = settings.model_copy(
        update={"auth": settings.auth.model_copy(update={"enabled": False})}
    )
    app: FastAPI = create_app(open_settings)
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            assert (await c.get("/api/v1/api-keys")).status_code == 200


async def test_openapi_can_require_auth(settings: Settings) -> None:
    locked = settings.model_copy(
        update={"server": settings.server.model_copy(update={"openapi_require_auth": True})}
    )
    app = create_app(locked)
    transport = httpx.ASGITransport(app=app)
    from asgi_lifespan import LifespanManager

    async with (
        LifespanManager(app),
        httpx.AsyncClient(transport=transport, base_url="http://test") as c,
    ):
        assert (await c.get("/api/v1/openapi.json")).status_code == 401
        assert (await c.get("/api/v1/docs")).status_code == 200
