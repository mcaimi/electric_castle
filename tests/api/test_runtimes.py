from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest

from electric_castle.config import Settings


@pytest.fixture
def settings(settings: Settings, tmp_path: Path) -> Settings:
    settings.runtime.profiles["cached"] = settings.runtime.profiles["default"].model_copy(
        update={"env": {"HF_HOME": str(tmp_path / "hf"), "HF_TOKEN": "hf_secret"}}
    )
    return settings


@pytest.fixture(autouse=True)
def home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    return home


def _seed_cache(hub: Path) -> None:
    repo = hub / "models--acme--tiny"
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs" / "b1").write_bytes(b"x" * 42)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("abc123")
    (repo / "snapshots" / "abc123").mkdir(parents=True)
    (repo / "snapshots" / "abc123" / "config.json").symlink_to("../../blobs/b1")


async def _token(client: httpx.AsyncClient, scope: str) -> dict[str, str]:
    r = await client.post("/api/v1/api-keys", json={"name": f"k-{scope}", "scopes": [scope]})
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


async def test_list_runtimes(client: httpx.AsyncClient) -> None:
    items: list[dict[str, Any]] = []
    for _ in range(100):  # profiles are probed in the background at startup
        items = (await client.get("/api/v1/runtimes")).json()["items"]
        if all(i["checked"] for i in items):
            break
        await asyncio.sleep(0.05)
    assert [i["name"] for i in items] == ["cached", "default"]
    assert items[1]["version"] == "0.0.0+fake"
    assert items[1]["error"] is None
    assert set(items[1]) == {"name", "vllm_executable", "checked", "version", "error"}


async def test_get_runtime(client: httpx.AsyncClient, tmp_path: Path, home: Path) -> None:
    body = (await client.get("/api/v1/runtimes/cached")).json()
    assert body["hf_cache_dir"] == str(tmp_path / "hf" / "hub")
    assert body["hf_cache_source"] == "HF_HOME"
    assert "env" not in body
    assert "hf_secret" not in str(body)

    body = (await client.get("/api/v1/runtimes/default")).json()
    assert body["hf_cache_dir"] == str(home / ".cache" / "huggingface" / "hub")
    assert body["hf_cache_source"] == "default"


async def test_runtime_env_requires_admin(client: httpx.AsyncClient) -> None:
    r = await client.get("/api/v1/runtimes/cached/env")
    assert r.status_code == 200
    assert r.json()["env"]["HF_TOKEN"] == "hf_secret"
    for scope in ("read", "write"):
        r = await client.get("/api/v1/runtimes/cached/env", headers=await _token(client, scope))
        assert r.status_code == 403
        assert r.json()["error"]["code"] == "forbidden"
    read = await _token(client, "read")
    assert (await client.get("/api/v1/runtimes/cached", headers=read)).status_code == 200


async def test_runtime_models(client: httpx.AsyncClient, tmp_path: Path, home: Path) -> None:
    body = (await client.get("/api/v1/runtimes/cached/models")).json()
    assert body == {
        "runtime": "cached",
        "cache_dir": str(tmp_path / "hf" / "hub"),
        "cache_exists": False,
        "items": [],
    }

    _seed_cache(tmp_path / "hf" / "hub")
    body = (await client.get("/api/v1/runtimes/cached/models")).json()
    assert body["cache_exists"] is True
    [model] = body["items"]
    assert model["repo_id"] == "acme/tiny"
    assert model["size_bytes"] == 42
    assert [(r["commit"], r["refs"]) for r in model["revisions"]] == [("abc123", ["main"])]

    _seed_cache(home / ".cache" / "huggingface" / "hub")
    items = (await client.get("/api/v1/runtimes/default/models")).json()["items"]
    assert [m["repo_id"] for m in items] == ["acme/tiny"]


@pytest.mark.parametrize("path", ["", "/env", "/models"])
async def test_unknown_runtime(client: httpx.AsyncClient, path: str) -> None:
    r = await client.get(f"/api/v1/runtimes/nope{path}")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "runtime_not_found"
