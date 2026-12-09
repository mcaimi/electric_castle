from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Any

import httpx
import pytest

from electric_castle.config import RuntimeProfile, Settings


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


@pytest.fixture
def late_vllm(settings: Settings, tmp_path: Path, fake_vllm_executable: Path) -> Path:
    """A profile whose executable is installed only after startup."""
    exe = tmp_path / "late" / "bin" / "vllm"
    settings.runtime.profiles["late"] = RuntimeProfile(vllm_executable=exe)
    return exe


async def _wait_checked(client: httpx.AsyncClient) -> None:
    for _ in range(100):
        if all(i["checked"] for i in (await client.get("/api/v1/runtimes")).json()["items"]):
            return
        await asyncio.sleep(0.05)
    raise AssertionError("startup probe did not finish")


async def test_rescan_runtime(
    late_vllm: Path, client: httpx.AsyncClient, fake_vllm_executable: Path
) -> None:
    await _wait_checked(client)
    before = (await client.get("/api/v1/runtimes/late")).json()
    assert before["error"] == "executable not found"
    assert not (await client.get("/api/v1/events?type=runtime.rescanned")).json()["items"]

    late_vllm.parent.mkdir(parents=True)
    shutil.copy(fake_vllm_executable, late_vllm)
    r = await client.post("/api/v1/runtimes/late/rescan")
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["name"], body["checked"], body["version"], body["error"]) == (
        "late",
        True,
        "0.0.0+fake",
        None,
    )
    assert (await client.get("/api/v1/runtimes/late")).json()["version"] == "0.0.0+fake"

    [event] = (await client.get("/api/v1/events?type=runtime.rescanned")).json()["items"]
    assert (event["from_status"], event["to_status"], event["message"]) == (
        "unusable",
        "ready",
        "0.0.0+fake",
    )
    assert event["data"] == {
        "runtime": "late",
        "version": "0.0.0+fake",
        "error": None,
        "previous_version": None,
        "previous_error": "executable not found",
        "changed": True,
    }


async def test_rescan_all_runtimes(late_vllm: Path, client: httpx.AsyncClient) -> None:
    await _wait_checked(client)
    r = await client.post("/api/v1/runtimes/rescan")
    assert r.status_code == 200, r.text
    items = r.json()["items"]
    assert [(i["name"], i["checked"]) for i in items] == [
        ("cached", True),
        ("default", True),
        ("late", True),
    ]
    assert items[2]["error"] == "executable not found"
    events = (await client.get("/api/v1/events?type=runtime.rescanned")).json()["items"]
    assert sorted(e["data"]["runtime"] for e in events) == ["cached", "default", "late"]
    assert not any(e["data"]["changed"] for e in events)


async def test_rescan_unknown_runtime(client: httpx.AsyncClient) -> None:
    r = await client.post("/api/v1/runtimes/nope/rescan")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "runtime_not_found"


@pytest.mark.parametrize("path", ["/rescan", "/default/rescan"])
async def test_rescan_requires_admin(client: httpx.AsyncClient, path: str) -> None:
    for scope in ("read", "write"):
        r = await client.post(f"/api/v1/runtimes{path}", headers=await _token(client, scope))
        assert r.status_code == 403
        assert r.json()["error"]["code"] == "forbidden"
