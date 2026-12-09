from __future__ import annotations

import contextlib
import os
import shlex
import sys
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import httpx
import pytest
from asgi_lifespan import LifespanManager
from fastapi import FastAPI

from electric_castle.api.app import create_app
from electric_castle.config import Settings

FAKE_VLLM = Path(__file__).parent / "fixtures" / "fake_vllm.py"
BOOTSTRAP_TOKEN = "ec_00000000_" + "b" * 43


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep host EC_* variables and a local electric_castle.toml out of tests."""
    for key in list(os.environ):
        if key.startswith("EC_"):
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def _restore_logging() -> Iterator[None]:
    """CLI commands reconfigure the root logger; undo it so handlers never outlive a test."""
    import logging

    import structlog

    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers, root.level = handlers, level
    structlog.reset_defaults()


@pytest.fixture(scope="session")
def fake_vllm_executable(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A ``vllm`` executable that execs the fake server with this interpreter."""
    exe = tmp_path_factory.mktemp("vllm-venv") / "bin" / "vllm"
    exe.parent.mkdir()
    exe.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(FAKE_VLLM))} "$@"\n'
    )
    exe.chmod(0o755)
    return exe


def _free_port_range(size: int = 50) -> tuple[int, int]:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        base = int(s.getsockname()[1])
    base = min(base, 65535 - size)
    return base, base + size - 1


@pytest.fixture
def settings(tmp_path: Path, fake_vllm_executable: Path) -> Settings:
    start, end = _free_port_range()
    return Settings(
        data_dir=tmp_path / "data",
        node_name="test-node",
        gpu={"provider": "fake", "sample_interval_s": 3600},
        auth={"bootstrap_keys": [BOOTSTRAP_TOKEN]},
        ports={"range_start": start, "range_end": end},
        health={"startup_timeout_s": 10, "timeout_s": 1},
        runtime={
            "stop_grace_s": 5,
            "gpu_release_timeout_s": 2,
            "profiles": {"default": {"vllm_executable": str(fake_vllm_executable)}},
        },
    )


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings)


@pytest.fixture
async def running_app(app: FastAPI) -> AsyncIterator[FastAPI]:
    async with LifespanManager(app, startup_timeout=30, shutdown_timeout=30):
        config = app.state.ec.manager.config
        config.tick_s = 0.05
        config.schedule_retry_s = 0.2
        config.idle_s = 1.0
        yield app
        # Leave no fake vLLM processes behind.
        for supervisor_id in list(app.state.ec.manager.supervisors):
            await app.state.ec.manager.request_stop(supervisor_id, 0)
        for supervisor_id in list(app.state.ec.manager.supervisors):
            from electric_castle.domain.status import TERMINAL

            with contextlib.suppress(TimeoutError):
                await app.state.ec.manager.wait_for(supervisor_id, TERMINAL, 10)


@pytest.fixture
async def client(running_app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=running_app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"Authorization": f"Bearer {BOOTSTRAP_TOKEN}"},
        timeout=30,
    ) as c:
        yield c


@pytest.fixture
async def anon_client(running_app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=running_app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", timeout=30
    ) as c:
        yield c
