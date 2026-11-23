from __future__ import annotations

import asyncio
import contextlib
import os
import shlex
import signal
import socket
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from pathlib import Path

import httpx
import psutil
import pytest

from electric_castle.config import RuntimeProfile
from electric_castle.domain.runtime import LaunchSpec, RuntimeHandle
from electric_castle.runtime.command import build_env, build_vllm_argv
from electric_castle.runtime.subprocess import SubprocessBackend

FAKE_VLLM = Path(__file__).parent.parent / "fixtures" / "fake_vllm.py"

Launcher = Callable[..., Awaitable[tuple[RuntimeHandle, int]]]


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


@pytest.fixture
def profile(fake_vllm_executable: Path) -> RuntimeProfile:
    return RuntimeProfile(vllm_executable=fake_vllm_executable, env={"HF_HOME": "/tmp/hf"})


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def wait_healthy(port: int, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient() as client:
        while time.monotonic() < deadline:
            try:
                if (await client.get(f"http://127.0.0.1:{port}/health")).status_code == 200:
                    return
            except httpx.TransportError:
                pass
            await asyncio.sleep(0.05)
    raise AssertionError(f"fake vllm on port {port} never became healthy")


async def wait_for(predicate: Callable[[], bool], timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.05)


@pytest.fixture
async def backend(tmp_path: Path) -> AsyncIterator[SubprocessBackend]:
    backend = SubprocessBackend(tmp_path / "instances", log_retention_runs=3)
    yield backend
    # Never leak processes, whatever the test did.
    for proc in psutil.process_iter():
        try:
            env = proc.environ()
        except psutil.Error:
            continue
        log_root = str(tmp_path)
        if env.get("EC_LAUNCH_TOKEN") and proc.cwd().startswith(log_root):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.kill()


@pytest.fixture
def launch(backend: SubprocessBackend, profile: RuntimeProfile) -> Launcher:
    async def _launch(
        *extra_args: str,
        instance_id: str = "inst-1",
        run_no: int = 1,
        healthy: bool = True,
    ) -> tuple[RuntimeHandle, int]:
        port = free_port()
        argv = build_vllm_argv(
            str(profile.vllm_executable),
            model="test/model",
            host="127.0.0.1",
            port=port,
            gpu_memory_utilization=0.3,
            tensor_parallel_size=1,
            extra_args=list(extra_args),
        )
        env = build_env(profile, visibility_env={"CUDA_VISIBLE_DEVICES": "0"})
        handle = await backend.start(
            LaunchSpec(instance_id=instance_id, run_no=run_no, argv=argv, env=env)
        )
        if healthy:
            await wait_healthy(port)
        return handle, port

    return _launch


def pids_alive(pids: Sequence[int]) -> list[int]:
    alive = []
    for pid in pids:
        try:
            if psutil.Process(pid).status() != psutil.STATUS_ZOMBIE:
                alive.append(pid)
        except psutil.NoSuchProcess:
            pass
    return alive
