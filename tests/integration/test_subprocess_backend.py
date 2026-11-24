from __future__ import annotations

import os
import re
import signal
from pathlib import Path

import psutil
import pytest

from electric_castle.domain.runtime import LaunchSpec
from electric_castle.runtime.base import RuntimeLaunchError
from electric_castle.runtime.subprocess import SubprocessBackend

from .conftest import Launcher, pids_alive, wait_for


def worker_pid(log_path: str) -> int:
    m = re.search(r"worker pid=(\d+)", Path(log_path).read_text())
    assert m, "worker pid not logged yet"
    return int(m.group(1))


async def test_start_runs_in_own_session_with_markers(launch: Launcher) -> None:
    handle, _port = await launch()
    proc = psutil.Process(handle.pid)
    assert handle.pgid == handle.pid
    assert os.getsid(handle.pid) == handle.pid  # session leader, survives the manager
    env = proc.environ()
    assert env["EC_INSTANCE_ID"] == "inst-1"
    assert env["EC_LAUNCH_TOKEN"] == handle.launch_token
    assert env["EC_RUN_NO"] == "1"
    assert env["CUDA_VISIBLE_DEVICES"] == "0"
    assert env["HF_HOME"] == "/tmp/hf"
    assert "VIRTUAL_ENV" not in env
    assert handle.create_time is not None


async def test_inspect_and_graceful_stop(backend: SubprocessBackend, launch: Launcher) -> None:
    handle, _ = await launch()
    assert (await backend.inspect(handle)).status == "running"

    info = await backend.stop(handle, grace_s=10)
    assert info.status == "running"
    assert info.exit_code == 0
    assert not info.forced
    assert info.escaped_pids == []
    assert pids_alive([handle.pid]) == []

    lines = await backend.read_logs(handle.instance_id, handle.run_no, tail=50)
    assert lines[0].startswith("==> run 1 starting at")
    assert any("serving model=test/model" in line for line in lines)
    assert lines[-1].endswith("stopped")


async def test_stop_is_idempotent(backend: SubprocessBackend, launch: Launcher) -> None:
    handle, _ = await launch()
    await backend.stop(handle, grace_s=10)
    again = await backend.stop(handle, grace_s=10)
    assert again.status == "missing"


async def test_sigterm_ignored_escalates_to_sigkill(
    backend: SubprocessBackend, launch: Launcher
) -> None:
    handle, _ = await launch("--fake-ignore-sigterm")
    info = await backend.stop(handle, grace_s=0.5)
    assert info.forced
    assert info.signal == signal.SIGKILL
    assert pids_alive([handle.pid]) == []


async def test_stop_kills_worker_in_group(backend: SubprocessBackend, launch: Launcher) -> None:
    handle, _ = await launch("--fake-spawn-worker", "--fake-ignore-sigterm")
    worker = worker_pid(handle.log_path)
    usage = await backend.usage(handle)
    assert set(usage.pids) == {handle.pid, worker}
    assert usage.rss_bytes > 0

    info = await backend.stop(handle, grace_s=0.5)
    assert info.forced
    assert pids_alive([handle.pid, worker]) == []


async def test_escaped_worker_is_swept(backend: SubprocessBackend, launch: Launcher) -> None:
    handle, _ = await launch("--fake-spawn-worker", "--fake-worker-setsid")
    worker = worker_pid(handle.log_path)
    assert psutil.Process(worker).environ()["EC_LAUNCH_TOKEN"] == handle.launch_token

    info = await backend.stop(handle, grace_s=10)
    assert not info.forced
    assert info.escaped_pids == [worker]
    assert pids_alive([handle.pid, worker]) == []


async def test_crash_reports_exit_code(backend: SubprocessBackend, launch: Launcher) -> None:
    handle, _ = await launch("--fake-crash-after", "0.1", "--fake-exit-code", "7")
    await wait_for(lambda: pids_alive([handle.pid]) == [] or _exited(backend, handle))
    state = await backend.inspect(handle)
    assert state.status == "exited"
    assert state.exit_code == 7
    info = await backend.stop(handle, grace_s=1)
    assert info.status == "exited"
    assert info.exit_code == 7


def _exited(backend: SubprocessBackend, handle: object) -> bool:
    child = backend._children.get(handle.launch_token)  # type: ignore[attr-defined]
    return child is not None and child.poll() is not None


async def test_adoption_by_a_new_backend(
    backend: SubprocessBackend, launch: Launcher, tmp_path: Path
) -> None:
    """A restarted manager has no Popen objects; it must verify and control by identity."""
    handle, _ = await launch("--fake-spawn-worker")
    worker = worker_pid(handle.log_path)

    restarted = SubprocessBackend(tmp_path / "instances")
    assert (await restarted.inspect(handle)).status == "running"
    assert set((await restarted.usage(handle)).pids) == {handle.pid, worker}

    discovered = await restarted.discover()
    assert [(h.instance_id, h.run_no, h.pid, h.launch_token) for h in discovered] == [
        ("inst-1", 1, handle.pid, handle.launch_token)
    ]
    assert discovered[0].log_path == handle.log_path

    info = await restarted.stop(handle, grace_s=10)
    assert info.status == "running"
    assert info.exit_code is None  # not our child: the exit status is not observable
    await wait_for(lambda: pids_alive([handle.pid, worker]) == [])
    assert await restarted.discover() == []


async def test_pid_reuse_is_detected(backend: SubprocessBackend, launch: Launcher) -> None:
    handle, _ = await launch()
    restarted = SubprocessBackend(backend.instances_dir)

    # Same PID, different start time: the PID was recycled.
    older = handle.model_copy(update={"create_time": handle.create_time - 100})  # type: ignore[operator]
    assert (await restarted.inspect(older)).status == "mismatch"

    # Same PID and start time, but the process does not carry our launch token.
    foreign = handle.model_copy(update={"launch_token": "0" * 32})
    assert (await restarted.inspect(foreign)).status == "mismatch"
    info = await restarted.stop(foreign, grace_s=1)
    assert info.status == "mismatch"
    assert info.escaped_pids == []
    assert pids_alive([handle.pid]) == [handle.pid]  # the unrelated process was not touched

    assert (await backend.stop(handle, grace_s=10)).exit_code == 0


async def test_stale_handle_still_sweeps_marked_processes(
    backend: SubprocessBackend, launch: Launcher
) -> None:
    """If the leader record is stale, anything still carrying our token is ours and is killed."""
    handle, _ = await launch()
    stale = handle.model_copy(update={"create_time": handle.create_time - 100})  # type: ignore[operator]
    info = await SubprocessBackend(backend.instances_dir).stop(stale, grace_s=1)
    assert info.status == "mismatch"
    assert info.escaped_pids == [handle.pid]
    await wait_for(lambda: pids_alive([handle.pid]) == [])


async def test_missing_process(backend: SubprocessBackend, launch: Launcher) -> None:
    handle, _ = await launch()
    await backend.stop(handle, grace_s=10)
    restarted = SubprocessBackend(backend.instances_dir)
    assert (await restarted.inspect(handle)).status == "missing"
    assert (await restarted.usage(handle)).pids == []


async def test_launch_failure(backend: SubprocessBackend, tmp_path: Path) -> None:
    spec = LaunchSpec(instance_id="bad", run_no=1, argv=[str(tmp_path / "no-such-vllm"), "serve"])
    with pytest.raises(RuntimeLaunchError, match="no-such-vllm"):
        await backend.start(spec)
    assert "launch failed" in backend.log_path("bad", 1).read_text()


async def test_log_retention(backend: SubprocessBackend, launch: Launcher) -> None:
    for run in range(1, 6):
        handle, _ = await launch(run_no=run, healthy=False)
        await backend.stop(handle, grace_s=10)
    logs = sorted(p.name for p in (backend.instances_dir / "inst-1").iterdir())
    assert logs == ["run-3.log", "run-4.log", "run-5.log"]
