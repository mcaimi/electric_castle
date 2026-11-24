"""Log size cap on a process that keeps writing."""

from __future__ import annotations

import asyncio
from pathlib import Path

from electric_castle.domain.runtime import LaunchSpec
from electric_castle.runtime.subprocess import SubprocessBackend

CHATTY = "i=0; while true; do i=$((i+1)); echo line-$i-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx; done"


async def test_trim_keeps_appending_without_holes(backend: SubprocessBackend) -> None:
    handle = await backend.start(
        LaunchSpec(instance_id="chatty", run_no=1, argv=["/bin/sh", "-c", CHATTY])
    )
    path = Path(handle.log_path)
    try:
        for _ in range(500):
            if path.stat().st_size >= 64 * 1024:
                break
            await asyncio.sleep(0.01)
        assert await backend.trim_logs("chatty", 1, max_bytes=16 * 1024)
        await asyncio.sleep(0.2)  # the child keeps writing to the truncated file

        data = path.read_bytes()
        assert b"\x00" not in data  # O_APPEND: no sparse hole where the old content was
        # The writer may get a few lines in between the truncation and the marker line.
        assert b"==> log truncated at" in data[:4096]
        assert data.rstrip().endswith(b"x")  # still being appended to
        rotated = path.with_name("run-1.log.1").read_bytes()
        assert len(rotated) >= 64 * 1024
        assert rotated.startswith(b"==> run 1 starting at")

        # Reading continues into the rotated part when the current log is short.
        lines = await backend.read_logs("chatty", 1, tail=10_000_000)
        assert lines[0].startswith("==> run 1 starting at")
        assert any(line.startswith("==> log truncated at") for line in lines)
        assert not await backend.trim_logs("chatty", 1, max_bytes=1024 * 1024 * 1024)
    finally:
        await backend.stop(handle, grace_s=1)


async def test_pruning_removes_rotated_parts(backend: SubprocessBackend) -> None:
    run_dir = backend.instances_dir / "old"
    run_dir.mkdir(parents=True)
    for run in (1, 2, 3):
        (run_dir / f"run-{run}.log").write_text("x")
        (run_dir / f"run-{run}.log.1").write_text("y")
    handle = await backend.start(
        LaunchSpec(instance_id="old", run_no=4, argv=["/bin/sh", "-c", "true"])
    )
    await backend.stop(handle, grace_s=1)
    names = sorted(p.name for p in run_dir.iterdir())
    assert names == ["run-2.log", "run-2.log.1", "run-3.log", "run-3.log.1", "run-4.log"]
