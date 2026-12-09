"""Log prune, trim, and tail helpers for the subprocess backend."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path

_LOG_NAME_RE = re.compile(r"^run-(\d+)\.log(\.1)?$")
ROTATED_SUFFIX = ".1"


class LogsMixin:
    instances_dir: Path
    log_retention_runs: int

    def log_path(self, instance_id: str, run_no: int) -> Path:
        return self.instances_dir / instance_id / f"run-{run_no}.log"

    def _prune_logs(self, instance_id: str, keep_run: int) -> None:
        """Keep the logs (current and rotated part) of the newest ``log_retention_runs`` runs."""
        by_run: dict[int, list[Path]] = {}
        for path in (self.instances_dir / instance_id).iterdir():
            if m := _LOG_NAME_RE.match(path.name):
                by_run.setdefault(int(m.group(1)), []).append(path)
        old = sorted(r for r in by_run if r != keep_run)
        excess = len(by_run) - self.log_retention_runs
        for run_no in old[: max(excess, 0)]:
            for path in by_run[run_no]:
                path.unlink(missing_ok=True)

    async def trim_logs(self, instance_id: str, run_no: int, max_bytes: int) -> bool:
        return await asyncio.to_thread(
            self._trim_log, self.log_path(instance_id, run_no), max_bytes
        )

    @staticmethod
    def _trim_log(path: Path, max_bytes: int) -> bool:
        """Copy an oversized log to ``<log>.1`` and truncate it in place.

        The child keeps writing through its own descriptor, opened with ``O_APPEND``, so after the
        truncation its writes land at the new end of the file instead of leaving a hole. Lines
        written between the copy and the truncation are lost; that window is tiny.
        """
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            return False
        if size <= max_bytes:
            return False
        shutil.copyfile(path, path.with_name(path.name + ROTATED_SUFFIX))
        with path.open("r+b") as f:
            f.truncate(0)
        with path.open("ab") as f:
            stamp = datetime.now(UTC).isoformat()
            f.write(f"==> log truncated at {stamp}; earlier output in {path.name}.1\n".encode())
        return True

    async def read_logs(self, instance_id: str, run_no: int, tail: int) -> list[str]:
        return await asyncio.to_thread(self._read_logs, self.log_path(instance_id, run_no), tail)

    @staticmethod
    def _read_logs(path: Path, tail: int) -> list[str]:
        """Tail of the log, continuing into the rotated part when the current one is short."""
        lines = tail_lines(path, tail)
        if len(lines) < tail:
            rotated = path.with_name(path.name + ROTATED_SUFFIX)
            lines = tail_lines(rotated, tail - len(lines)) + lines
        return lines


def tail_lines(path: Path, count: int, block_size: int = 8192) -> list[str]:
    """Last ``count`` lines of a file without reading all of it."""
    if count <= 0:
        return []
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            end = f.tell()
            data = b""
            pos = end
            while pos > 0 and data.count(b"\n") <= count:
                read = min(block_size, pos)
                pos -= read
                f.seek(pos)
                data = f.read(read) + data
    except FileNotFoundError:
        return []
    lines = data.decode(errors="replace").splitlines()
    return lines[-count:]
