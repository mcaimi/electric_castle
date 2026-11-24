"""Run instances as local child processes, each in its own session and process group.

Processes outlive the manager. A restarted manager finds them again through the identity
markers in their environment and verifies them with :mod:`electric_castle.runtime.identity`.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import secrets
import shutil
import signal
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import psutil
import structlog

from electric_castle.domain.runtime import (
    MARKER_INSTANCE_ID,
    MARKER_LAUNCH_TOKEN,
    MARKER_RUN_NO,
    ExitInfo,
    LaunchSpec,
    ProcessUsage,
    RuntimeHandle,
    RuntimeState,
)
from electric_castle.runtime import identity
from electric_castle.runtime.base import RuntimeBackend, RuntimeLaunchError

log = structlog.get_logger(__name__)

POLL_INTERVAL_S = 0.05
KILL_WAIT_S = 5.0
_LOG_NAME_RE = re.compile(r"^run-(\d+)\.log(\.1)?$")
ROTATED_SUFFIX = ".1"


class SubprocessBackend(RuntimeBackend):
    name = "subprocess"

    def __init__(self, instances_dir: Path, log_retention_runs: int = 5) -> None:
        self.instances_dir = instances_dir
        self.log_retention_runs = log_retention_runs
        # Children started by this manager, keyed by launch token, so they can be reaped.
        self._children: dict[str, subprocess.Popen[bytes]] = {}

    def log_path(self, instance_id: str, run_no: int) -> Path:
        return self.instances_dir / instance_id / f"run-{run_no}.log"

    # -- start ------------------------------------------------------------------------------

    async def start(self, spec: LaunchSpec) -> RuntimeHandle:
        return await asyncio.to_thread(self._start, spec)

    def _start(self, spec: LaunchSpec) -> RuntimeHandle:
        log_path = self.log_path(spec.instance_id, spec.run_no)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        token = secrets.token_hex(16)
        env = {
            **spec.env,
            MARKER_INSTANCE_ID: spec.instance_id,
            MARKER_LAUNCH_TOKEN: token,
            MARKER_RUN_NO: str(spec.run_no),
        }
        started_at = datetime.now(UTC)
        with log_path.open("ab", buffering=0) as logfile:
            logfile.write(f"==> run {spec.run_no} starting at {started_at.isoformat()}\n".encode())
            try:
                proc = subprocess.Popen(
                    spec.argv,
                    stdin=subprocess.DEVNULL,
                    # A file, not a pipe: the child must never block on, or get SIGPIPE from,
                    # a manager that went away.
                    stdout=logfile,
                    stderr=subprocess.STDOUT,
                    env=env,
                    cwd=log_path.parent,
                    start_new_session=True,
                    close_fds=True,
                )
            except OSError as exc:
                logfile.write(f"==> launch failed: {exc}\n".encode())
                raise RuntimeLaunchError(f"cannot start {spec.argv[0]!r}: {exc}") from exc

        self._children[token] = proc
        try:
            create_time: float | None = psutil.Process(proc.pid).create_time()
        except psutil.Error:
            create_time = None  # already gone; inspect() reports the exit via the Popen object
        self._prune_logs(spec.instance_id, keep_run=spec.run_no)
        log.info("process started", instance_id=spec.instance_id, run=spec.run_no, pid=proc.pid)
        return RuntimeHandle(
            backend=self.name,
            instance_id=spec.instance_id,
            run_no=spec.run_no,
            pid=proc.pid,
            pgid=proc.pid,
            create_time=create_time,
            launch_token=token,
            log_path=str(log_path),
            argv=list(spec.argv),
            started_at=started_at,
        )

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

    # -- inspect ----------------------------------------------------------------------------

    async def inspect(self, handle: RuntimeHandle) -> RuntimeState:
        return await asyncio.to_thread(self._inspect, handle)

    def _inspect(self, handle: RuntimeHandle) -> RuntimeState:
        child = self._children.get(handle.launch_token)
        if child is not None:
            returncode = child.poll()
            if returncode is not None:
                return RuntimeState.from_returncode(returncode)
            return RuntimeState(status="running")

        match identity.verify(handle):
            case identity.Identity.MATCH:
                return RuntimeState(status="running")
            case identity.Identity.ZOMBIE:
                return RuntimeState(status="exited")  # not our child: exit code unknowable
            case identity.Identity.MISSING:
                return RuntimeState(status="missing")
            case identity.Identity.MISMATCH:
                return RuntimeState(status="mismatch")

    # -- stop -------------------------------------------------------------------------------

    async def stop(self, handle: RuntimeHandle, grace_s: float) -> ExitInfo:
        state = await self.inspect(handle)
        forced = False

        # A missing or reused leader PID means the group ID may be reused as well, so the group
        # is only signalled when the leader is verified or was reaped by us.
        group_is_ours = state.status == "running" or (
            state.status == "exited" and handle.launch_token in self._children
        )
        if group_is_ours and self._group_alive(handle):
            self._signal_group(handle, signal.SIGTERM)
            if not await self._wait_group_gone(handle, grace_s):
                forced = True
                log.warning("grace period expired; killing", instance_id=handle.instance_id)
                self._signal_group(handle, signal.SIGKILL)
                await self._wait_group_gone(handle, KILL_WAIT_S)

        escaped = await asyncio.to_thread(self._sweep_marked, handle)
        if escaped:
            log.warning("killed escaped processes", instance_id=handle.instance_id, pids=escaped)

        child = self._children.pop(handle.launch_token, None)
        final = state
        if child is not None:
            # Some kernels (macOS) report a group whose only member is an unreaped zombie as
            # gone, so collect the exit status explicitly.
            returncode = await asyncio.to_thread(_reap_child, child)
            if returncode is not None:
                final = RuntimeState.from_returncode(returncode)
        return ExitInfo(
            status=state.status,
            exit_code=final.exit_code,
            signal=final.signal,
            forced=forced,
            escaped_pids=escaped,
        )

    def _reap(self, handle: RuntimeHandle) -> None:
        child = self._children.get(handle.launch_token)
        if child is not None:
            child.poll()

    def _group_alive(self, handle: RuntimeHandle) -> bool:
        self._reap(handle)
        try:
            os.killpg(handle.pgid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return False  # the group ID now belongs to another user's processes
        return True

    def _signal_group(self, handle: RuntimeHandle, sig: signal.Signals) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(handle.pgid, sig)

    async def _wait_group_gone(self, handle: RuntimeHandle, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while True:
            if not self._group_alive(handle):
                return True
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(POLL_INTERVAL_S)

    def _sweep_marked(self, handle: RuntimeHandle) -> list[int]:
        """SIGKILL processes carrying this launch's token that left the process group."""
        victims = [
            p for p, env in _marked_processes() if env[MARKER_LAUNCH_TOKEN] == handle.launch_token
        ]
        for proc in victims:
            with contextlib.suppress(psutil.Error):
                proc.kill()
        psutil.wait_procs(victims, timeout=KILL_WAIT_S)
        return sorted(p.pid for p in victims)

    # -- discover ---------------------------------------------------------------------------

    async def discover(self) -> list[RuntimeHandle]:
        return await asyncio.to_thread(self._discover)

    def _discover(self) -> list[RuntimeHandle]:
        groups: dict[str, list[tuple[psutil.Process, dict[str, str]]]] = {}
        for proc, env in _marked_processes():
            groups.setdefault(env[MARKER_LAUNCH_TOKEN], []).append((proc, env))

        handles = []
        for token, members in groups.items():
            try:
                # The leader is the oldest marked process that leads its own process group.
                ranked = sorted(
                    members, key=lambda m: (os.getpgid(m[0].pid) != m[0].pid, m[0].create_time())
                )
                leader, env = ranked[0]
                instance_id = env[MARKER_INSTANCE_ID]
                run_no = int(env.get(MARKER_RUN_NO, "0"))
                create_time = leader.create_time()
                handles.append(
                    RuntimeHandle(
                        backend=self.name,
                        instance_id=instance_id,
                        run_no=run_no,
                        pid=leader.pid,
                        pgid=os.getpgid(leader.pid),
                        create_time=create_time,
                        launch_token=token,
                        log_path=str(self.log_path(instance_id, run_no)),
                        argv=leader.cmdline(),
                        started_at=datetime.fromtimestamp(create_time, UTC),
                    )
                )
            except (psutil.Error, ProcessLookupError, ValueError):
                continue
        return sorted(handles, key=lambda h: (h.instance_id, h.run_no))

    # -- usage and logs ---------------------------------------------------------------------

    async def usage(self, handle: RuntimeHandle) -> ProcessUsage:
        return await asyncio.to_thread(self._usage, handle)

    def _usage(self, handle: RuntimeHandle) -> ProcessUsage:
        pids: list[int] = []
        rss = 0
        cpu = 0.0
        if identity.verify(handle) is not identity.Identity.MATCH:
            return ProcessUsage(pids=pids, rss_bytes=rss, cpu_seconds=cpu)
        try:
            leader = psutil.Process(handle.pid)
            procs = [leader, *leader.children(recursive=True)]
        except psutil.Error:
            return ProcessUsage(pids=pids, rss_bytes=rss, cpu_seconds=cpu)
        for proc in procs:
            try:
                with proc.oneshot():
                    rss += proc.memory_info().rss
                    times = proc.cpu_times()
                    cpu += times.user + times.system
                pids.append(proc.pid)
            except psutil.Error:
                continue
        return ProcessUsage(pids=sorted(pids), rss_bytes=rss, cpu_seconds=round(cpu, 3))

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


def _reap_child(child: subprocess.Popen[bytes]) -> int | None:
    try:
        return child.wait(timeout=KILL_WAIT_S)
    except subprocess.TimeoutExpired:
        return None


def _marked_processes() -> list[tuple[psutil.Process, dict[str, str]]]:
    me = os.getpid()
    found = []
    for proc in psutil.process_iter():
        if proc.pid == me:
            continue
        try:
            env = proc.environ()
        except psutil.Error:
            continue
        if env.get(MARKER_LAUNCH_TOKEN) and env.get(MARKER_INSTANCE_ID):
            found.append((proc, env))
    return found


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
