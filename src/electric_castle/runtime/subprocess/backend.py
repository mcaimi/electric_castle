"""Subprocess runtime backend: start, inspect, and usage."""

from __future__ import annotations

import asyncio
import secrets
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import psutil
import structlog

from electric_castle.domain.runtime import (
    MARKER_INSTANCE_ID,
    MARKER_LAUNCH_TOKEN,
    MARKER_RUN_NO,
    LaunchSpec,
    ProcessUsage,
    RuntimeHandle,
    RuntimeState,
)
from electric_castle.runtime import identity
from electric_castle.runtime.base import RuntimeBackend, RuntimeLaunchError
from electric_castle.runtime.subprocess.discover import DiscoverMixin
from electric_castle.runtime.subprocess.logs import LogsMixin
from electric_castle.runtime.subprocess.stop import StopMixin

log = structlog.get_logger(__name__)


class SubprocessBackend(StopMixin, LogsMixin, DiscoverMixin, RuntimeBackend):
    """Run instances as local child processes, each in its own session and process group.

    Processes outlive the manager. A restarted manager finds them again through the identity
    markers in their environment and verifies them with :mod:`electric_castle.runtime.identity`.
    """

    name = "subprocess"

    def __init__(self, instances_dir: Path, log_retention_runs: int = 5) -> None:
        self.instances_dir = instances_dir
        self.log_retention_runs = log_retention_runs
        # Children started by this manager, keyed by launch token, so they can be reaped.
        self._children: dict[str, subprocess.Popen[bytes]] = {}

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

    # -- usage ------------------------------------------------------------------------------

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
