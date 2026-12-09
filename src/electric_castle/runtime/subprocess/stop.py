"""Stop a process group: SIGTERM, grace, SIGKILL, and sweep escaped markers."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import subprocess
import time

import psutil
import structlog

from electric_castle.domain.runtime import MARKER_LAUNCH_TOKEN, ExitInfo, RuntimeHandle, RuntimeState
from electric_castle.runtime.subprocess.discover import marked_processes

log = structlog.get_logger(__name__)

POLL_INTERVAL_S = 0.05
KILL_WAIT_S = 5.0


def _reap_child(child: subprocess.Popen[bytes]) -> int | None:
    try:
        return child.wait(timeout=KILL_WAIT_S)
    except subprocess.TimeoutExpired:
        return None


class StopMixin:
    _children: dict[str, subprocess.Popen[bytes]]

    async def inspect(self, handle: RuntimeHandle) -> RuntimeState:
        raise NotImplementedError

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
            p for p, env in marked_processes() if env[MARKER_LAUNCH_TOKEN] == handle.launch_token
        ]
        for proc in victims:
            with contextlib.suppress(psutil.Error):
                proc.kill()
        psutil.wait_procs(victims, timeout=KILL_WAIT_S)
        return sorted(p.pid for p in victims)
