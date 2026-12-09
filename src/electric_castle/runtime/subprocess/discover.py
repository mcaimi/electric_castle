"""Discover marked processes and rebuild RuntimeHandles after a manager restart."""

from __future__ import annotations

import asyncio
import os
from datetime import UTC, datetime
from pathlib import Path

import psutil

from electric_castle.domain.runtime import (
    MARKER_INSTANCE_ID,
    MARKER_LAUNCH_TOKEN,
    MARKER_RUN_NO,
    RuntimeHandle,
)


def marked_processes() -> list[tuple[psutil.Process, dict[str, str]]]:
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


class DiscoverMixin:
    name: str

    def log_path(self, instance_id: str, run_no: int) -> Path:
        raise NotImplementedError

    async def discover(self) -> list[RuntimeHandle]:
        return await asyncio.to_thread(self._discover)

    def _discover(self) -> list[RuntimeHandle]:
        groups: dict[str, list[tuple[psutil.Process, dict[str, str]]]] = {}
        for proc, env in marked_processes():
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
