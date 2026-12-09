"""Shared types and helpers for the supervisor package."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from typing import TYPE_CHECKING, Any

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from electric_castle.db.models import Instance
from electric_castle.domain.runtime import ExitInfo, Placement, RuntimeHandle, RuntimeState
from electric_castle.domain.specs import HealthPolicy, RestartPolicy
from electric_castle.domain.status import Event, InstanceStatus

if TYPE_CHECKING:
    from electric_castle.controller.manager import InstanceManager

log = structlog.get_logger("electric_castle.controller.supervisor")

S = InstanceStatus
Mutation = Callable[[Instance, AsyncSession], Awaitable[None]]
GPU_RELEASE_POLL_S = 0.25


async def _reset_streak(row: Instance, _session: AsyncSession) -> None:
    row.restart_streak = 0
    row.streak_started_at = None
    row.backoff_until = None


class _SupervisorMixinBase:
    """Attribute and method declarations shared by supervisor mixins (for typing)."""

    m: InstanceManager
    id: str
    stop_grace_s: float | None
    _wake: asyncio.Event
    _start_requested: bool
    _restart_requested: bool
    _lost_gpus: list[str] | None
    _next_schedule_at: float
    _next_probe_at: float
    _probe_failures: int
    _next_log_check: float
    _task: asyncio.Task[None] | None
    deleted: bool

    def _transition(
        self,
        session: AsyncSession,
        inst: Instance,
        event: Event,
        *,
        reason: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        raise NotImplementedError

    async def _apply(
        self,
        expected: InstanceStatus,
        event: Event,
        *,
        reason: str | None = None,
        data: dict[str, Any] | None = None,
        mutate: Mutation | None = None,
    ) -> bool:
        raise NotImplementedError

    def _end_run(
        self,
        handle: RuntimeHandle | None,
        end_reason: str,
        exit_code: int | None = None,
        sig: int | None = None,
        *,
        release: bool = True,
    ) -> Mutation:
        raise NotImplementedError

    async def _load(self) -> Instance | None:
        raise NotImplementedError

    def _policies(self, inst: Instance) -> tuple[HealthPolicy, RestartPolicy]:
        raise NotImplementedError

    async def _stop_and_drain(self, handle: RuntimeHandle, grace_s: float) -> ExitInfo:
        raise NotImplementedError

    async def _wait_gpu_release(self, pids: Iterable[int]) -> bool:
        raise NotImplementedError

    async def _converge_stopped(self, inst: Instance, status: InstanceStatus) -> float:
        raise NotImplementedError

    async def _stop(self, inst: Instance, status: InstanceStatus, *, reason: str) -> None:
        raise NotImplementedError

    async def _finish_stop(self, inst: Instance) -> None:
        raise NotImplementedError

    async def _schedule(self) -> float:
        raise NotImplementedError

    async def _launch(self) -> float:
        raise NotImplementedError

    def _record_run(self, handle: RuntimeHandle, placement: Placement, port: int) -> Mutation:
        raise NotImplementedError

    async def _cap_log(self, handle: RuntimeHandle) -> None:
        raise NotImplementedError

    async def _check_starting(self, inst: Instance) -> float:
        raise NotImplementedError

    async def _check_running(self, inst: Instance) -> float:
        raise NotImplementedError

    async def _kill_unhealthy(self, inst: Instance) -> None:
        raise NotImplementedError

    async def _check_backoff(self, inst: Instance) -> float:
        raise NotImplementedError

    async def _process_lost(
        self,
        expected: InstanceStatus,
        handle: RuntimeHandle,
        state: RuntimeState,
        *,
        during_downtime: bool = False,
    ) -> None:
        raise NotImplementedError

    async def _failure(
        self,
        expected: InstanceStatus,
        handle: RuntimeHandle | None,
        *,
        reason: str,
        end_reason: str,
        exit_code: int | None,
        sig: int | None,
        clean_exit: bool = False,
        data: dict[str, Any] | None = None,
    ) -> None:
        raise NotImplementedError

    async def recover(self) -> None:
        raise NotImplementedError

    async def gpu_lost(self, missing: list[str]) -> None:
        raise NotImplementedError

    async def adopt(self, handle: RuntimeHandle) -> bool:
        raise NotImplementedError
