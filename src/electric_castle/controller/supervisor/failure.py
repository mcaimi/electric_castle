"""Failure, recovery, and adoption paths for the supervisor."""

from __future__ import annotations

import signal as signals
from datetime import timedelta
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from electric_castle.controller.restart import decide
from electric_castle.controller.supervisor.common import S, _SupervisorMixinBase
from electric_castle.controller.supervisor.schedule import _placement_from
from electric_castle.db.models import Instance
from electric_castle.db.repo import EventRepo, GpuRepo, ReservationRepo
from electric_castle.domain.runtime import ExitInfo, RuntimeHandle, RuntimeState
from electric_castle.domain.status import Event, InstanceStatus


def describe_exit(state: RuntimeState, exit_code: int | None, sig: int | None) -> str:
    if state.status == "missing":
        return "process disappeared"
    if state.status == "mismatch":
        return "process identity mismatch (PID reused)"
    if sig is not None:
        try:
            name = signals.Signals(sig).name
        except ValueError:
            name = str(sig)
        return f"process killed by signal {name}"
    if exit_code is not None:
        return f"process exited with code {exit_code}"
    return "process exited"


class _FailureMixin(_SupervisorMixinBase):
    async def _process_lost(
        self,
        expected: InstanceStatus,
        handle: RuntimeHandle,
        state: RuntimeState,
        *,
        during_downtime: bool = False,
    ) -> None:
        # Kill whatever is left of the tree (workers, escaped children) before deciding.
        info = await self._stop_and_drain(handle, 0)
        exit_code = state.exit_code if state.exit_code is not None else info.exit_code
        sig = state.signal if state.signal is not None else info.signal
        reason = describe_exit(state, exit_code, sig)
        if during_downtime:
            reason += " while the manager was down"
        await self._failure(
            expected,
            handle,
            reason=reason,
            end_reason="lost" if during_downtime else "exited",
            exit_code=exit_code,
            sig=sig,
            clean_exit=state.status == "exited" and exit_code == 0 and sig is None,
        )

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
        """The process is gone. Apply the restart policy: back off and retry, or give up."""
        self.m.release_gate(self.id)
        inst = await self._load()
        if inst is None:
            return
        _, policy = self._policies(inst)
        now = self.m.now()
        decision = decide(
            policy,
            clean_exit=clean_exit,
            streak=inst.restart_streak,
            streak_started_at=inst.streak_started_at,
            now=now,
            rng=self.m.rng,
        )
        details = {
            "run_no": handle.run_no if handle else None,
            "exit_code": exit_code,
            "signal": sig,
            "end_reason": end_reason,
            **(data or {}),
        }
        end = self._end_run(handle, end_reason, exit_code, sig, release=not decision.restart)

        if decision.restart:
            delay, note = decision.delay_s, decision.note
            storm, storm_started = self.m.note_automatic_restart()
            if storm and delay < self.m.config.storm_backoff_s:
                delay = self.m.config.storm_backoff_s
                note += f"; node-wide restart storm, delayed to {delay:g}s"

            async def back_off(row: Instance, session: AsyncSession) -> None:
                await end(row, session)
                row.restart_count += 1
                row.restart_streak = decision.streak
                row.streak_started_at = decision.streak_started_at
                row.backoff_until = now + timedelta(seconds=delay)
                if storm_started:
                    EventRepo(session).add(
                        now,
                        "node.restart_storm",
                        message="too many automatic restarts; delaying further restarts",
                        data={
                            "restarts": self.m.config.storm_restarts,
                            "window_s": self.m.config.storm_window_s,
                            "backoff_s": self.m.config.storm_backoff_s,
                        },
                    )

            await self._apply(
                expected,
                Event.RETRY_LATER,
                reason=f"{reason}; {note}",
                data={**details, "delay_s": round(delay, 3), "storm": storm},
                mutate=back_off,
            )
            return

        async def give_up(row: Instance, session: AsyncSession) -> None:
            await end(row, session)
            row.restart_streak = decision.streak
            row.streak_started_at = decision.streak_started_at

        note = "" if policy.policy == "never" else f"; {decision.note}"
        await self._apply(
            expected, Event.GIVE_UP, reason=f"{reason}{note}", data=details, mutate=give_up
        )
        self.m.capacity_changed()

    async def recover(self) -> None:
        """Called once before the loop starts: settle processes that died while we were down."""
        inst = await self._load()
        if inst is None or not inst.runtime_handle:
            return
        status = S(inst.status)
        if status not in (S.STARTING, S.RUNNING, S.UNHEALTHY):
            return
        handle = RuntimeHandle.model_validate(inst.runtime_handle)
        state = await self.m.agent.inspect(handle)
        if state.status != "running":
            await self._process_lost(status, handle, state, during_downtime=True)

    async def gpu_lost(self, missing: list[str]) -> None:
        inst = await self._load()
        if inst is None:
            return
        handle = RuntimeHandle.model_validate(inst.runtime_handle) if inst.runtime_handle else None
        info = ExitInfo(status="missing")
        if handle is not None:
            info = await self.m.agent.stop(handle, 0)
        await self._apply(
            S(inst.status),
            Event.GPU_LOST,
            reason=f"GPU(s) no longer present: {', '.join(missing)}",
            data={"gpus": missing},
            mutate=self._end_run(handle, "gpu_missing", info.exit_code, info.signal),
        )

    async def adopt(self, handle: RuntimeHandle) -> bool:
        """Take over a process launched for this instance whose launch was never recorded."""
        async with self.m.sessionmaker() as session:
            inst = await session.get(Instance, self.id)
            if inst is None or inst.port is None:
                return False
            reservations = await ReservationRepo(session).for_instance(self.id)
            index = {g.uuid: g.index for g in await GpuRepo(session).list_all()}
        if not reservations:
            return False
        placement = _placement_from(reservations, index)
        return await self._apply(
            S.SCHEDULED,
            Event.LAUNCHED,
            reason=None,
            data={"run_no": handle.run_no, "pid": handle.pid, "adopted": True},
            mutate=self._record_run(handle, placement, inst.port),
        )
