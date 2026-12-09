"""Instance management facade used by the API."""

from __future__ import annotations

import asyncio
import random
import time
import uuid
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

import structlog
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from electric_castle.agent.base import NodeAgent
from electric_castle.config import Settings
from electric_castle.controller.errors import Conflict, InvalidRequest, NotFound
from electric_castle.controller.gates import RestartStormTracker, StartupGate
from electric_castle.controller.ports import allocate_port
from electric_castle.controller.reconcile import Reconciler
from electric_castle.controller.scheduler import (
    DeviceCapacity,
    SchedulingConfig,
    Unschedulable,
    place,
)
from electric_castle.controller.supervisor import Supervisor
from electric_castle.db.mappers import gpu_to_device
from electric_castle.db.models import Instance
from electric_castle.db.repo import EventRepo, GpuRepo, InstanceRepo, ReservationRepo
from electric_castle.domain.gpu import GpuTelemetry
from electric_castle.domain.runtime import Placement
from electric_castle.domain.specs import (
    GpuRequest,
    HealthPolicy,
    InstanceSpec,
    InstanceSpecPatch,
    RestartPolicy,
    merge_health,
    merge_restart,
)
from electric_castle.domain.status import (
    TERMINAL,
    DesiredState,
    InstanceStatus,
)

log = structlog.get_logger(__name__)


@dataclass
class ManagerStats:
    """Counters exported as Prometheus metrics."""

    health_check_failures: int = 0
    unschedulable: int = 0
    launch_failures: int = 0
    automatic_restarts: int = 0
    log_trims: int = 0


@dataclass
class ManagerConfig:
    runtime_backend: str = "subprocess"
    port_range: tuple[int, int] = (8100, 8199)
    stop_grace_s: float = 30.0
    health: HealthPolicy = field(default_factory=HealthPolicy)
    restart: RestartPolicy = field(default_factory=RestartPolicy)
    gpu_release_timeout_s: float = 30.0
    orphan_policy: str = "kill"
    log_max_bytes: int = 100 * 1024 * 1024
    log_check_interval_s: float = 10.0
    max_concurrent_starts: int = 4
    storm_restarts: int = 20
    storm_window_s: float = 300.0
    storm_backoff_s: float = 300.0
    scheduling: SchedulingConfig = field(default_factory=SchedulingConfig)
    tick_s: float = 1.0
    idle_s: float = 30.0
    schedule_retry_s: float = 5.0
    delete_timeout_extra_s: float = 30.0

    @classmethod
    def from_settings(cls, settings: Settings) -> ManagerConfig:
        gpu = settings.gpu
        return cls(
            runtime_backend=settings.runtime.backend,
            port_range=(settings.ports.range_start, settings.ports.range_end),
            stop_grace_s=settings.runtime.stop_grace_s,
            health=settings.health,
            restart=settings.restart,
            gpu_release_timeout_s=settings.runtime.gpu_release_timeout_s,
            orphan_policy=settings.runtime.orphan_policy,
            log_max_bytes=settings.runtime.log_max_bytes,
            max_concurrent_starts=settings.supervision.max_concurrent_starts,
            storm_restarts=settings.supervision.storm_restarts,
            storm_window_s=settings.supervision.storm_window_s,
            storm_backoff_s=settings.supervision.storm_backoff_s,
            scheduling=SchedulingConfig(
                headroom_fraction=gpu.headroom_fraction,
                per_instance_overhead_mib=gpu.per_instance_overhead_mib,
                whole_gpu_utilization=gpu.whole_gpu_utilization,
                free_memory_margin_mib=gpu.free_memory_margin_mib,
            ),
        )


class InstanceManager:
    def __init__(
        self,
        *,
        sessionmaker: async_sessionmaker[AsyncSession],
        agent: NodeAgent,
        telemetry: Callable[[], GpuTelemetry],
        config: ManagerConfig,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        rng: random.Random | None = None,
    ) -> None:
        self.sessionmaker = sessionmaker
        self.agent = agent
        self.telemetry = telemetry
        self.config = config
        self.now = clock
        self.rng = rng or random.Random()
        self.scheduler_lock = asyncio.Lock()
        self.supervisors: dict[str, Supervisor] = {}
        self.stats = ManagerStats()
        self.gates = StartupGate(config.max_concurrent_starts)
        self.storm = RestartStormTracker(config.storm_restarts, config.storm_window_s)
        self.reconciler = Reconciler(
            sessionmaker=sessionmaker,
            agent=agent,
            config=config,
            supervisors=self.supervisors,
            clock=self.now,
        )

    @property
    def restart_storm(self) -> bool:
        return self.storm.active

    # -- lifecycle --------------------------------------------------------------------------

    async def start(self) -> None:
        """Reconcile the database with reality, then start one supervisor per instance."""
        async with self.sessionmaker() as session:
            ids = await InstanceRepo(session).ids()
        for instance_id in ids:
            self.supervisors[instance_id] = Supervisor(self, instance_id)
        await self.reconciler.fail_instances_on_missing_gpus()
        for supervisor in list(self.supervisors.values()):
            try:
                await supervisor.recover()
            except Exception:
                log.exception("recovery failed", instance_id=supervisor.id)
        await self.reconciler.handle_orphans()
        for supervisor in self.supervisors.values():
            supervisor.start()
        log.info("instance supervisors started", count=len(ids))

    async def inventory_changed(self) -> None:
        """The GPU inventory changed while running: fail instances whose GPUs are gone and let
        pending ones retry on new devices."""
        await self.reconciler.request_gpu_lost_for_missing()
        self.capacity_changed()

    # -- per-GPU startup gate -----------------------------------------------------------------

    def try_gate(
        self, instance_id: str, gpu_uuids: list[str], *, force: bool = False
    ) -> str | None:
        """Claim the startup gate on ``gpu_uuids``; return why not, or ``None`` when claimed.

        One instance may start per GPU, and at most ``max_concurrent_starts`` per node.
        """
        self.gates.max_concurrent_starts = self.config.max_concurrent_starts
        return self.gates.try_claim(instance_id, gpu_uuids, force=force)

    def note_automatic_restart(self) -> tuple[bool, bool]:
        """Record a restart decision; return ``(storm active, storm just started)``.

        A storm is ``storm_restarts`` automatic restarts on this node within ``storm_window_s``,
        typically a driver or host problem rather than a broken instance.
        """
        self.storm.storm_restarts = self.config.storm_restarts
        self.storm.storm_window_s = self.config.storm_window_s
        self.stats.automatic_restarts += 1
        return self.storm.note()

    def release_gate(self, instance_id: str) -> None:
        held = self.gates.release(instance_id)
        if held:
            for supervisor in self.supervisors.values():
                if supervisor.id != instance_id:
                    supervisor.wake()

    def policies(self, spec: InstanceSpec) -> tuple[HealthPolicy, RestartPolicy]:
        return (
            merge_health(self.config.health, spec.health),
            merge_restart(self.config.restart, spec.restart),
        )

    async def shutdown(self) -> None:
        """Stop supervising. Instances keep running and are picked up by the next manager."""
        supervisors = list(self.supervisors.values())
        self.supervisors.clear()
        await asyncio.gather(*(s.close() for s in supervisors))

    def _spawn(self, instance_id: str) -> Supervisor:
        supervisor = Supervisor(self, instance_id)
        self.supervisors[instance_id] = supervisor
        supervisor.start()
        return supervisor

    def capacity_changed(self) -> None:
        """GPU capacity was released: let pending instances retry now."""
        for supervisor in self.supervisors.values():
            supervisor.retry_scheduling()

    # -- queries ----------------------------------------------------------------------------

    async def resolve(self, session: AsyncSession, ref: str) -> Instance:
        inst = await InstanceRepo(session).resolve(ref)
        if inst is None:
            raise NotFound(f"instance {ref!r} not found", code="instance_not_found")
        return inst

    async def capacities(self, session: AsyncSession) -> list[DeviceCapacity]:
        gpus = await GpuRepo(session).list_all(node_id=self.agent.node_id)
        reserved: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
        for r in await ReservationRepo(session).all_with_instances():
            agg = reserved[r.gpu_uuid]
            agg[0] += r.memory_fraction
            agg[1] += 1
            agg[2] = max(agg[2], float(r.exclusive))
        telemetry = self.telemetry()
        result = []
        for g in gpus:
            sample = telemetry.sample_for(g.uuid)
            agg = reserved[g.uuid]
            result.append(
                DeviceCapacity(
                    device=gpu_to_device(g),
                    present=g.present,
                    reserved_fraction=agg[0],
                    exclusive=bool(agg[2]),
                    instance_count=int(agg[1]),
                    observed_free_bytes=(
                        sample.memory_total_bytes - sample.memory_used_bytes if sample else None
                    ),
                )
            )
        return result

    async def allocate_port(self, session: AsyncSession, current: int | None) -> int:
        if current is not None and await self.agent.check_port_free(current):
            return current
        lo, hi = self.config.port_range
        used = await InstanceRepo(session).used_ports()
        return await allocate_port(lo, hi, used, self.agent.check_port_free)

    async def plan(self, request: GpuRequest) -> Placement | Unschedulable:
        async with self.scheduler_lock, self.sessionmaker() as session:
            return place(request, await self.capacities(session), self.config.scheduling)

    # -- commands ---------------------------------------------------------------------------

    def _check_profile(self, spec: InstanceSpec) -> None:
        if not self.agent.has_profile(spec.runtime_profile):
            raise InvalidRequest(
                f"unknown runtime profile {spec.runtime_profile!r}",
                code="unknown_profile",
                details={"runtime_profile": spec.runtime_profile},
            )

    async def create(self, spec: InstanceSpec, *, start: bool) -> Instance:
        self._check_profile(spec)
        async with self.sessionmaker.begin() as session:
            if await InstanceRepo(session).get_by_name(spec.name) is not None:
                raise Conflict(f"instance name {spec.name!r} is taken", code="name_taken")
            now = self.now()
            status = InstanceStatus.PENDING if start else InstanceStatus.STOPPED
            inst = Instance(
                id=str(uuid.uuid4()),
                name=spec.name,
                node_id=self.agent.node_id,
                spec=spec.model_dump(mode="json"),
                generation=1,
                desired_state=DesiredState.RUNNING if start else DesiredState.STOPPED,
                status=status,
                runtime_backend=self.config.runtime_backend,
                run_count=0,
                created_at=now,
                updated_at=now,
            )
            session.add(inst)
            EventRepo(session).add(
                now,
                "instance.created",
                instance_id=inst.id,
                to_status=status,
                data={"spec": inst.spec},
            )
        self._spawn(inst.id)
        log.info("instance created", instance_id=inst.id, name=inst.name)
        return inst

    async def update(self, ref: str, patch: InstanceSpecPatch) -> Instance:
        async with self.sessionmaker.begin() as session:
            inst = await self.resolve(session, ref)
            current = InstanceSpec.model_validate(inst.spec)
            try:
                updated = patch.apply(current)
            except ValidationError as exc:
                raise InvalidRequest(
                    "invalid instance spec",
                    code="validation_error",
                    details={"errors": exc.errors(include_url=False, include_context=False)},
                ) from exc
            if updated == current:
                return inst
            self._check_profile(updated)
            repo = InstanceRepo(session)
            if updated.name != inst.name and await repo.get_by_name(updated.name) is not None:
                raise Conflict(f"instance name {updated.name!r} is taken", code="name_taken")
            now = self.now()
            changed = sorted(
                k for k in InstanceSpec.model_fields if getattr(updated, k) != getattr(current, k)
            )
            inst.spec = updated.model_dump(mode="json")
            inst.name = updated.name
            inst.generation += 1
            inst.updated_at = now
            EventRepo(session).add(
                now,
                "instance.updated",
                instance_id=inst.id,
                data={"generation": inst.generation, "changed": changed},
            )
            needs_restart = inst.desired_state == DesiredState.RUNNING and inst.status in (
                InstanceStatus.SCHEDULED,
                InstanceStatus.STARTING,
                InstanceStatus.RUNNING,
                InstanceStatus.UNHEALTHY,
                InstanceStatus.BACKOFF,
            )
        if needs_restart:
            self._supervisor(inst.id).request_restart()
        return inst

    def _supervisor(self, instance_id: str) -> Supervisor:
        supervisor = self.supervisors.get(instance_id)
        if supervisor is None:
            supervisor = self._spawn(instance_id)
        return supervisor

    async def _set_desired(self, ref: str, desired: DesiredState, event: str) -> Instance:
        async with self.sessionmaker.begin() as session:
            inst = await self.resolve(session, ref)
            if inst.desired_state != desired:
                inst.desired_state = desired
                inst.updated_at = self.now()
            EventRepo(session).add(self.now(), event, instance_id=inst.id)
        return inst

    async def request_start(self, ref: str) -> Instance:
        inst = await self._set_desired(ref, DesiredState.RUNNING, "instance.start_requested")
        self._supervisor(inst.id).request_start()
        return inst

    async def request_stop(self, ref: str, grace_s: float | None = None) -> Instance:
        inst = await self._set_desired(ref, DesiredState.STOPPED, "instance.stop_requested")
        supervisor = self._supervisor(inst.id)
        supervisor.stop_grace_s = grace_s
        supervisor.wake()
        return inst

    async def request_restart(self, ref: str) -> Instance:
        inst = await self._set_desired(ref, DesiredState.RUNNING, "instance.restart_requested")
        self._supervisor(inst.id).request_restart()
        return inst

    async def wait_for(
        self, instance_id: str, statuses: frozenset[InstanceStatus], timeout_s: float
    ) -> InstanceStatus | None:
        deadline = time.monotonic() + timeout_s
        while True:
            async with self.sessionmaker() as session:
                inst = await session.get(Instance, instance_id)
            if inst is None:
                return None
            if inst.status in statuses:
                return InstanceStatus(inst.status)
            if time.monotonic() >= deadline:
                raise TimeoutError(instance_id)
            await asyncio.sleep(0.05)

    async def delete(self, ref: str, *, force: bool = False) -> None:
        async with self.sessionmaker() as session:
            inst = await self.resolve(session, ref)
        grace = 0.0 if force else self.config.stop_grace_s
        await self.request_stop(inst.id, grace)
        try:
            await self.wait_for(
                inst.id, TERMINAL, timeout_s=grace + self.config.delete_timeout_extra_s
            )
        except TimeoutError:
            raise Conflict(
                "instance did not stop in time; retry, or delete with force=true",
                code="stop_timeout",
            ) from None
        supervisor = self.supervisors.pop(inst.id, None)
        if supervisor is not None:
            await supervisor.close()
        async with self.sessionmaker.begin() as session:
            row = await session.get(Instance, inst.id)
            if row is not None:
                await session.delete(row)
            EventRepo(session).add(
                self.now(), "instance.deleted", instance_id=inst.id, data={"name": inst.name}
            )
        log.info("instance deleted", instance_id=inst.id, name=inst.name)
