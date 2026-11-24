"""Runtime backend interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from electric_castle.domain.runtime import (
    ExitInfo,
    LaunchSpec,
    ProcessUsage,
    RuntimeHandle,
    RuntimeState,
)


class RuntimeLaunchError(Exception):
    """The process could not be started."""


class RuntimeBackend(ABC):
    name: str

    @abstractmethod
    async def start(self, spec: LaunchSpec) -> RuntimeHandle: ...

    @abstractmethod
    async def inspect(self, handle: RuntimeHandle) -> RuntimeState: ...

    @abstractmethod
    async def stop(self, handle: RuntimeHandle, grace_s: float) -> ExitInfo:
        """Terminate the whole process tree; idempotent."""

    @abstractmethod
    async def discover(self) -> list[RuntimeHandle]:
        """Find running process trees launched by this backend, including by earlier managers."""

    @abstractmethod
    async def usage(self, handle: RuntimeHandle) -> ProcessUsage: ...

    @abstractmethod
    async def trim_logs(self, instance_id: str, run_no: int, max_bytes: int) -> bool:
        """Cap a run's log size; return whether it was trimmed."""

    @abstractmethod
    async def read_logs(self, instance_id: str, run_no: int, tail: int) -> list[str]:
        """Last ``tail`` lines of a run's log; empty when the log no longer exists."""
