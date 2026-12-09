"""FastAPI dependencies."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from electric_castle.controller.manager import InstanceManager
from electric_castle.domain.gpu import GpuTelemetry
from electric_castle.metrics.gpu_sampler import GpuSampler


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    factory: async_sessionmaker[AsyncSession] = request.app.state.sessionmaker
    async with factory() as session:
        yield session


def get_telemetry(request: Request) -> GpuTelemetry:
    sampler: GpuSampler = request.app.state.gpu_sampler
    return sampler.telemetry


def get_manager(request: Request) -> InstanceManager:
    manager: InstanceManager = request.app.state.manager
    return manager


SessionDep = Annotated[AsyncSession, Depends(get_session)]
TelemetryDep = Annotated[GpuTelemetry, Depends(get_telemetry)]
ManagerDep = Annotated[InstanceManager, Depends(get_manager)]
