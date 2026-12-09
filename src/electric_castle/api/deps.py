"""FastAPI dependencies."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated, cast

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from electric_castle.agent.base import NodeAgent
from electric_castle.api.state import AppState
from electric_castle.config import Settings
from electric_castle.controller.inventory import InventorySync
from electric_castle.controller.manager import InstanceManager
from electric_castle.controller.runtimes import RuntimeProber
from electric_castle.domain.gpu import GpuTelemetry
from electric_castle.metrics.collector import MetricsCollector
from electric_castle.metrics.gpu_sampler import GpuSampler


def get_app_state(request: Request) -> AppState:
    return cast(AppState, request.app.state.ec)


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    factory = get_app_state(request).sessionmaker
    assert factory is not None
    async with factory() as session:
        yield session


def get_telemetry(request: Request) -> GpuTelemetry:
    sampler = get_app_state(request).gpu_sampler
    assert sampler is not None
    return sampler.telemetry


def get_manager(request: Request) -> InstanceManager:
    manager = get_app_state(request).manager
    assert manager is not None
    return manager


def get_agent(request: Request) -> NodeAgent:
    agent = get_app_state(request).agent
    assert agent is not None
    return agent


def get_settings(request: Request) -> Settings:
    return get_app_state(request).settings


def get_collector(request: Request) -> MetricsCollector:
    collector = get_app_state(request).metrics_collector
    assert collector is not None
    return collector


def get_inventory_sync(request: Request) -> InventorySync:
    sync = get_app_state(request).inventory_sync
    assert sync is not None
    return sync


def get_prober(request: Request) -> RuntimeProber:
    prober = get_app_state(request).runtime_prober
    assert prober is not None
    return prober


def get_sampler(request: Request) -> GpuSampler:
    sampler = get_app_state(request).gpu_sampler
    assert sampler is not None
    return sampler


AppStateDep = Annotated[AppState, Depends(get_app_state)]
SessionDep = Annotated[AsyncSession, Depends(get_session)]
TelemetryDep = Annotated[GpuTelemetry, Depends(get_telemetry)]
ManagerDep = Annotated[InstanceManager, Depends(get_manager)]
AgentDep = Annotated[NodeAgent, Depends(get_agent)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
CollectorDep = Annotated[MetricsCollector, Depends(get_collector)]
InventorySyncDep = Annotated[InventorySync, Depends(get_inventory_sync)]
ProberDep = Annotated[RuntimeProber, Depends(get_prober)]
SamplerDep = Annotated[GpuSampler, Depends(get_sampler)]
