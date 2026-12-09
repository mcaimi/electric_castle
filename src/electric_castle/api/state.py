"""Typed application state hung off ``app.state.ec``."""

from __future__ import annotations

from dataclasses import dataclass

from prometheus_client import CollectorRegistry
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from electric_castle.agent.base import NodeAgent
from electric_castle.config import Settings
from electric_castle.controller.inventory import InventorySync
from electric_castle.controller.manager import InstanceManager
from electric_castle.controller.runtimes import RuntimeProber
from electric_castle.metrics.collector import MetricsCollector
from electric_castle.metrics.gpu_sampler import GpuSampler


@dataclass
class AppState:
    settings: Settings
    ready: bool = False
    engine: AsyncEngine | None = None
    sessionmaker: async_sessionmaker[AsyncSession] | None = None
    agent: NodeAgent | None = None
    manager: InstanceManager | None = None
    gpu_sampler: GpuSampler | None = None
    metrics_collector: MetricsCollector | None = None
    inventory_sync: InventorySync | None = None
    runtime_prober: RuntimeProber | None = None
    metrics_registry: CollectorRegistry | None = None
