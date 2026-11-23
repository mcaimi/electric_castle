"""FastAPI application factory."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import UTC, datetime

import structlog
from fastapi import FastAPI
from fastapi.routing import APIRoute

from electric_castle import __version__
from electric_castle.agent.local import LocalNodeAgent
from electric_castle.api.errors import ErrorResponse, install_error_handlers
from electric_castle.api.routers import gpus, system
from electric_castle.config import Settings, load_settings
from electric_castle.db import migrate
from electric_castle.db.engine import create_engine, create_session_factory
from electric_castle.db.repo import NodeRepo
from electric_castle.gpu.factory import create_provider
from electric_castle.metrics.gpu_sampler import GpuSampler

API_PREFIX = "/api/v1"

OPENAPI_TAGS = [
    {"name": "system", "description": "Manager liveness and readiness."},
    {"name": "gpus", "description": "GPU inventory and live telemetry."},
]

log = structlog.get_logger(__name__)


def operation_id(route: APIRoute) -> str:
    """Stable OpenAPI operationId: ``<tag>_<handler name>``."""
    tag = str(route.tags[0]) if route.tags else "default"
    return f"{tag.replace('-', '_')}_{route.name}"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings

    async with AsyncExitStack() as stack:
        if settings.database.auto_migrate:
            await asyncio.to_thread(migrate.upgrade, settings.database_url)

        engine = create_engine(settings.database_url)
        stack.push_async_callback(engine.dispose)
        sessionmaker = create_session_factory(engine)
        app.state.engine = engine
        app.state.sessionmaker = sessionmaker

        provider = await asyncio.to_thread(create_provider, settings.gpu)
        stack.callback(provider.shutdown)
        agent = LocalNodeAgent(settings.node_name, provider)
        app.state.agent = agent

        inventory = await agent.inventory()
        async with sessionmaker.begin() as session:
            synced = await NodeRepo(session).sync_inventory(inventory, datetime.now(UTC))
        log.info(
            "gpu inventory synced",
            node=inventory.node_id,
            vendor=inventory.gpu_vendor,
            gpus=len(inventory.gpus),
            added=synced.added,
            missing=synced.missing,
            returned=synced.returned,
        )
        if synced.missing:
            log.warning("previously known gpus not detected", gpus=synced.missing)

        sampler = GpuSampler(agent, settings.gpu.sample_interval_s)
        app.state.gpu_sampler = sampler
        await sampler.sample_once()
        sampler.start()
        stack.push_async_callback(sampler.stop)

        app.state.ready = True
        log.info("manager started", version=__version__, data_dir=str(settings.data_dir))
        try:
            yield
        finally:
            app.state.ready = False
            log.info("manager stopping")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    openapi = settings.server.openapi_enabled

    app = FastAPI(
        title="electric_castle",
        summary="Manager for vLLM instances on shared GPUs.",
        version=__version__,
        lifespan=lifespan,
        openapi_url=f"{API_PREFIX}/openapi.json" if openapi else None,
        docs_url=f"{API_PREFIX}/docs" if openapi else None,
        redoc_url=f"{API_PREFIX}/redoc" if openapi else None,
        openapi_tags=OPENAPI_TAGS,
        generate_unique_id_function=operation_id,
        responses={"default": {"model": ErrorResponse, "description": "Error"}},
    )
    app.state.settings = settings
    app.state.ready = False
    app.state.engine = None

    install_error_handlers(app)
    app.include_router(system.router)
    app.include_router(gpus.router, prefix=API_PREFIX)
    return app
