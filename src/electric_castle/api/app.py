"""FastAPI application factory."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import structlog
from fastapi import Depends, FastAPI
from fastapi.openapi.docs import get_redoc_html, get_swagger_ui_html
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from fastapi.routing import APIRoute
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from electric_castle import __version__
from electric_castle.agent.local import LocalNodeAgent
from electric_castle.api.auth import require_read
from electric_castle.api.errors import ErrorResponse, install_error_handlers
from electric_castle.api.routers import (
    apikeys,
    events,
    gpus,
    instances,
    metrics,
    nodes,
    runtimes,
    system,
)
from electric_castle.config import Settings, load_settings
from electric_castle.controller.housekeeping import Housekeeper
from electric_castle.controller.inventory import InventorySync
from electric_castle.controller.manager import InstanceManager, ManagerConfig
from electric_castle.db import migrate
from electric_castle.db.engine import create_engine, create_session_factory
from electric_castle.db.repo import ApiKeyRepo
from electric_castle.gpu.factory import create_provider
from electric_castle.metrics.collector import MetricsCollector
from electric_castle.metrics.gpu_sampler import GpuSampler
from electric_castle.metrics.prometheus import build_registry
from electric_castle.runtime.factory import create_backend
from electric_castle.runtime.profiles import probe_profile

API_PREFIX = "/api/v1"

OPENAPI_TAGS = [
    {"name": "system", "description": "Manager liveness and readiness."},
    {"name": "instances", "description": "vLLM instance lifecycle."},
    {"name": "scheduling", "description": "Placement dry runs."},
    {"name": "gpus", "description": "GPU inventory, reservations and live telemetry."},
    {"name": "nodes", "description": "Nodes and their vLLM runtime profiles."},
    {"name": "runtimes", "description": "vLLM runtime profiles and their cached models."},
    {"name": "events", "description": "Audit log of lifecycle changes."},
    {"name": "metrics", "description": "Resource summary and Prometheus discovery."},
    {"name": "api-keys", "description": "API key management (admin)."},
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
        agent = LocalNodeAgent(
            settings.node_name, provider, create_backend(settings), settings.runtime
        )
        stack.push_async_callback(agent.close)
        app.state.agent = agent

        async def inventory_changed() -> None:
            if (manager := getattr(app.state, "manager", None)) is not None:
                await manager.inventory_changed()

        inventory_sync = InventorySync(
            sessionmaker,
            agent,
            interval_s=settings.gpu.inventory_resync_s,
            on_change=inventory_changed,
        )
        app.state.inventory_sync = inventory_sync
        synced = await inventory_sync.sync_once(initial=True)
        log.info(
            "gpu inventory synced",
            node=agent.node_id,
            vendor=provider.vendor,
            gpus=len(synced.added) + len(synced.updated) + len(synced.returned),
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

        manager = InstanceManager(
            sessionmaker=sessionmaker,
            agent=agent,
            telemetry=lambda: sampler.telemetry,
            config=ManagerConfig.from_settings(settings),
        )
        app.state.manager = manager
        await manager.start()
        stack.push_async_callback(manager.shutdown)
        inventory_sync.start()
        stack.push_async_callback(inventory_sync.stop)

        collector = MetricsCollector(
            sessionmaker=sessionmaker,
            agent=agent,
            telemetry=lambda: sampler.telemetry,
            interval_s=settings.metrics.interval_s,
            scrape_timeout_s=settings.metrics.scrape_timeout_s,
        )
        app.state.metrics_collector = collector
        await collector.collect_once()
        collector.start()
        stack.push_async_callback(collector.stop)

        app.state.profile_status = {}
        profile_task = asyncio.create_task(_probe_profiles(app, settings), name="profile-probe")
        stack.push_async_callback(_cancel, profile_task)

        housekeeper = Housekeeper(
            sessionmaker, event_retention_days=settings.database.event_retention_days
        )
        housekeeper.start()
        stack.push_async_callback(housekeeper.stop)

        await _log_auth_status(settings, sessionmaker)

        app.state.ready = True
        log.info("manager started", version=__version__, data_dir=str(settings.data_dir))
        try:
            yield
        finally:
            app.state.ready = False
            log.info("manager stopping")


async def _probe_profiles(app: FastAPI, settings: Settings) -> None:
    """Record each runtime profile's vLLM version without delaying startup."""
    for name, profile in sorted(settings.runtime.profiles.items()):
        status = await asyncio.to_thread(probe_profile, name, profile)
        app.state.profile_status[name] = status
        if status.error:
            log.warning("runtime profile unusable", profile=name, error=status.error)
        else:
            log.info("runtime profile ready", profile=name, version=status.version)


async def _cancel(task: asyncio.Task[None]) -> None:
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


async def _log_auth_status(settings: Settings, sessionmaker: Any) -> None:
    if not settings.auth.enabled:
        log.warning("authentication is disabled; every request has admin rights")
        return
    async with sessionmaker() as session:
        keys = [k for k in await ApiKeyRepo(session).list_all() if k.revoked_at is None]
    if not keys and not settings.auth.bootstrap_keys:
        log.warning(
            "no API keys exist; create one with `electric-castle apikey create --scopes admin`"
        )


def _install_openapi(app: FastAPI, settings: Settings) -> None:
    """Serve schema and docs under the API prefix, optionally behind authentication."""
    if not settings.server.openapi_enabled:
        return

    schema_url = f"{API_PREFIX}/openapi.json"
    schema_deps = [Depends(require_read)] if settings.server.openapi_require_auth else []

    @app.get(schema_url, include_in_schema=False, dependencies=schema_deps)
    async def openapi_json() -> JSONResponse:
        return JSONResponse(app.openapi())

    @app.get(f"{API_PREFIX}/docs", include_in_schema=False)
    async def swagger_ui() -> HTMLResponse:
        return get_swagger_ui_html(openapi_url=schema_url, title="electric_castle API")

    @app.get(f"{API_PREFIX}/redoc", include_in_schema=False)
    async def redoc() -> HTMLResponse:
        return get_redoc_html(openapi_url=schema_url, title="electric_castle API")


def _install_prometheus(app: FastAPI, settings: Settings) -> None:
    registry = build_registry(app)
    app.state.metrics_registry = registry
    deps = [Depends(require_read)] if settings.auth.metrics_require_auth else []

    @app.get(
        "/metrics",
        tags=["metrics"],
        name="prometheus",
        summary="Prometheus metrics",
        response_class=PlainTextResponse,
        dependencies=deps,
        openapi_extra={"x-required-scope": "read"} if deps else None,
    )
    async def prometheus_metrics() -> Response:
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    app = FastAPI(
        title="electric_castle",
        summary="Manager for vLLM instances on shared GPUs.",
        version=__version__,
        lifespan=lifespan,
        openapi_url=None,
        docs_url=None,
        redoc_url=None,
        openapi_tags=OPENAPI_TAGS,
        generate_unique_id_function=operation_id,
        responses={"default": {"model": ErrorResponse, "description": "Error"}},
    )
    app.state.settings = settings
    app.state.ready = False
    app.state.engine = None

    install_error_handlers(app)
    app.include_router(system.router)
    for router in (
        instances.router,
        instances.scheduling,
        gpus.router,
        nodes.router,
        runtimes.router,
        events.router,
        metrics.router,
        apikeys.router,
    ):
        app.include_router(router, prefix=API_PREFIX)
    _install_openapi(app, settings)
    _install_prometheus(app, settings)
    return app
