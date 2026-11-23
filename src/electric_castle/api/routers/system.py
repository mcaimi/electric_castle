"""Liveness and readiness endpoints."""

from __future__ import annotations

import asyncio
from typing import Literal

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from electric_castle.api.errors import ErrorResponse

router = APIRouter(tags=["system"])

DB_CHECK_TIMEOUT_S = 2.0


class HealthStatus(BaseModel):
    status: Literal["ok"]


class ReadinessStatus(BaseModel):
    status: Literal["ready", "not_ready"]
    checks: dict[str, bool]


async def _database_ok(engine: AsyncEngine | None) -> bool:
    if engine is None:
        return False
    try:
        async with asyncio.timeout(DB_CHECK_TIMEOUT_S), engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except Exception:
        return False
    return True


@router.get("/healthz", summary="Manager liveness")
async def healthz() -> HealthStatus:
    return HealthStatus(status="ok")


@router.get(
    "/readyz",
    summary="Manager readiness",
    responses={
        503: {"model": ReadinessStatus, "description": "Not ready"},
        "default": {"model": ErrorResponse, "description": "Error"},
    },
)
async def readyz(request: Request, response: Response) -> ReadinessStatus:
    state = request.app.state
    checks = {
        "startup": bool(getattr(state, "ready", False)),
        "database": await _database_ok(getattr(state, "engine", None)),
    }
    ready = all(checks.values())
    if not ready:
        response.status_code = 503
    return ReadinessStatus(status="ready" if ready else "not_ready", checks=checks)
