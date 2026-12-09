"""vLLM runtime profiles of the local node and the models in their Hugging Face caches."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from electric_castle.api.auth import scoped
from electric_castle.api.errors import ApiError, ErrorResponse
from electric_castle.config import RuntimeProfile
from electric_castle.controller.runtimes import RuntimeProber
from electric_castle.runtime.command import build_env
from electric_castle.runtime.hf_cache import (
    CachedModel,
    CacheSource,
    resolve_hub_cache,
    scan_models,
)

router = APIRouter(prefix="/runtimes", tags=["runtimes"])

NOT_FOUND: dict[int | str, dict[str, Any]] = {
    404: {"model": ErrorResponse, "description": "Unknown runtime"}
}


class RuntimeSummary(BaseModel):
    name: str
    vllm_executable: str
    checked: bool = Field(description="False while `vllm --version` is still running.")
    version: str | None
    error: str | None


class RuntimeList(BaseModel):
    items: list[RuntimeSummary]


class RuntimeDetail(RuntimeSummary):
    hf_cache_dir: str = Field(description="Hugging Face hub cache vLLM uses with this runtime.")
    hf_cache_source: CacheSource = Field(
        description="Variable the cache path comes from, or `default` for `~/.cache`."
    )


class RuntimeEnv(BaseModel):
    runtime: str
    env: dict[str, str] = Field(description="Environment variables set by the profile.")


class RuntimeModels(BaseModel):
    runtime: str
    cache_dir: str
    cache_exists: bool
    items: list[CachedModel]


def _summary(request: Request, name: str, profile: RuntimeProfile) -> RuntimeSummary:
    prober: RuntimeProber | None = getattr(request.app.state, "runtime_prober", None)
    status = prober.status.get(name) if prober else None
    return RuntimeSummary(
        name=name,
        vllm_executable=str(profile.vllm_executable),
        checked=status is not None,
        version=status.version if status else None,
        error=status.error if status else None,
    )


def runtime_summaries(request: Request) -> list[RuntimeSummary]:
    profiles: dict[str, RuntimeProfile] = request.app.state.settings.runtime.profiles
    return [_summary(request, name, p) for name, p in sorted(profiles.items())]


def _profile(request: Request, name: str) -> RuntimeProfile:
    profile: RuntimeProfile | None = request.app.state.settings.runtime.profiles.get(name)
    if profile is None:
        raise ApiError(404, "runtime_not_found", f"runtime {name!r} not found", {"name": name})
    return profile


def _hub_cache(profile: RuntimeProfile) -> tuple[Path, CacheSource]:
    return resolve_hub_cache(build_env(profile, visibility_env={}))


@router.get("", name="list", summary="List runtimes", **scoped("read"))
async def list_runtimes(request: Request) -> RuntimeList:
    return RuntimeList(items=runtime_summaries(request))


RESCAN_DESCRIPTION = (
    "Run `vllm --version` again in the profile's environment and return the fresh result, "
    "e.g. after installing or upgrading vLLM. Waits for the probe to finish. Records a "
    "`runtime.rescanned` event per profile. Profiles themselves come from the configuration "
    "loaded at startup and are not reloaded."
)


@router.post(
    "/rescan",
    name="rescan_all",
    summary="Re-validate all runtimes",
    description=RESCAN_DESCRIPTION,
    **scoped("admin"),
)
async def rescan_runtimes(request: Request) -> RuntimeList:
    prober: RuntimeProber = request.app.state.runtime_prober
    await prober.probe_all()
    return RuntimeList(items=runtime_summaries(request))


@router.post(
    "/{name}/rescan",
    name="rescan",
    summary="Re-validate a runtime",
    description=RESCAN_DESCRIPTION,
    **scoped("admin"),
    responses=NOT_FOUND,
)
async def rescan_runtime(name: str, request: Request) -> RuntimeSummary:
    profile = _profile(request, name)
    prober: RuntimeProber = request.app.state.runtime_prober
    await prober.probe(name)
    return _summary(request, name, profile)


@router.get("/{name}", name="get", summary="Get a runtime", **scoped("read"), responses=NOT_FOUND)
async def get_runtime(name: str, request: Request) -> RuntimeDetail:
    profile = _profile(request, name)
    cache_dir, source = _hub_cache(profile)
    return RuntimeDetail(
        **_summary(request, name, profile).model_dump(),
        hf_cache_dir=str(cache_dir),
        hf_cache_source=source,
    )


@router.get(
    "/{name}/env",
    name="env",
    summary="Get a runtime's environment",
    description="Values are returned as configured and may contain secrets.",
    **scoped("admin"),
    responses=NOT_FOUND,
)
async def get_runtime_env(name: str, request: Request) -> RuntimeEnv:
    return RuntimeEnv(runtime=name, env=dict(_profile(request, name).env))


@router.get(
    "/{name}/models",
    name="models",
    summary="List cached models",
    description=(
        "Models in the runtime's Hugging Face hub cache: `HF_HUB_CACHE`, `HF_HOME/hub`, "
        "`XDG_CACHE_HOME/huggingface/hub` or `~/.cache/huggingface/hub`, first match wins."
    ),
    **scoped("read"),
    responses=NOT_FOUND,
)
async def list_runtime_models(name: str, request: Request) -> RuntimeModels:
    cache_dir, _source = _hub_cache(_profile(request, name))
    exists = await asyncio.to_thread(cache_dir.is_dir)
    models = await asyncio.to_thread(scan_models, cache_dir) if exists else []
    return RuntimeModels(runtime=name, cache_dir=str(cache_dir), cache_exists=exists, items=models)
