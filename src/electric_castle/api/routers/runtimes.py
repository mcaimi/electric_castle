"""vLLM runtime profiles of the local node and the models in their Hugging Face caches."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from electric_castle.agent.base import AgentError
from electric_castle.api.auth import scoped
from electric_castle.api.deps import AgentDep, ProberDep
from electric_castle.api.errors import ApiError, ErrorResponse
from electric_castle.api.state import AppState
from electric_castle.config import RuntimeProfile
from electric_castle.controller.runtimes import RuntimeProber
from electric_castle.domain.runtime import CachedModel, CacheSource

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


def _ec(request: Request) -> AppState:
    return request.app.state.ec


def _summary(ec: AppState, name: str, profile: RuntimeProfile) -> RuntimeSummary:
    prober: RuntimeProber | None = ec.runtime_prober
    status = prober.status.get(name) if prober else None
    return RuntimeSummary(
        name=name,
        vllm_executable=str(profile.vllm_executable),
        checked=status is not None,
        version=status.version if status else None,
        error=status.error if status else None,
    )


def runtime_summaries(request: Request) -> list[RuntimeSummary]:
    ec = _ec(request)
    profiles: dict[str, RuntimeProfile] = ec.settings.runtime.profiles
    return [_summary(ec, name, p) for name, p in sorted(profiles.items())]


def _profile(ec: AppState, name: str) -> RuntimeProfile:
    profile: RuntimeProfile | None = ec.settings.runtime.profiles.get(name)
    if profile is None:
        raise ApiError(404, "runtime_not_found", f"runtime {name!r} not found", {"name": name})
    return profile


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
async def rescan_runtimes(request: Request, prober: ProberDep) -> RuntimeList:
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
async def rescan_runtime(name: str, request: Request, prober: ProberDep) -> RuntimeSummary:
    ec = _ec(request)
    profile = _profile(ec, name)
    await prober.probe(name)
    return _summary(ec, name, profile)


@router.get("/{name}", name="get", summary="Get a runtime", **scoped("read"), responses=NOT_FOUND)
async def get_runtime(name: str, request: Request, agent: AgentDep) -> RuntimeDetail:
    ec = _ec(request)
    profile = _profile(ec, name)
    try:
        cache_dir, source = agent.hub_cache(name)
    except AgentError as exc:
        raise ApiError(404, "runtime_not_found", str(exc), {"name": name}) from exc
    return RuntimeDetail(
        **_summary(ec, name, profile).model_dump(),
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
    return RuntimeEnv(runtime=name, env=dict(_profile(_ec(request), name).env))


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
async def list_runtime_models(name: str, request: Request, agent: AgentDep) -> RuntimeModels:
    _profile(_ec(request), name)
    try:
        cache_dir, _source = agent.hub_cache(name)
        models = await agent.list_hub_models(name)
    except AgentError as exc:
        raise ApiError(404, "runtime_not_found", str(exc), {"name": name}) from exc
    return RuntimeModels(
        runtime=name,
        cache_dir=str(cache_dir),
        cache_exists=cache_dir.is_dir(),
        items=models,
    )
