"""Node agent running inside the manager process."""

from __future__ import annotations

import asyncio
import socket
from pathlib import Path

import httpx

from electric_castle.agent.base import AgentError
from electric_castle.config import RuntimeSettings
from electric_castle.domain.gpu import GpuProcessUsage, GpuSample, NodeInventory
from electric_castle.domain.metrics import VllmStats
from electric_castle.domain.runtime import (
    CachedModel,
    CacheSource,
    ExitInfo,
    HealthResult,
    LaunchRequest,
    LaunchSpec,
    ProcessUsage,
    ProfileStatus,
    RuntimeHandle,
    RuntimeState,
)
from electric_castle.gpu.base import GpuProvider, GpuProviderError
from electric_castle.metrics.vllm_scraper import parse_vllm_metrics
from electric_castle.runtime.base import RuntimeBackend, RuntimeLaunchError
from electric_castle.runtime.command import CommandError, build_env, build_vllm_argv
from electric_castle.runtime.hf_cache import resolve_hub_cache, scan_models
from electric_castle.runtime.profiles import probe_profile

_WILDCARD_HOSTS = {"0.0.0.0", "::", ""}


class LocalNodeAgent:
    def __init__(
        self,
        node_id: str,
        gpu: GpuProvider,
        backend: RuntimeBackend,
        runtime: RuntimeSettings,
    ) -> None:
        self._node_id = node_id
        self.gpu = gpu
        self.backend = backend
        self.runtime = runtime
        self._http: httpx.AsyncClient | None = None

    @property
    def node_id(self) -> str:
        return self._node_id

    # -- GPUs -------------------------------------------------------------------------------

    async def inventory(self, rescan: bool = False) -> NodeInventory:
        try:
            if rescan:
                await asyncio.to_thread(self.gpu.rescan)
            devices = await asyncio.to_thread(self.gpu.list_devices)
        except GpuProviderError as exc:
            raise AgentError(str(exc)) from exc
        return NodeInventory(
            node_id=self._node_id,
            hostname=socket.gethostname(),
            gpu_vendor=self.gpu.vendor,
            gpus=devices,
        )

    async def gpu_samples(self) -> list[GpuSample]:
        try:
            return await asyncio.to_thread(self.gpu.sample)
        except GpuProviderError as exc:
            raise AgentError(str(exc)) from exc

    async def gpu_process_usage(self) -> list[GpuProcessUsage]:
        try:
            return await asyncio.to_thread(self.gpu.process_usage)
        except GpuProviderError as exc:
            raise AgentError(str(exc)) from exc

    # -- runtimes ---------------------------------------------------------------------------

    def has_profile(self, name: str) -> bool:
        return name in self.runtime.profiles

    def profile_names(self) -> list[str]:
        return sorted(self.runtime.profiles)

    async def probe_runtime(self, name: str) -> ProfileStatus:
        profile = self.runtime.profiles.get(name)
        if profile is None:
            raise AgentError(f"unknown runtime profile {name!r}")
        return await asyncio.to_thread(probe_profile, name, profile)

    def hub_cache(self, name: str) -> tuple[Path, CacheSource]:
        profile = self.runtime.profiles.get(name)
        if profile is None:
            raise AgentError(f"unknown runtime profile {name!r}")
        return resolve_hub_cache(build_env(profile, visibility_env={}))

    async def list_hub_models(self, name: str) -> list[CachedModel]:
        cache_dir, _source = self.hub_cache(name)
        exists = await asyncio.to_thread(cache_dir.is_dir)
        if not exists:
            return []
        return await asyncio.to_thread(scan_models, cache_dir)

    # -- processes --------------------------------------------------------------------------

    def _probe_host(self) -> str:
        host = self.runtime.instance_bind_host
        return "127.0.0.1" if host in _WILDCARD_HOSTS else host

    def endpoint_host(self) -> str:
        host = self.runtime.instance_bind_host
        return socket.gethostname() if host in _WILDCARD_HOSTS else host

    async def launch(self, req: LaunchRequest) -> RuntimeHandle:
        profile = self.runtime.profiles.get(req.profile)
        if profile is None:
            raise AgentError(f"unknown runtime profile {req.profile!r}")
        devices = {d.uuid: d for d in self.gpu.list_devices()}
        missing = [u for u in req.placement.gpu_uuids if u not in devices]
        if missing:
            raise AgentError(f"GPUs not present on this node: {', '.join(missing)}")
        selected = sorted((devices[u] for u in req.placement.gpu_uuids), key=lambda d: d.index)
        try:
            visibility = self.gpu.visibility_env(selected)
            argv = build_vllm_argv(
                str(profile.vllm_executable),
                model=req.model,
                host=self.runtime.instance_bind_host,
                port=req.port,
                gpu_memory_utilization=req.placement.memory_fraction,
                tensor_parallel_size=req.placement.tensor_parallel_size,
                served_model_name=req.served_model_name,
                max_model_len=req.max_model_len,
                dtype=req.dtype,
                extra_args=req.extra_args,
            )
            env = build_env(profile, visibility_env=visibility, extra_env=req.extra_env)
        except (CommandError, GpuProviderError) as exc:
            raise AgentError(str(exc)) from exc
        spec = LaunchSpec(instance_id=req.instance_id, run_no=req.run_no, argv=argv, env=env)
        try:
            return await self.backend.start(spec)
        except RuntimeLaunchError as exc:
            raise AgentError(str(exc)) from exc

    async def stop(self, handle: RuntimeHandle, grace_s: float) -> ExitInfo:
        return await self.backend.stop(handle, grace_s)

    async def inspect(self, handle: RuntimeHandle) -> RuntimeState:
        return await self.backend.inspect(handle)

    async def discover(self) -> list[RuntimeHandle]:
        return await self.backend.discover()

    async def usage(self, handle: RuntimeHandle) -> ProcessUsage:
        return await self.backend.usage(handle)

    async def read_logs(self, instance_id: str, run_no: int, tail: int) -> list[str]:
        return await self.backend.read_logs(instance_id, run_no, tail)

    async def trim_logs(self, instance_id: str, run_no: int, max_bytes: int) -> bool:
        return await self.backend.trim_logs(instance_id, run_no, max_bytes)

    # -- network ----------------------------------------------------------------------------

    async def probe_health(self, port: int, timeout_s: float) -> HealthResult:
        url = f"http://{self._probe_host()}:{port}/health"
        try:
            response = await self._client().get(url, timeout=timeout_s)
        except httpx.HTTPError as exc:
            return HealthResult(ok=False, error=f"{type(exc).__name__}: {exc}".rstrip(": "))
        return HealthResult(ok=response.status_code == 200, status_code=response.status_code)

    async def scrape_vllm(self, port: int, timeout_s: float) -> VllmStats | None:
        url = f"http://{self._probe_host()}:{port}/metrics"
        try:
            response = await self._client().get(url, timeout=timeout_s)
            response.raise_for_status()
            return parse_vllm_metrics(response.text)
        except (httpx.HTTPError, ValueError):
            return None

    async def check_port_free(self, port: int) -> bool:
        return await asyncio.to_thread(_port_free, self.runtime.instance_bind_host, port)

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient()
        return self._http

    async def close(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None


def _port_free(host: str, port: int) -> bool:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host or "0.0.0.0", port))
        except OSError:
            return False
    return True
