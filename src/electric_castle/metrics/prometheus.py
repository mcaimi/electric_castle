"""Prometheus exposition of manager, GPU and instance metrics.

Everything is read from in-memory caches at scrape time, so label sets never go stale and a
scrape never waits on the database or a GPU library.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Iterator
from typing import Any

from fastapi import FastAPI, Request, Response
from prometheus_client import CollectorRegistry, Counter, Histogram, disable_created_metrics
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from prometheus_client.registry import Collector

from electric_castle.domain.status import InstanceStatus
from electric_castle.metrics.collector import foreign_memory

GPU_LABELS = ["node", "gpu_uuid", "gpu_index", "gpu_name"]
GPU_INFO_LABELS = ["node", "gpu_uuid", "kind", "parent_uuid", "mig_profile"]
INSTANCE_LABELS = ["node", "instance_id", "instance_name", "model"]


def _gauge(name: str, doc: str, labels: list[str]) -> GaugeMetricFamily:
    return GaugeMetricFamily(name, doc, labels=labels)


class ElectricCastleCollector(Collector):
    def __init__(self, app: FastAPI) -> None:
        self.app = app

    def collect(self) -> Iterator[Any]:
        state = self.app.state
        sampler = getattr(state, "gpu_sampler", None)
        metrics = getattr(state, "metrics_collector", None)
        manager = getattr(state, "manager", None)
        if sampler is None or metrics is None or manager is None:
            return
        node = state.settings.node_name
        yield from self._gpus(node, sampler.telemetry, state.agent, metrics.cache)
        yield from self._instances(node, metrics.cache)
        yield from self._manager(manager)

    def _gpus(self, node: str, telemetry: Any, agent: Any, cache: Any) -> Iterator[Any]:
        used = _gauge("ec_gpu_memory_used_bytes", "GPU memory in use.", GPU_LABELS)
        total = _gauge("ec_gpu_memory_total_bytes", "GPU memory size.", GPU_LABELS)
        reserved = _gauge(
            "ec_gpu_memory_reserved_ratio", "Memory fraction reserved by instances.", GPU_LABELS
        )
        foreign = _gauge(
            "ec_gpu_foreign_memory_bytes", "GPU memory used by processes not managed here.",
            GPU_LABELS,
        )  # fmt: skip
        util = _gauge("ec_gpu_utilization_ratio", "GPU compute utilization (0-1).", GPU_LABELS)
        power = _gauge("ec_gpu_power_watts", "GPU power draw.", GPU_LABELS)
        temp = _gauge("ec_gpu_temperature_celsius", "GPU temperature.", GPU_LABELS)
        info = _gauge(
            "ec_gpu_info", "Device kind and MIG parentage; always 1. Join on gpu_uuid.",
            GPU_INFO_LABELS,
        )  # fmt: skip

        foreign_by_gpu = foreign_memory(telemetry, cache.our_pids())
        for device in agent.gpu.list_devices():
            labels = [node, device.uuid, str(device.index), device.name]
            info.add_metric(
                [
                    node,
                    device.uuid,
                    device.kind,
                    device.parent_uuid or "",
                    device.mig_profile or "",
                ],
                1,
            )
            total.add_metric(labels, device.memory_total_bytes)
            reserved.add_metric(labels, cache.reserved_fraction.get(device.uuid, 0.0))
            sample = telemetry.sample_for(device.uuid)
            if sample is None:
                continue
            used.add_metric(labels, sample.memory_used_bytes)
            foreign_bytes = foreign_by_gpu.get(device.uuid)
            if foreign_bytes is not None:
                foreign.add_metric(labels, foreign_bytes)
            if sample.utilization_ratio is not None:
                util.add_metric(labels, sample.utilization_ratio)
            if sample.power_watts is not None:
                power.add_metric(labels, sample.power_watts)
            if sample.temperature_celsius is not None:
                temp.add_metric(labels, sample.temperature_celsius)
        yield from (used, total, reserved, foreign, util, power, temp, info)

    def _instances(self, node: str, cache: Any) -> Iterator[Any]:
        status = _gauge(
            "ec_instance_status", "1 for the current status of an instance.",
            [*INSTANCE_LABELS, "status"],
        )  # fmt: skip
        restarts = CounterMetricFamily(
            "ec_instance_restarts", "Automatic restarts.", labels=INSTANCE_LABELS
        )
        rss = _gauge(
            "ec_instance_rss_bytes", "Resident memory of the process tree.", INSTANCE_LABELS
        )
        cpu = CounterMetricFamily(
            "ec_instance_cpu_seconds", "CPU time of the process tree.", labels=INSTANCE_LABELS
        )
        gpu_mem = _gauge(
            "ec_instance_gpu_memory_bytes", "GPU memory held by the process tree.", INSTANCE_LABELS
        )
        running = _gauge(
            "ec_instance_requests_running", "Requests being processed.", INSTANCE_LABELS
        )
        waiting = _gauge("ec_instance_requests_waiting", "Requests queued.", INSTANCE_LABELS)
        kv = _gauge("ec_instance_kv_cache_usage_ratio", "KV cache usage (0-1).", INSTANCE_LABELS)
        prompt = CounterMetricFamily(
            "ec_instance_prompt_tokens", "Prompt tokens processed.", labels=INSTANCE_LABELS
        )
        generation = CounterMetricFamily(
            "ec_instance_generation_tokens", "Tokens generated.", labels=INSTANCE_LABELS
        )

        for snap in cache.instances.values():
            labels = [node, snap.id, snap.name, snap.model]
            for s in InstanceStatus:
                status.add_metric([*labels, s.value], 1.0 if snap.status == s.value else 0.0)
            restarts.add_metric(labels, snap.restart_count)
            m = cache.metrics.get(snap.id)
            if m is None:
                continue
            if m.rss_bytes is not None:
                rss.add_metric(labels, m.rss_bytes)
            if m.cpu_seconds is not None:
                cpu.add_metric(labels, m.cpu_seconds)
            if m.gpu_memory_bytes is not None:
                gpu_mem.add_metric(labels, m.gpu_memory_bytes)
            v = m.vllm
            if v is None:
                continue
            for family, value in (
                (running, v.requests_running),
                (waiting, v.requests_waiting),
                (kv, v.kv_cache_usage_ratio),
                (prompt, v.prompt_tokens_total),
                (generation, v.generation_tokens_total),
            ):
                if value is not None:
                    family.add_metric(labels, value)
        yield from (status, restarts, rss, cpu, gpu_mem, running, waiting, kv, prompt, generation)

    def _manager(self, manager: Any) -> Iterator[Any]:
        stats = manager.stats
        counters = [
            ("ec_health_check_failures", "Failed health probes.", stats.health_check_failures),
            (
                "ec_scheduler_unschedulable",
                "Placement attempts that found no capacity.",
                stats.unschedulable,
            ),
            ("ec_launch_failures", "Instance launches that failed.", stats.launch_failures),
            (
                "ec_automatic_restarts",
                "Restarts decided by restart policies.",
                stats.automatic_restarts,
            ),
            ("ec_log_trims", "Instance logs truncated at the size cap.", stats.log_trims),
        ]
        for name, doc, value in counters:
            family = CounterMetricFamily(name, doc)
            family.add_metric([], value)
            yield family
        storm = GaugeMetricFamily(
            "ec_restart_storm", "1 while automatic restarts are delayed node-wide."
        )
        storm.add_metric([], 1.0 if manager.restart_storm else 0.0)
        yield storm


def route_template(request: Request) -> str:
    """Full path template of the matched route, e.g. ``/api/v1/instances/{ref}``.

    Routes of included routers only know their path relative to the router, so the prefix is
    recovered from the request path. Unmatched requests share one label to bound cardinality.
    """
    route = request.scope.get("route")
    relative = getattr(route, "path_format", None)
    if not relative:
        return "unmatched"
    params = request.scope.get("path_params") or {}
    try:
        rendered = relative.format(**{k: str(v) for k, v in params.items()})
    except (KeyError, IndexError, ValueError):
        return str(relative)
    path = request.scope.get("path", "")
    if path.endswith(rendered):
        return str(path[: len(path) - len(rendered)] + relative)
    return str(relative)


def build_registry(app: FastAPI) -> CollectorRegistry:
    """A registry per app: no global state, so several apps can coexist (tests)."""
    disable_created_metrics()  # type: ignore[no-untyped-call]  # *_created series are noise
    registry = CollectorRegistry(auto_describe=False)
    registry.register(ElectricCastleCollector(app))
    requests = Counter(
        "ec_http_requests",
        "HTTP requests handled.",
        ["method", "route", "status"],
        registry=registry,
    )
    latency = Histogram(
        "ec_http_request_duration_seconds",
        "HTTP request latency.",
        ["method", "route"],
        registry=registry,
    )

    @app.middleware("http")
    async def record(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        started = time.perf_counter()
        response = await call_next(request)
        template = route_template(request)
        requests.labels(request.method, template, str(response.status_code)).inc()
        latency.labels(request.method, template).observe(time.perf_counter() - started)
        return response

    return registry
