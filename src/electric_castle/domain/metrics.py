"""Resource and serving metrics of instances."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class VllmStats(BaseModel):
    """Values scraped from an instance's own ``/metrics``. Absent metrics are ``None``."""

    requests_running: float | None = None
    requests_waiting: float | None = None
    kv_cache_usage_ratio: float | None = None
    prompt_tokens_total: float | None = None
    generation_tokens_total: float | None = None
    request_success_total: float | None = None
    time_to_first_token_seconds_sum: float | None = None
    time_to_first_token_seconds_count: float | None = None
    e2e_request_latency_seconds_sum: float | None = None
    e2e_request_latency_seconds_count: float | None = None

    @staticmethod
    def _mean(total: float | None, count: float | None) -> float | None:
        if total is None or not count:
            return None
        return total / count

    @property
    def mean_time_to_first_token_s(self) -> float | None:
        return self._mean(
            self.time_to_first_token_seconds_sum, self.time_to_first_token_seconds_count
        )

    @property
    def mean_e2e_latency_s(self) -> float | None:
        return self._mean(
            self.e2e_request_latency_seconds_sum, self.e2e_request_latency_seconds_count
        )


class InstanceMetrics(BaseModel):
    instance_id: str
    name: str
    model: str
    status: str
    run_no: int | None = None
    sampled_at: datetime | None = Field(default=None, description="Null when not measured.")
    pids: list[int] = Field(default_factory=list)
    rss_bytes: int | None = None
    cpu_seconds: float | None = Field(default=None, description="User + system, whole tree.")
    gpu_memory_bytes: int | None = Field(
        default=None, description="GPU memory attributed to the process tree (all GPUs)."
    )
    gpu_memory_by_gpu: dict[str, int] = Field(default_factory=dict)
    vllm: VllmStats | None = None
    prompt_tokens_per_s: float | None = None
    generation_tokens_per_s: float | None = None
    mean_time_to_first_token_s: float | None = None
    mean_e2e_latency_s: float | None = None
