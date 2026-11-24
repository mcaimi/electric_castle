"""Parse vLLM's Prometheus exposition into :class:`VllmStats`.

Metric names change between vLLM releases, so each field lists the names it accepts, newest
first. Values are aggregated over label sets (engines, models, finish reasons).
"""

from __future__ import annotations

from collections import defaultdict

from prometheus_client.parser import text_string_to_metric_families

from electric_castle.domain.metrics import VllmStats

ALIASES: dict[str, tuple[str, ...]] = {
    "requests_running": ("vllm:num_requests_running",),
    "requests_waiting": ("vllm:num_requests_waiting",),
    "kv_cache_usage_ratio": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
    "prompt_tokens_total": ("vllm:prompt_tokens_total",),
    "generation_tokens_total": ("vllm:generation_tokens_total",),
    "request_success_total": ("vllm:request_success_total",),
    "time_to_first_token_seconds_sum": ("vllm:time_to_first_token_seconds_sum",),
    "time_to_first_token_seconds_count": ("vllm:time_to_first_token_seconds_count",),
    "e2e_request_latency_seconds_sum": ("vllm:e2e_request_latency_seconds_sum",),
    "e2e_request_latency_seconds_count": ("vllm:e2e_request_latency_seconds_count",),
}

# Ratios are averaged across engines; everything else is summed.
MEAN_FIELDS = frozenset({"kv_cache_usage_ratio"})


def parse_vllm_metrics(text: str) -> VllmStats:
    """Raise ``ValueError`` on malformed input."""
    samples: dict[str, list[float]] = defaultdict(list)
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            samples[sample.name].append(float(sample.value))

    values: dict[str, float] = {}
    for field, names in ALIASES.items():
        for name in names:
            found = samples.get(name)
            if found:
                total = sum(found)
                values[field] = total / len(found) if field in MEAN_FIELDS else total
                break
    return VllmStats(**values)
