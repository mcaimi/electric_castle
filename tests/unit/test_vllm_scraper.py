from __future__ import annotations

import pytest

from electric_castle.metrics.vllm_scraper import parse_vllm_metrics

CURRENT = """
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="qwen"} 3.0
vllm:num_requests_running{engine="1",model_name="qwen"} 1.0
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="qwen"} 2.0
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="qwen"} 0.5
vllm:kv_cache_usage_perc{engine="1",model_name="qwen"} 0.25
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{engine="0",model_name="qwen"} 1000.0
# TYPE vllm:generation_tokens_total counter
vllm:generation_tokens_total{engine="0",model_name="qwen"} 4000.0
# TYPE vllm:request_success_total counter
vllm:request_success_total{finished_reason="stop",model_name="qwen"} 40.0
vllm:request_success_total{finished_reason="length",model_name="qwen"} 2.0
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_bucket{le="0.1",model_name="qwen"} 30.0
vllm:time_to_first_token_seconds_bucket{le="+Inf",model_name="qwen"} 42.0
vllm:time_to_first_token_seconds_count{model_name="qwen"} 42.0
vllm:time_to_first_token_seconds_sum{model_name="qwen"} 4.2
# TYPE vllm:e2e_request_latency_seconds histogram
vllm:e2e_request_latency_seconds_bucket{le="+Inf",model_name="qwen"} 42.0
vllm:e2e_request_latency_seconds_count{model_name="qwen"} 42.0
vllm:e2e_request_latency_seconds_sum{model_name="qwen"} 84.0
"""

# Older releases called the KV cache gauge gpu_cache_usage_perc.
OLDER = """
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="m"} 1.0
# TYPE vllm:gpu_cache_usage_perc gauge
vllm:gpu_cache_usage_perc{model_name="m"} 0.75
"""


def test_current_names() -> None:
    s = parse_vllm_metrics(CURRENT)
    assert s.requests_running == 4.0  # summed across engines
    assert s.requests_waiting == 2.0
    assert s.kv_cache_usage_ratio == 0.375  # averaged across engines
    assert s.prompt_tokens_total == 1000.0
    assert s.generation_tokens_total == 4000.0
    assert s.request_success_total == 42.0
    assert s.mean_time_to_first_token_s == pytest.approx(0.1)
    assert s.mean_e2e_latency_s == pytest.approx(2.0)


def test_older_names_and_missing_metrics() -> None:
    s = parse_vllm_metrics(OLDER)
    assert s.kv_cache_usage_ratio == 0.75
    assert s.requests_running == 1.0
    assert s.prompt_tokens_total is None
    assert s.mean_time_to_first_token_s is None


def test_empty_and_malformed() -> None:
    assert parse_vllm_metrics("").requests_running is None
    with pytest.raises(ValueError, match="could not convert"):
        parse_vllm_metrics("vllm:num_requests_running{broken 1\n")
