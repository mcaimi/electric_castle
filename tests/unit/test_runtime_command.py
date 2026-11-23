from __future__ import annotations

from pathlib import Path

import pytest

from electric_castle.config import RuntimeProfile
from electric_castle.runtime.command import CommandError, build_env, build_vllm_argv


def _argv(**overrides: object) -> list[str]:
    kwargs: dict[str, object] = {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "host": "127.0.0.1",
        "port": 8100,
        "gpu_memory_utilization": 0.30000001,
        "tensor_parallel_size": 2,
    }
    kwargs.update(overrides)
    return build_vllm_argv("/opt/vllm/bin/vllm", **kwargs)  # type: ignore[arg-type]


def test_argv_layout() -> None:
    assert _argv(served_model_name="qwen", extra_args=["--max-num-seqs", "64"]) == [
        "/opt/vllm/bin/vllm", "serve", "Qwen/Qwen2.5-0.5B-Instruct",
        "--host", "127.0.0.1", "--port", "8100",
        "--gpu-memory-utilization", "0.3",
        "--tensor-parallel-size", "2",
        "--distributed-executor-backend", "mp",
        "--served-model-name", "qwen",
        "--max-num-seqs", "64",
    ]  # fmt: skip


@pytest.mark.parametrize(
    "extra",
    [
        ["--port", "9000"],
        ["--port=9000"],
        ["-tp", "4"],
        ["--gpu-memory-utilization", "0.9"],
        ["--distributed-executor-backend=ray"],
        ["--model", "other"],
    ],
)
def test_owned_flags_rejected(extra: list[str]) -> None:
    with pytest.raises(CommandError, match="managed by electric_castle"):
        _argv(extra_args=extra)


@pytest.mark.parametrize(
    ("field", "value"),
    [("gpu_memory_utilization", 0), ("gpu_memory_utilization", 1.5), ("tensor_parallel_size", 0)],
)
def test_invalid_numbers(field: str, value: float) -> None:
    with pytest.raises(CommandError):
        _argv(**{field: value})


def _profile() -> RuntimeProfile:
    return RuntimeProfile(
        vllm_executable=Path("/opt/vllm/.venv/bin/vllm"),
        env={"HF_HOME": "/models", "VLLM_LOGGING_LEVEL": "INFO"},
    )


def test_env_is_clean_and_layered() -> None:
    base = {
        "HOME": "/home/ec",
        "LANG": "C.UTF-8",
        "PATH": "/home/ec/.venv/bin:/usr/bin",
        "VIRTUAL_ENV": "/home/ec/.venv",
        "PYTHONPATH": "/somewhere",
        "SECRET_TOKEN": "x",
    }
    env = build_env(
        _profile(),
        visibility_env={"CUDA_VISIBLE_DEVICES": "1,2", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
        extra_env={"VLLM_LOGGING_LEVEL": "DEBUG"},
        base_env=base,
    )
    assert env == {
        "HOME": "/home/ec",
        "LANG": "C.UTF-8",
        "PATH": "/opt/vllm/.venv/bin:/usr/local/bin:/usr/bin:/bin",
        "PYTHONUNBUFFERED": "1",
        "HF_HOME": "/models",
        "VLLM_LOGGING_LEVEL": "DEBUG",
        "CUDA_VISIBLE_DEVICES": "1,2",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    }


@pytest.mark.parametrize("key", ["CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "EC_LAUNCH_TOKEN"])
def test_reserved_extra_env_rejected(key: str) -> None:
    with pytest.raises(CommandError, match="reserved"):
        build_env(_profile(), visibility_env={}, extra_env={key: "x"}, base_env={})
