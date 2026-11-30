from __future__ import annotations

import pytest
from pydantic import ValidationError

from electric_castle.domain.specs import GpuRequest, InstanceSpec, InstanceSpecPatch


def _spec(**kw: object) -> InstanceSpec:
    base: dict[str, object] = {
        "name": "qwen",
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "gpu": {"memory_fraction": 0.3},
    }
    base.update(kw)
    return InstanceSpec.model_validate(base)


def test_defaults() -> None:
    s = _spec()
    assert s.runtime_profile == "default"
    assert s.gpu == GpuRequest(mode="fraction", count=1, memory_fraction=0.3)


@pytest.mark.parametrize(
    "gpu",
    [
        {},  # fraction mode needs a size
        {"memory_fraction": 0.3, "memory_gib": 10},
        {"memory_fraction": 0.3, "utilization": 0.5},
        {"mode": "whole", "memory_fraction": 0.3},
        {"mode": "whole", "count": 2, "pin_uuids": ["a"]},
        {"memory_fraction": 1.5},
        {"mode": "whole", "count": 0},
        {"memory_fraction": 0.3, "count": 2, "mig_profile": "1g.10gb"},
        {"memory_fraction": 0.3, "count": 2, "pin_uuids": ["MIG-a", "MIG-b"]},
        {"memory_fraction": 0.3, "count": 2, "pin_uuids": ["MIG-a", "GPU-b"]},
        {"memory_fraction": 0.3, "mig_profile": "any", "pin_uuids": ["GPU-b"]},
        {"memory_fraction": 0.3, "mig_profile": "any", "vendor": "amd"},
        {"memory_fraction": 0.3, "mig_profile": "3G 40GB"},
    ],
)
def test_invalid_gpu_requests(gpu: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        GpuRequest.model_validate(gpu)


def test_valid_gpu_requests() -> None:
    GpuRequest(mode="whole", count=2, utilization=0.8, pin_uuids=["a", "b"])
    GpuRequest(memory_gib=12.5, vendor="amd")
    assert GpuRequest(memory_fraction=0.5, mig_profile="1g.10gb+me").wants_mig
    assert GpuRequest(mode="whole", pin_uuids=["MIG-a"]).wants_mig
    assert not GpuRequest(memory_fraction=0.5).wants_mig


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("name", "Bad_Name"),
        ("name", "-x"),
        ("name", "2f6c1b3e-0000-4000-8000-000000000000"),
        ("extra_args", ["--port", "1"]),
        ("extra_args", ["--max-model-len=4096"]),
        ("extra_env", {"CUDA_VISIBLE_DEVICES": "0"}),
        ("extra_env", {"EC_INSTANCE_ID": "x"}),
        ("dtype", "Float16!"),
        ("unknown", 1),
    ],
)
def test_invalid_specs(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        _spec(**{field: value})


def test_patch_merges_and_replaces_gpu() -> None:
    s = _spec(extra_args=["--enable-prefix-caching"])
    patched = InstanceSpecPatch(gpu=GpuRequest(mode="whole"), served_model_name="q").apply(s)
    assert patched.gpu == GpuRequest(mode="whole")
    assert patched.served_model_name == "q"
    assert patched.extra_args == ["--enable-prefix-caching"]
    assert InstanceSpecPatch().apply(s) == s


def test_patch_result_is_validated() -> None:
    with pytest.raises(ValidationError):
        InstanceSpecPatch(name="NOPE").apply(_spec())
