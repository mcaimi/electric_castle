"""Instance specification: what the user asks for."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from electric_castle.domain.gpu import GpuVendor

NAME_PATTERN = r"^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$"
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")

# Flags whose values come from the spec or from the manager. Accepting them in extra_args would
# break placement, port allocation or process supervision, or contradict a spec field.
MANAGER_OWNED_FLAGS = frozenset(
    {
        "--host",
        "--port",
        "--model",
        "--gpu-memory-utilization",
        "--tensor-parallel-size",
        "-tp",
        "--distributed-executor-backend",
        "--served-model-name",
        "--max-model-len",
        "--dtype",
    }
)

# Environment keys the manager controls; profiles and instance specs may not set them.
RESERVED_ENV_PREFIXES = ("EC_",)
RESERVED_ENV_KEYS = frozenset(
    {"CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"}
)


def owned_flags_in(args: Sequence[str]) -> list[str]:
    return sorted({a.split("=", 1)[0] for a in args if a.split("=", 1)[0] in MANAGER_OWNED_FLAGS})


def reserved_env_keys(env: Mapping[str, str]) -> list[str]:
    return sorted(k for k in env if k in RESERVED_ENV_KEYS or k.startswith(RESERVED_ENV_PREFIXES))


def looks_like_uuid(value: str) -> bool:
    return bool(_UUID_RE.match(value))


def is_mig_uuid(value: str) -> bool:
    return value.startswith("MIG-")


class GpuRequest(BaseModel):
    """How much GPU an instance needs.

    ``fraction``: share GPUs; each of ``count`` GPUs gives ``memory_fraction`` of its total memory
    (or ``memory_gib``). ``whole``: ``count`` dedicated GPUs; ``utilization`` overrides the
    configured ``--gpu-memory-utilization``. ``count > 1`` means tensor parallelism.

    ``mig_profile`` asks for one NVIDIA MIG slice of that profile (``"3g.40gb"``) or of any
    profile (``"any"``); both modes then apply within the slice. Without it, only full GPUs are
    candidates unless ``pin_uuids`` names a ``MIG-`` slice. A process can use a single slice, so
    MIG requests have ``count == 1``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["fraction", "whole"] = "fraction"
    count: int = Field(default=1, ge=1, le=16)
    memory_fraction: float | None = Field(default=None, gt=0, le=1)
    memory_gib: float | None = Field(default=None, gt=0)
    utilization: float | None = Field(default=None, gt=0, le=1)
    pin_uuids: list[str] | None = Field(default=None, description="Place only on these GPUs.")
    vendor: GpuVendor | None = None
    mig_profile: str | None = Field(
        default=None,
        pattern=r"^[a-z0-9][a-z0-9.+]{0,31}$",
        description='MIG slice profile such as "3g.40gb", or "any".',
    )

    @property
    def wants_mig(self) -> bool:
        return self.mig_profile is not None or any(map(is_mig_uuid, self.pin_uuids or ()))

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.mode == "fraction":
            if (self.memory_fraction is None) == (self.memory_gib is None):
                raise ValueError("fraction mode needs exactly one of memory_fraction, memory_gib")
            if self.utilization is not None:
                raise ValueError("utilization applies to whole mode only")
        elif self.memory_fraction is not None or self.memory_gib is not None:
            raise ValueError("whole mode does not take memory_fraction or memory_gib")
        if self.pin_uuids is not None and len(set(self.pin_uuids)) != self.count:
            raise ValueError("pin_uuids must list exactly `count` distinct GPUs")
        if self.wants_mig:
            if self.count != 1:
                raise ValueError("a MIG request uses exactly one slice (count must be 1)")
            if self.pin_uuids is not None and not all(map(is_mig_uuid, self.pin_uuids)):
                raise ValueError("pin_uuids cannot mix MIG slices and full GPUs")
            if self.vendor not in (None, "nvidia", "fake"):
                raise ValueError("MIG slices exist on NVIDIA GPUs only")
        return self


class HealthPolicy(BaseModel):
    """When an instance counts as healthy. Probes hit vLLM's ``/health``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    startup_timeout_s: float = Field(default=900.0, gt=0)
    interval_s: float = Field(default=10.0, gt=0)
    timeout_s: float = Field(default=5.0, gt=0)
    failure_threshold: int = Field(default=3, ge=1)


class RestartPolicy(BaseModel):
    """What happens when an instance dies, fails its health checks or never becomes healthy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    policy: Literal["always", "on-failure", "never"] = "always"
    backoff_base_s: float = Field(default=5.0, gt=0)
    backoff_max_s: float = Field(default=300.0, gt=0)
    max_restarts: int = Field(default=5, ge=0, description="Per window; then the instance fails.")
    window_s: float = Field(default=600.0, gt=0)
    stable_reset_s: float = Field(
        default=600.0, gt=0, description="Healthy this long and the restart streak resets."
    )


class HealthOverride(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    startup_timeout_s: float | None = Field(default=None, gt=0)
    interval_s: float | None = Field(default=None, gt=0)
    timeout_s: float | None = Field(default=None, gt=0)
    failure_threshold: int | None = Field(default=None, ge=1)


class RestartOverride(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    policy: Literal["always", "on-failure", "never"] | None = None
    backoff_base_s: float | None = Field(default=None, gt=0)
    backoff_max_s: float | None = Field(default=None, gt=0)
    max_restarts: int | None = Field(default=None, ge=0)
    window_s: float | None = Field(default=None, gt=0)
    stable_reset_s: float | None = Field(default=None, gt=0)


def merge_health(base: HealthPolicy, override: HealthOverride | None) -> HealthPolicy:
    if override is None:
        return base
    return HealthPolicy.model_validate(
        {**base.model_dump(), **override.model_dump(exclude_none=True)}
    )


def merge_restart(base: RestartPolicy, override: RestartOverride | None) -> RestartPolicy:
    if override is None:
        return base
    return RestartPolicy.model_validate(
        {**base.model_dump(), **override.model_dump(exclude_none=True)}
    )


class InstanceSpec(BaseModel):
    """A vLLM instance. Tensor parallel size equals ``gpu.count``.

    ``health`` and ``restart`` override the server-wide defaults field by field.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=NAME_PATTERN, description="DNS-label style, unique.")
    model: str = Field(min_length=1, max_length=512)
    served_model_name: str | None = Field(default=None, min_length=1, max_length=256)
    runtime_profile: str = "default"
    gpu: GpuRequest
    max_model_len: int | None = Field(default=None, ge=1)
    dtype: str | None = Field(default=None, pattern=r"^[a-z0-9_]+$")
    extra_args: list[str] = Field(default_factory=list)
    extra_env: dict[str, str] = Field(default_factory=dict)
    health: HealthOverride | None = None
    restart: RestartOverride | None = None

    @field_validator("name")
    @classmethod
    def _not_uuid(cls, value: str) -> str:
        if looks_like_uuid(value):
            raise ValueError("name must not look like an instance id")
        return value

    @field_validator("extra_args")
    @classmethod
    def _no_owned_flags(cls, value: list[str]) -> list[str]:
        if owned := owned_flags_in(value):
            raise ValueError(f"flags set by electric_castle or by spec fields: {', '.join(owned)}")
        return value

    @field_validator("extra_env")
    @classmethod
    def _no_reserved_env(cls, value: dict[str, str]) -> dict[str, str]:
        if reserved := reserved_env_keys(value):
            raise ValueError(f"reserved environment keys: {', '.join(reserved)}")
        return value


class InstanceSpecPatch(BaseModel):
    """Partial update; a given ``gpu`` replaces the whole GPU request."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    model: str | None = None
    served_model_name: str | None = None
    runtime_profile: str | None = None
    gpu: GpuRequest | None = None
    max_model_len: int | None = None
    dtype: str | None = None
    extra_args: list[str] | None = None
    extra_env: dict[str, str] | None = None
    health: HealthOverride | None = None
    restart: RestartOverride | None = None

    def apply(self, spec: InstanceSpec) -> InstanceSpec:
        changes = self.model_dump(exclude_unset=True)
        return InstanceSpec.model_validate({**spec.model_dump(), **changes})
