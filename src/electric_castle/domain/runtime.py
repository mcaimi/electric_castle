"""Runtime backend models: what to launch, how to find it again, and what it is doing."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

INSTANCE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"

# Environment markers set on every launched process; children inherit them.
MARKER_INSTANCE_ID = "EC_INSTANCE_ID"
MARKER_LAUNCH_TOKEN = "EC_LAUNCH_TOKEN"
MARKER_RUN_NO = "EC_RUN_NO"


class LaunchSpec(BaseModel):
    """A fully resolved command. Backends add identity markers and handle logging."""

    model_config = ConfigDict(frozen=True)

    instance_id: str = Field(pattern=INSTANCE_ID_PATTERN)
    run_no: int = Field(ge=1)
    argv: list[str] = Field(min_length=1)
    env: dict[str, str] = Field(default_factory=dict)


class RuntimeHandle(BaseModel):
    """Persistable reference to a launched process tree."""

    model_config = ConfigDict(frozen=True)

    backend: str
    instance_id: str
    run_no: int
    pid: int
    pgid: int
    create_time: float | None = Field(description="Process start time; guards against PID reuse.")
    launch_token: str
    log_path: str
    argv: list[str]
    started_at: datetime


RuntimeStatus = Literal["running", "exited", "missing", "mismatch"]


class RuntimeState(BaseModel):
    """``missing``: no such process. ``mismatch``: the PID now belongs to another process."""

    status: RuntimeStatus
    exit_code: int | None = None
    signal: int | None = None

    @classmethod
    def from_returncode(cls, returncode: int | None) -> RuntimeState:
        if returncode is not None and returncode < 0:
            return cls(status="exited", signal=-returncode)
        return cls(status="exited", exit_code=returncode)


class ExitInfo(BaseModel):
    status: RuntimeStatus = Field(description="State observed before stopping.")
    exit_code: int | None = None
    signal: int | None = None
    forced: bool = Field(default=False, description="SIGKILL was needed after the grace period.")
    escaped_pids: list[int] = Field(
        default_factory=list, description="Marked processes outside the group that were killed."
    )


class ProcessUsage(BaseModel):
    pids: list[int]
    rss_bytes: int
    cpu_seconds: float


class Placement(BaseModel):
    """GPUs chosen for an instance. ``gpu_uuids`` are ordered by device index."""

    model_config = ConfigDict(frozen=True)

    gpu_uuids: list[str] = Field(min_length=1)
    memory_fraction: float = Field(gt=0, le=1, description="--gpu-memory-utilization per GPU.")
    exclusive: bool
    tensor_parallel_size: int = Field(ge=1)


class LaunchRequest(BaseModel):
    """Everything a node agent needs to start one run of an instance."""

    instance_id: str = Field(pattern=INSTANCE_ID_PATTERN)
    run_no: int = Field(ge=1)
    port: int
    profile: str
    model: str
    served_model_name: str | None = None
    max_model_len: int | None = None
    dtype: str | None = None
    extra_args: list[str] = Field(default_factory=list)
    extra_env: dict[str, str] = Field(default_factory=dict)
    placement: Placement


class HealthResult(BaseModel):
    ok: bool
    status_code: int | None = None
    error: str | None = None


class ProfileStatus(BaseModel):
    """Result of probing a configured vLLM runtime profile."""

    name: str
    vllm_executable: str
    version: str | None
    error: str | None


CacheSource = Literal["HF_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME", "default"]


class CachedRevision(BaseModel):
    commit: str
    refs: list[str] = Field(description='Refs pointing at this commit, such as "main".')
    last_modified: datetime


class CachedModel(BaseModel):
    repo_id: str
    size_bytes: int = Field(description="On-disk size, counting files shared by revisions once.")
    last_modified: datetime
    revisions: list[CachedRevision]
