"""Application settings.

Sources, highest precedence first: explicit keyword arguments, ``EC_``-prefixed environment
variables (``__`` separates nested keys), a TOML file, built-in defaults.
"""

from __future__ import annotations

import os
import re
import socket
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

from electric_castle.domain.specs import HealthPolicy, RestartPolicy, reserved_env_keys
from electric_castle.security import TOKEN_RE

CONFIG_FILE_ENV = "EC_CONFIG_FILE"
DEFAULT_CONFIG_FILE = Path("electric_castle.toml")


class ConfigError(Exception):
    """Raised when the configuration cannot be loaded."""


class ServerSettings(BaseModel):
    model_config = {"extra": "forbid"}

    host: str = "0.0.0.0"
    port: int = Field(default=8800, ge=1, le=65535)
    openapi_enabled: bool = True
    openapi_require_auth: bool = False


class LoggingSettings(BaseModel):
    model_config = {"extra": "forbid"}

    level: Literal["debug", "info", "warning", "error"] = "info"
    format: Literal["json", "console"] = "json"


class DatabaseSettings(BaseModel):
    model_config = {"extra": "forbid"}

    url: str = ""
    auto_migrate: bool = True
    event_retention_days: float = Field(default=30.0, ge=0, description="0 keeps events forever.")


class FakeMigSliceSettings(BaseModel):
    model_config = {"extra": "forbid"}

    profile: str = Field(min_length=1, max_length=32)
    memory_gib: float = Field(gt=0)


class FakeDeviceSettings(BaseModel):
    model_config = {"extra": "forbid"}

    name: str = "Fake GPU 80GB"
    memory_gib: float = Field(default=80.0, gt=0)
    mig_slices: list[FakeMigSliceSettings] = Field(default_factory=list)

    @model_validator(mode="after")
    def _slices_fit(self) -> Self:
        if sum(s.memory_gib for s in self.mig_slices) > self.memory_gib:
            raise ValueError("MIG slices exceed the device memory")
        return self


class GpuSettings(BaseModel):
    model_config = {"extra": "forbid"}

    provider: Literal["auto", "apple", "nvidia", "amd", "fake"] = "auto"
    sample_interval_s: float = Field(default=5.0, gt=0)
    inventory_resync_s: float = Field(
        default=60.0, ge=0, description="Re-enumerate devices this often; 0 disables."
    )
    amd_visibility: Literal["hip", "rocr"] = "hip"
    fake_devices: list[FakeDeviceSettings] = Field(
        default_factory=lambda: [FakeDeviceSettings(), FakeDeviceSettings()]
    )
    headroom_fraction: float = Field(default=0.05, ge=0, lt=0.5)
    per_instance_overhead_mib: int = Field(default=512, ge=0)
    whole_gpu_utilization: float = Field(default=0.90, gt=0, le=1)
    free_memory_margin_mib: int = Field(default=256, ge=0)


class AuthSettings(BaseModel):
    model_config = {"extra": "forbid"}

    enabled: bool = True
    bootstrap_keys: list[SecretStr] = Field(
        default_factory=list, description="Full tokens accepted with admin scope."
    )
    metrics_require_auth: bool = False

    @field_validator("bootstrap_keys")
    @classmethod
    def _token_format(cls, value: list[SecretStr]) -> list[SecretStr]:
        for key in value:
            if not TOKEN_RE.match(key.get_secret_value()):
                raise ValueError("bootstrap keys must look like ec_<8 hex>_<secret>")
        return value


class MetricsSettings(BaseModel):
    model_config = {"extra": "forbid"}

    interval_s: float = Field(default=5.0, gt=0)
    scrape_timeout_s: float = Field(default=2.0, gt=0)


class SupervisionSettings(BaseModel):
    """Node-wide limits that keep many failing instances from overwhelming the host."""

    model_config = {"extra": "forbid"}

    max_concurrent_starts: int = Field(default=4, ge=1)
    storm_restarts: int = Field(default=20, ge=1)
    storm_window_s: float = Field(default=300.0, gt=0)
    storm_backoff_s: float = Field(default=300.0, gt=0)


class PortsSettings(BaseModel):
    model_config = {"extra": "forbid"}

    range_start: int = Field(default=8100, ge=1, le=65535)
    range_end: int = Field(default=8199, ge=1, le=65535)

    @model_validator(mode="after")
    def _ordered(self) -> PortsSettings:
        if self.range_start > self.range_end:
            raise ValueError("range_start must not exceed range_end")
        return self


PROFILE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class RuntimeProfile(BaseModel):
    """A vLLM installation, usually its own virtualenv."""

    model_config = {"extra": "forbid"}

    vllm_executable: Path
    env: dict[str, str] = Field(default_factory=dict)

    @field_validator("vllm_executable")
    @classmethod
    def _expand_executable(cls, value: Path) -> Path:
        return value.expanduser()

    @field_validator("env")
    @classmethod
    def _no_reserved_env(cls, value: dict[str, str]) -> dict[str, str]:
        if reserved := reserved_env_keys(value):
            raise ValueError(f"reserved environment keys: {', '.join(reserved)}")
        return value


class RuntimeSettings(BaseModel):
    model_config = {"extra": "forbid"}

    backend: Literal["subprocess"] = "subprocess"
    instance_bind_host: str = "127.0.0.1"
    stop_grace_s: float = Field(default=30.0, ge=0)
    log_retention_runs: int = Field(default=5, ge=1)
    orphan_policy: Literal["kill", "adopt", "ignore"] = "kill"
    gpu_release_timeout_s: float = Field(default=30.0, ge=0)
    log_max_bytes: int = Field(default=100 * 1024 * 1024, ge=4096)
    profiles: dict[str, RuntimeProfile] = Field(default_factory=dict)

    @field_validator("profiles")
    @classmethod
    def _profile_names(cls, value: dict[str, RuntimeProfile]) -> dict[str, RuntimeProfile]:
        for name in value:
            if not PROFILE_NAME_RE.match(name):
                raise ValueError(f"invalid profile name {name!r}")
        return value


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="EC_",
        env_nested_delimiter="__",
        extra="forbid",
    )

    data_dir: Path = Path("~/.local/share/electric_castle")
    node_name: str = Field(default_factory=socket.gethostname, min_length=1, max_length=255)
    server: ServerSettings = ServerSettings()
    logging: LoggingSettings = LoggingSettings()
    database: DatabaseSettings = DatabaseSettings()
    gpu: GpuSettings = GpuSettings()
    auth: AuthSettings = AuthSettings()
    ports: PortsSettings = PortsSettings()
    health: HealthPolicy = HealthPolicy()
    restart: RestartPolicy = RestartPolicy()
    metrics: MetricsSettings = MetricsSettings()
    supervision: SupervisionSettings = SupervisionSettings()
    runtime: RuntimeSettings = RuntimeSettings()

    @property
    def instances_dir(self) -> Path:
        return self.data_dir / "instances"

    @field_validator("data_dir")
    @classmethod
    def _expand_data_dir(cls, value: Path) -> Path:
        return value.expanduser()

    @property
    def database_url(self) -> str:
        """Configured database URL, or a SQLite file inside ``data_dir``."""
        if self.database.url:
            return self.database.url
        return f"sqlite+aiosqlite:///{self.data_dir / 'ec.db'}"

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings, env_settings, TomlConfigSettingsSource(settings_cls))


def resolve_config_file(config_file: Path | None = None) -> tuple[Path, bool]:
    """Return the TOML path to read and whether it was requested explicitly."""
    if config_file is not None:
        return config_file.expanduser(), True
    from_env = os.environ.get(CONFIG_FILE_ENV)
    if from_env:
        return Path(from_env).expanduser(), True
    return DEFAULT_CONFIG_FILE, False


def load_settings(config_file: Path | None = None) -> Settings:
    """Load settings, reading the TOML file from ``config_file``, ``EC_CONFIG_FILE`` or the CWD.

    An explicitly requested file must exist; the default file is optional.
    """
    path, explicit = resolve_config_file(config_file)
    if explicit and not path.is_file():
        raise ConfigError(f"configuration file not found: {path}")

    bound: type[Settings] = type(
        "Settings",
        (Settings,),
        {"model_config": SettingsConfigDict(**{**Settings.model_config, "toml_file": path})},
    )
    return bound()
