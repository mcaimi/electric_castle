"""Application settings.

Sources, highest precedence first: explicit keyword arguments, ``EC_``-prefixed environment
variables (``__`` separates nested keys), a TOML file, built-in defaults.
"""

from __future__ import annotations

import os
import re
import socket
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

CONFIG_FILE_ENV = "EC_CONFIG_FILE"
DEFAULT_CONFIG_FILE = Path("electric_castle.toml")


class ConfigError(Exception):
    """Raised when the configuration cannot be loaded."""


class ServerSettings(BaseModel):
    model_config = {"extra": "forbid"}

    host: str = "0.0.0.0"
    port: int = Field(default=8800, ge=1, le=65535)
    openapi_enabled: bool = True


class LoggingSettings(BaseModel):
    model_config = {"extra": "forbid"}

    level: Literal["debug", "info", "warning", "error"] = "info"
    format: Literal["json", "console"] = "json"


class DatabaseSettings(BaseModel):
    model_config = {"extra": "forbid"}

    url: str = ""
    auto_migrate: bool = True


class FakeDeviceSettings(BaseModel):
    model_config = {"extra": "forbid"}

    name: str = "Fake GPU 80GB"
    memory_gib: float = Field(default=80.0, gt=0)


class GpuSettings(BaseModel):
    model_config = {"extra": "forbid"}

    provider: Literal["auto", "nvidia", "amd", "fake"] = "auto"
    sample_interval_s: float = Field(default=5.0, gt=0)
    amd_visibility: Literal["hip", "rocr"] = "hip"
    fake_devices: list[FakeDeviceSettings] = Field(
        default_factory=lambda: [FakeDeviceSettings(), FakeDeviceSettings()]
    )


# Environment keys the manager controls; profiles and instance specs may not set them.
RESERVED_ENV_PREFIXES = ("EC_",)
RESERVED_ENV_KEYS = frozenset(
    {
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
    }
)

PROFILE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def reserved_env_keys(env: dict[str, str]) -> list[str]:
    return sorted(k for k in env if k in RESERVED_ENV_KEYS or k.startswith(RESERVED_ENV_PREFIXES))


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
