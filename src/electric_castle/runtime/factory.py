"""Select the runtime backend from settings."""

from __future__ import annotations

from electric_castle.config import Settings
from electric_castle.runtime.base import RuntimeBackend
from electric_castle.runtime.subprocess import SubprocessBackend


def create_backend(settings: Settings) -> RuntimeBackend:
    match settings.runtime.backend:
        case "subprocess":
            return SubprocessBackend(settings.instances_dir, settings.runtime.log_retention_runs)
