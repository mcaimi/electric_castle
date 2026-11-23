"""Inspect configured vLLM installations."""

from __future__ import annotations

import os
import subprocess

from pydantic import BaseModel

from electric_castle.config import RuntimeProfile
from electric_castle.runtime.command import build_env

VERSION_TIMEOUT_S = 120.0


class ProfileStatus(BaseModel):
    name: str
    vllm_executable: str
    version: str | None
    error: str | None


def probe_profile(name: str, profile: RuntimeProfile) -> ProfileStatus:
    """Run ``vllm --version`` in the profile's environment (blocking; may take seconds)."""
    exe = profile.vllm_executable

    def status(version: str | None = None, error: str | None = None) -> ProfileStatus:
        return ProfileStatus(name=name, vllm_executable=str(exe), version=version, error=error)

    if not exe.is_file():
        return status(error="executable not found")
    if not os.access(exe, os.X_OK):
        return status(error="executable is not executable")
    try:
        result = subprocess.run(
            [str(exe), "--version"],
            env=build_env(profile, visibility_env={}),
            capture_output=True,
            text=True,
            timeout=VERSION_TIMEOUT_S,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return status(error=f"'--version' timed out after {VERSION_TIMEOUT_S:.0f}s")
    except OSError as exc:
        return status(error=str(exc))
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        return status(error=f"exit code {result.returncode}: {detail[-1] if detail else ''}")
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return status(version=lines[-1] if lines else None)
