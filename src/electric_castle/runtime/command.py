"""Build the ``vllm serve`` command line and the clean environment it runs in."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence

from electric_castle.config import RuntimeProfile, reserved_env_keys

# Flags whose values the manager decides; accepting them from users would break placement,
# port allocation or process supervision.
MANAGER_OWNED_FLAGS = frozenset(
    {
        "--host",
        "--port",
        "--model",
        "--gpu-memory-utilization",
        "--tensor-parallel-size",
        "-tp",
        "--distributed-executor-backend",
    }
)

# Variables copied from the manager's environment; everything else is dropped so the
# manager's virtualenv never leaks into vLLM's.
INHERITED_ENV = ("HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "TMPDIR")

SYSTEM_PATH = ("/usr/local/bin", "/usr/bin", "/bin")


class CommandError(ValueError):
    """Invalid user-supplied arguments or environment."""


def owned_flags_in(args: Sequence[str]) -> list[str]:
    found = []
    for arg in args:
        name = arg.split("=", 1)[0]
        if name in MANAGER_OWNED_FLAGS:
            found.append(name)
    return found


def build_vllm_argv(
    executable: str,
    *,
    model: str,
    host: str,
    port: int,
    gpu_memory_utilization: float,
    tensor_parallel_size: int,
    served_model_name: str | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    if owned := owned_flags_in(extra_args):
        raise CommandError(f"flags managed by electric_castle: {', '.join(sorted(set(owned)))}")
    if not 0 < gpu_memory_utilization <= 1:
        raise CommandError("gpu_memory_utilization must be in (0, 1]")
    if tensor_parallel_size < 1:
        raise CommandError("tensor_parallel_size must be >= 1")

    argv = [
        executable,
        "serve",
        model,
        "--host",
        host,
        "--port",
        str(port),
        "--gpu-memory-utilization",
        str(round(gpu_memory_utilization, 4)),
        "--tensor-parallel-size",
        str(tensor_parallel_size),
        # Ray would start daemons outside the process group, escaping supervision.
        "--distributed-executor-backend",
        "mp",
    ]
    if served_model_name:
        argv += ["--served-model-name", served_model_name]
    return argv + list(extra_args)


def build_env(
    profile: RuntimeProfile,
    *,
    visibility_env: Mapping[str, str],
    extra_env: Mapping[str, str] | None = None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Layering, later wins: inherited allowlist, PATH, profile env, extra env, GPU visibility."""
    extra = dict(extra_env or {})
    if reserved := reserved_env_keys(extra):
        raise CommandError(f"reserved environment keys: {', '.join(reserved)}")

    source = os.environ if base_env is None else base_env
    env = {k: source[k] for k in INHERITED_ENV if k in source}
    env["PATH"] = os.pathsep.join([str(profile.vllm_executable.parent), *SYSTEM_PATH])
    env["PYTHONUNBUFFERED"] = "1"
    env.update(profile.env)
    env.update(extra)
    env.update(visibility_env)
    return env
