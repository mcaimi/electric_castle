"""Run instances as local child processes, each in its own session and process group."""

from electric_castle.runtime.subprocess.backend import SubprocessBackend
from electric_castle.runtime.subprocess.logs import tail_lines

__all__ = ["SubprocessBackend", "tail_lines"]
