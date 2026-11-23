"""Manager and REST API for vLLM instances on shared GPUs."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("electric-castle")
except PackageNotFoundError:  # pragma: no cover - only when running from an uninstalled tree
    __version__ = "0.0.0"

__all__ = ["__version__"]
