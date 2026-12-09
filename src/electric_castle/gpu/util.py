"""Shared helpers for vendor GPU providers."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def call_optional(
    fn: Callable[..., T],
    *args: object,
    ignore: type[BaseException] | tuple[type[BaseException], ...] = Exception,
) -> T | None:
    """Call ``fn(*args)``; return ``None`` when it raises an ignored exception."""
    try:
        return fn(*args)
    except ignore:
        return None
