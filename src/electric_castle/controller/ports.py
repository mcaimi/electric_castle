"""Port allocation for instance endpoints."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable


class NoPortAvailable(Exception):
    pass


async def allocate_port(
    range_start: int,
    range_end: int,
    assigned: Iterable[int],
    is_free: Callable[[int], Awaitable[bool]],
) -> int:
    """Lowest port in the range that no instance holds and nothing on the host is bound to."""
    taken = set(assigned)
    for port in range(range_start, range_end + 1):
        if port not in taken and await is_free(port):
            return port
    raise NoPortAvailable(f"no free port in {range_start}-{range_end}")
