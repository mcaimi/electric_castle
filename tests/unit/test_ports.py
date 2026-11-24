from __future__ import annotations

import pytest

from electric_castle.controller.ports import NoPortAvailable, allocate_port


async def test_lowest_free_port() -> None:
    busy = {8101}

    async def is_free(port: int) -> bool:
        return port not in busy

    assert await allocate_port(8100, 8105, [8100], is_free) == 8102


async def test_exhausted() -> None:
    async def is_free(port: int) -> bool:
        return True

    with pytest.raises(NoPortAvailable, match="8100-8101"):
        await allocate_port(8100, 8101, [8100, 8101], is_free)
