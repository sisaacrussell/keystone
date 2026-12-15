import asyncio

import pytest


@pytest.fixture
async def advance_clock(monkeypatch):
    """Freeze the event loop clock and run due timers when the test advances it."""
    loop = asyncio.get_running_loop()
    now = loop.time()
    monkeypatch.setattr(loop, "time", lambda: now)

    async def advance(seconds):
        nonlocal now
        now += seconds
        tick = loop.create_future()
        loop.call_at(now, tick.set_result, None)
        await tick

    return advance
