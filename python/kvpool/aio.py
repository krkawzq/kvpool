"""asyncio wrappers for blocking native calls."""

from __future__ import annotations

import asyncio

from kvpool._native import CacheSession, RouteDecision, RouteRequest, RouterClient, Wakeup


async def route(client: RouterClient, request: RouteRequest) -> RouteDecision:
    """``client.route`` on the default executor (the native call releases the GIL)."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, client.route, request)


async def wakeups(session: CacheSession) -> list[Wakeup]:
    """Waits until ``session.wakeup_fd`` is readable, then drains it."""
    pending = session.drain_wakeups()
    if pending:
        return pending
    loop = asyncio.get_running_loop()
    ready: asyncio.Future[None] = loop.create_future()
    fd = session.wakeup_fd

    def on_readable() -> None:
        if not ready.done():
            ready.set_result(None)

    loop.add_reader(fd, on_readable)
    try:
        while True:
            await ready
            drained = session.drain_wakeups()
            if drained:
                return drained
            ready = loop.create_future()
    finally:
        loop.remove_reader(fd)


__all__ = ["route", "wakeups"]
