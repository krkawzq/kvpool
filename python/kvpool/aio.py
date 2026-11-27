"""asyncio wrappers for blocking native calls."""

from __future__ import annotations

from kvpool._native import CacheSession, RouteDecision, RouteRequest, RouterClient, Wakeup


async def route(client: RouterClient, request: RouteRequest) -> RouteDecision:
    """``client.route`` on the default executor (the native call releases the GIL)."""
    raise NotImplementedError("package E")


async def wakeups(session: CacheSession) -> list[Wakeup]:
    """Waits until ``session.wakeup_fd`` is readable, then drains it."""
    raise NotImplementedError("package E")


__all__ = ["route", "wakeups"]
