"""Fallback placement protocol for ``RouterClient``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from kvpool._native import RouteRequest


@runtime_checkable
class Fallback(Protocol):
    """Chooses a replica when no router answers in time.

    ``RouterClient`` calls these from its own threads; implementations must be
    thread-safe and fast. ``LeastInflight`` and ``Random`` are built in.
    """

    def pick(self, request: RouteRequest, candidates: Sequence[str]) -> str | None:
        """A replica name from ``candidates``, or None to fail the route."""
        ...

    def started(self, id: str, replica: str) -> None: ...

    def finished(self, id: str) -> None: ...
