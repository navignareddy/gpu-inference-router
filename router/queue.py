"""Requests and the waiting line. Order is first come, first served until week 7 adds deadlines."""
import asyncio
import itertools
from dataclasses import dataclass, field
from typing import Any, Optional

# Milliseconds until the first token, or the photo label, is due.
DEADLINES = {"interactive": 500, "standard": 2000, "batch": 15000}


class QueueFull(Exception):
    pass


@dataclass(eq=False)
class Request:
    kind: str  # "chat" or "photo"
    app: str
    priority: str
    payload: Any  # an engine Chat, or the photo's bytes
    id: str = ""
    arrived: float = 0
    first: Optional[float] = None
    tokens: int = 0
    batch: int = 0  # how many shared the GPU when it started
    state: str = "new"  # queued, running, finished, cancelled, failed
    out: asyncio.Queue = field(default_factory=asyncio.Queue)

    @property
    def live(self):
        return self.state in ("queued", "running")


class RequestQueue:
    def __init__(self, log, limit=60, app_limit=30):
        self.log = log
        self.limit = limit
        self.app_limit = app_limit
        self._waiting = []
        self._ids = itertools.count(1)
        self._changed = asyncio.Event()

    def __len__(self):
        return len(self._waiting)

    def add(self, r):
        r.id = f"r{next(self._ids)}"
        about = dict(app=r.app, kind=r.kind, priority=r.priority)
        reason = None
        if len(self._waiting) >= self.limit:
            reason = "queue_full"
        elif sum(w.app == r.app for w in self._waiting) >= self.app_limit:
            reason = "app_limit"
        if reason:
            self.log.emit("reject", r.id, reason=reason, **about)
            raise QueueFull(reason)
        r.state = "queued"
        r.arrived = self.log.emit("arrive", r.id, due_ms=DEADLINES[r.priority], **about)["t"]
        self._waiting.append(r)
        self._changed.set()

    def count(self, kind):
        return sum(r.kind == kind for r in self._waiting)

    def oldest(self, kind):
        return next((r for r in self._waiting if r.kind == kind), None)

    def take(self, n, kind=None):
        """Remove and return up to n requests in arrival order."""
        taken = [r for r in self._waiting if kind in (None, r.kind)][:n]
        self._waiting = [r for r in self._waiting if r not in taken]
        return taken

    def cancel(self, r):
        """Safe to call at any time. A running request is dropped before the next model step."""
        if not r.live:
            return
        if r in self._waiting:
            self._waiting.remove(r)
        r.state = "cancelled"
        self.log.emit("cancel", r.id, tokens=r.tokens)

    async def wait(self, timeout_ms=None):
        """Sleep until a request arrives or the timeout passes. Call it right after finding no work."""
        self._changed.clear()
        try:
            await asyncio.wait_for(self._changed.wait(), None if timeout_ms is None else timeout_ms / 1000)
        except asyncio.TimeoutError:
            pass
