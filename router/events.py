"""The event log. The live UI, the metrics and the benchmarks all read these events.

Each event is one JSON line. `t` is milliseconds since the router started.
Prompts, answers and photos are never written to the log.
"""
import asyncio
import json
import time
from collections import deque
from datetime import datetime, timezone

# Every request that arrives ends with exactly one of these.
TERMINAL = {"finish", "cancel", "error"}


class EventLog:
    def __init__(self, path=None, **about):
        self._t0 = time.monotonic()
        self._file = open(path, "w", buffering=1, encoding="utf-8") if path else None
        self._subscribers = set()
        self._listeners = []
        self._open = {}  # unfinished request -> its lines except tokens, for late joiners
        self._gpus = {}  # gpu -> its last up or down line
        self.header = self._line(
            {"t": 0, "type": "start", "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **about}
        )
        self._write(self.header)

    def now(self):
        return (time.monotonic() - self._t0) * 1000

    def listen(self, fn):
        """Call fn(event) for every event, in order."""
        self._listeners.append(fn)

    def emit(self, type, id=None, **fields):
        event = {"t": round(self.now(), 2), "type": type, "id": id, **fields}
        line = self._line(event)
        self._write(line)
        if type in TERMINAL:
            self._open.pop(id, None)
        elif type.startswith("worker_"):
            self._gpus[fields["gpu"]] = line
        elif type == "arrive":
            self._open[id] = [line]
        elif type in ("preempt", "recover"):
            del self._open[id][1:]  # back in the queue, so where it ran no longer matters
        elif type in ("dispatch", "grow"):
            self._open[id].append(line)
        for fn in self._listeners:
            fn(event)
        for sub in list(self._subscribers):
            sub.push(line)
        return event

    def subscribe(self):
        """A stream of lines that starts with the header and every unfinished request."""
        sub = Subscription(self)
        sub.push(self.header)
        for lines in [self._gpus.values(), *self._open.values()]:
            for line in lines:
                sub.push(line)
        self._subscribers.add(sub)
        return sub

    def drop(self, sub):
        self._subscribers.discard(sub)

    def close(self):
        for sub in list(self._subscribers):
            sub.close()
        if self._file:
            self._file.close()
            self._file = None

    def _write(self, line):
        if self._file:
            self._file.write(line + "\n")

    @staticmethod
    def _line(event):
        return json.dumps(event, separators=(",", ":"))


class Subscription:
    LIMIT = 10_000

    def __init__(self, log):
        self._log = log
        self._lines = deque()
        self._ready = asyncio.Event()
        self.closed = False

    def push(self, line):
        # A reader this far behind is cut off. It reconnects and starts from a fresh snapshot.
        if len(self._lines) >= self.LIMIT:
            self.close()
            return
        self._lines.append(line)
        self._ready.set()

    def close(self):
        self.closed = True
        self._log.drop(self)
        self._ready.set()

    async def batch(self):
        """Wait for at least one line, then return all that are ready. Empty means closed."""
        while not self._lines and not self.closed:
            self._ready.clear()
            await self._ready.wait()
        lines = list(self._lines)
        self._lines.clear()
        return lines
