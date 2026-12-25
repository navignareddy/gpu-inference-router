"""The event log and its live viewers."""
import asyncio
import json

from router.events import EventLog, Subscription


def test_a_late_viewer_gets_the_header_and_unfinished_requests(tmp_path):
    async def go():
        log = EventLog(tmp_path / "log.jsonl", engine="fake", mode="static")
        for id in ("r1", "r2"):
            log.emit("arrive", id)
        log.emit("worker_up", gpu=0)
        log.emit("finish", "r1")
        log.emit("dispatch", "r2", gpu=1)
        log.emit("recover", "r2", gpu=1)
        sub = log.subscribe()
        log.emit("dispatch", "r2")
        got = [json.loads(line) for line in await sub.batch()]
        assert [(e["type"], e.get("id")) for e in got] == [("start", None), ("worker_up", None), ("arrive", "r2"), ("dispatch", "r2")]
        log.close()
        assert await sub.batch() == []
        assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 8
    asyncio.run(go())


def test_a_viewer_that_falls_behind_is_cut_off(monkeypatch):
    async def go():
        monkeypatch.setattr(Subscription, "LIMIT", 5)
        log = EventLog()
        sub = log.subscribe()
        for _ in range(10):
            log.emit("token", "r1")
        assert sub.closed and not log._subscribers
    asyncio.run(go())
