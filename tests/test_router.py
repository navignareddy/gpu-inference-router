"""Rules of the queue and the worker, on an engine that only moves when the test says so."""
import asyncio
import json

import pytest

from router.engine import FakeEngine
from router.events import TERMINAL, EventLog, Subscription
from router.queue import QueueFull, Request, RequestQueue
from router.worker import Worker


class StepEngine(FakeEngine):
    """Records every model step and blocks in it until the test calls step()."""

    def __init__(self):
        super().__init__()
        self.calls, self.gate, self.fail = [], asyncio.Semaphore(0), False

    async def classify(self, photos):
        self.calls.append(("photo", len(photos)))
        return await super().classify(photos)

    async def chat_step(self, chats, slots):
        self.calls.append(("chat", len(chats), slots))
        return await super().chat_step(chats, slots)

    async def _work(self, ms):
        await self.gate.acquire()
        if self.fail:
            self.fail = False
            raise RuntimeError("boom")


class Rig:
    def __init__(self, mode="static", **kw):
        self.log, self.engine, self.events = EventLog(engine="fake", mode=mode), StepEngine(), []
        self.log.listen(self.events.append)
        self.queue = RequestQueue(self.log)
        self.worker = Worker(self.engine, self.queue, self.log, mode=mode, **kw)

    def photo(self, app="shop"):
        return self._add(Request("photo", app, "interactive", b"x"))

    def chat(self, tokens=2, app="shop", prompt="hello"):
        return self._add(Request("chat", app, "standard", self.engine.new_chat(prompt, tokens)))

    def _add(self, r):
        self.queue.add(r)
        return r

    async def settle(self):
        for _ in range(20):
            await asyncio.sleep(0)

    async def step(self, n=1):
        for _ in range(n):
            self.engine.gate.release()
            await self.settle()


def rig_test(mode="static", **kw):
    """Run an async test body with a rig whose worker starts when the body calls start()."""
    def wrap(body):
        def test():
            async def go():
                rig, tasks = Rig(mode, **kw), []

                async def start():
                    tasks.append(asyncio.create_task(rig.worker.run()))
                    await rig.settle()

                rig.start = start
                try:
                    await body(rig)
                    assert not any(t.done() for t in tasks), "the worker stopped"
                finally:
                    for t in tasks:
                        t.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
            asyncio.run(go())
        test.__name__ = body.__name__
        return test
    return wrap


@rig_test()
async def test_photos_leave_in_groups_of_eight(rig):
    photos = [rig.photo() for _ in range(10)]
    await rig.start()
    assert rig.engine.calls == [("photo", 8)]
    await rig.step()
    assert [p.state for p in photos[:8]] == ["finished"] * 8
    assert not any(p.state == "finished" for p in photos[8:])


@rig_test(photo_wait_ms=40)
async def test_a_lone_photo_waits_for_company_then_leaves(rig):
    await rig.start()
    rig.photo()
    await rig.settle()
    assert rig.engine.calls == []
    await asyncio.sleep(0.08)
    assert rig.engine.calls == [("photo", 1)]


@rig_test("naive")
async def test_naive_runs_one_at_a_time_in_order(rig):
    a, b, c = rig.photo(), rig.chat(tokens=2), rig.photo()
    await rig.start()
    await rig.step(4)
    assert rig.engine.calls == [("photo", 1), ("chat", 1, 1), ("chat", 1, 1), ("photo", 1)]
    assert [e["id"] for e in rig.events if e["type"] == "finish"] == [a.id, b.id, c.id]


@rig_test()
async def test_a_chat_batch_is_closed_and_pays_for_finished_rows(rig):
    rig.chat(tokens=1)
    rig.chat(tokens=3)
    await rig.start()
    late = rig.chat(tokens=1)
    await rig.step(2)
    assert late.state == "queued"
    await rig.step(2)
    assert rig.engine.calls[:4] == [("chat", 2, 2), ("chat", 1, 2), ("chat", 1, 2), ("chat", 1, 1)]
    assert late.state == "finished"


@rig_test("continuous")
async def test_continuous_chats_join_and_leave_after_every_step(rig):
    short, long = rig.chat(tokens=1), rig.chat(tokens=4)
    await rig.start()
    late = rig.chat(tokens=1)
    await rig.step(2)
    assert (short.state, late.state, long.state) == ("finished", "finished", "running")
    assert late.batch == 2
    await rig.step(2)
    assert rig.engine.calls == [("chat", 2, 2), ("chat", 2, 2), ("chat", 1, 1), ("chat", 1, 1)]


@rig_test("continuous", chat_batch=2)
async def test_continuous_never_exceeds_its_batch_size(rig):
    for _ in range(5):
        rig.chat(tokens=3)
    await rig.start()
    await rig.step(12)
    assert max(c[1] for c in rig.engine.calls) == 2
    assert len(rig.queue) == 0


@rig_test(photo_wait_ms=0)
async def test_photos_and_chats_take_turns(rig):
    rig.chat(tokens=3)
    for _ in range(20):
        rig.photo()
    await rig.start()
    await rig.step(5)
    assert [c[0] for c in rig.engine.calls[:6]] == ["photo", "chat", "photo", "chat", "photo", "chat"]


@rig_test()
async def test_long_prompts_are_read_in_chunks(rig):
    r = rig.chat(tokens=1, prompt="x" * 4 * 600)
    await rig.start()
    await rig.step(2)
    assert r.tokens == 0
    await rig.step()
    assert r.state == "finished"


@rig_test()
async def test_cancel_while_queued_and_while_running(rig):
    running, other = rig.chat(tokens=5), rig.chat(tokens=5)
    await rig.start()
    queued = rig.chat()
    rig.queue.cancel(queued)
    rig.queue.cancel(running)
    rig.queue.cancel(running)
    await rig.step(5)
    assert len(rig.queue) == 0 and other.state == "finished" and running.tokens == 0
    assert [e["id"] for e in rig.events if e["type"] == "cancel"] == [queued.id, running.id]
    assert rig.engine.calls[1] == ("chat", 1, 2)


@rig_test()
async def test_a_failed_step_fails_only_its_batch(rig):
    bad = rig.chat()
    await rig.start()
    good = rig.chat(tokens=1)
    rig.engine.fail = True
    await rig.step(2)
    assert (bad.state, good.state) == ("failed", "finished")
    assert "error" in bad.out.get_nowait()


@rig_test()
async def test_queue_limits(rig):
    for _ in range(30):
        rig.photo("shop")
    with pytest.raises(QueueFull, match="app_limit"):
        rig.photo("shop")
    for _ in range(30):
        rig.photo("support")
    with pytest.raises(QueueFull, match="queue_full"):
        rig.photo("catalog")


@rig_test()
async def test_every_arrival_ends_exactly_once(rig):
    rs = [rig.chat(tokens=i % 4 + 1) if i % 3 else rig.photo() for i in range(24)]
    await rig.start()
    for i in range(60):
        if i % 7 == 0:
            rig.queue.cancel(rs[i % 24])
        await rig.step()
    await asyncio.sleep(0.03)
    await rig.step(5)
    ends = [e["id"] for e in rig.events if e["type"] in TERMINAL]
    assert sorted(ends) == sorted(r.id for r in rs)
    for r in rs:  # tokens are numbered from 0 with no gaps
        ns = [e["n"] for e in rig.events if e["id"] == r.id and "token" in e["type"]]
        assert ns == list(range(len(ns)))


def test_a_late_viewer_gets_the_header_and_unfinished_requests(tmp_path):
    async def go():
        log = EventLog(tmp_path / "log.jsonl", engine="fake", mode="static")
        for id in ("r1", "r2"):
            log.emit("arrive", id)
        log.emit("finish", "r1")
        sub = log.subscribe()
        log.emit("dispatch", "r2")
        got = [json.loads(line) for line in await sub.batch()]
        assert [(e["type"], e.get("id")) for e in got] == [("start", None), ("arrive", "r2"), ("dispatch", "r2")]
        log.close()
        assert await sub.batch() == []
        assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 5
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
