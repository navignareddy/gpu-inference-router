"""The scheduling rules, with a clock the test controls and no waiting."""
import random
from collections import Counter

import pytest

from router.engine import FakeFront
from router.events import TERMINAL, EventLog
from router.scheduler import FAIR_GAP, MODES, BlockPool, Refused, Request, Scheduler, TooLong


class Bench:
    """A scheduler whose GPUs finish a step only when the test calls step()."""

    def __init__(self, mode="deadline", gpus=1, blocks=128, **kw):
        self.time, self.events, self.reads = 0.0, [], []
        self.log = EventLog()
        self.log.now = lambda: self.time
        self.log.listen(self.events.append)
        self.front = FakeFront()
        self.s = Scheduler(self.log, self.front, gpus=gpus, blocks=blocks, mode=mode, **kw)
        for g in self.s.gpus:
            self.s.gpu_up(g)

    def chat(self, tokens=4, prompt=10, app="shop", priority="standard"):
        return self._add("chat", app, priority, self.front.new_chat("x" * 4 * prompt, tokens))

    def photo(self, app="shop", priority="interactive"):
        return self._add("photo", app, priority, b"x")

    def _add(self, kind, app, priority, payload):
        r = Request(kind, app, priority, payload)
        self.s.add(r)
        return r

    def begin(self, g=0):
        """Start a step the way a worker does. Returns a function that ends it."""
        g = self.s.gpus[g]
        if self.s.photo_wait(g) == 0:
            plan = self.s.take_photos(g)
            self.reads.append(("photo", len(plan)))

            def end():
                g.photos_running = []
                self.s.photo_results(plan, [("mug", 0.9)] * len(plan))
        else:
            plan = self.s.plan_chats(g)
            self.reads.append(("chat", len(plan)))
            end = lambda: self.s.chat_results(g, plan, [0] * len(plan))
        return end

    def step(self, n=1, g=0, ms=20):
        for _ in range(n):
            end = self.begin(g)
            self.time += ms
            end()

    def check(self):
        """No block is lost, shared, or held by a request that isn't on that GPU."""
        for g in self.s.gpus:
            held = [b for r in g.chats for b in r.blocks]
            assert len(held) == len(set(held)) == g.pool.used
            assert sorted(held + g.pool._free) == list(range(g.pool.size))
            assert all(r.gpu is g for r in g.chats + g.photos + g.photos_running)
        for r in self.s.queue:
            assert r.state == "queued" and r.gpu is None and not r.blocks and r.fed == 0

    def ended(self):
        return [e["id"] for e in self.events if e["type"] in TERMINAL]


def test_naive_runs_one_at_a_time_in_order():
    b = Bench("naive")
    a, c, d = b.photo(), b.chat(tokens=2), b.photo()
    b.step(4)
    assert b.reads == [("photo", 1), ("chat", 1), ("chat", 1), ("photo", 1)]
    assert b.ended() == [a.id, c.id, d.id]


def test_a_static_group_is_closed_and_pays_for_finished_rows():
    b = Bench("static")
    b.chat(tokens=1), b.chat(tokens=3)
    b.step()
    late = b.chat(tokens=1)
    b.step(2)
    assert late.tokens == 0 and b.reads == [("chat", 2)] * 3
    b.step()
    assert late.state == "finished" and b.reads[-1] == ("chat", 1)
    b.check()


def test_continuous_chats_join_and_leave_after_every_step():
    b = Bench("continuous")
    short, long = b.chat(tokens=1), b.chat(tokens=4)
    b.step()
    late = b.chat(tokens=1)
    b.step(3)
    assert b.reads == [("chat", 2), ("chat", 2), ("chat", 1), ("chat", 1)]
    assert {short.state, long.state, late.state} == {"finished"}


def test_paging_fits_more_chats_in_the_same_memory():
    running = {}
    for mode in ("continuous", "paged"):
        b = Bench(mode, blocks=64)
        for _ in range(16):
            b.chat(prompt=30)
        running[mode] = len(b.s.gpus[0].chats)
    assert running["continuous"] == 3  # each reserves (30 + 256) / 16 = 18 blocks
    assert running["paged"] == 16


def test_photos_leave_in_groups_of_eight_or_after_15_ms():
    b = Bench()
    for _ in range(10):
        b.photo()
    g = b.s.gpus[0]
    b.step(ms=5)
    assert b.reads == [("photo", 8)] and b.s.photo_wait(g) == 10
    b.time += 10
    b.step()
    assert b.reads[-1] == ("photo", 2) and b.s.photo_wait(g) is None


def test_nearest_deadline_goes_first():
    b = Bench(blocks=16)
    b.chat(prompt=200)  # fills the GPU
    slow, mid, fast = (b.chat(prompt=10, priority=p) for p in ("batch", "standard", "interactive"))
    assert b.s._next("chat") is fast
    b.s.cancel(fast)
    assert b.s._next("chat") is mid
    b.time = 2500  # mid is now late, and steps back behind anything due within 10 s
    fresh = b.chat(priority="standard")
    assert b.s._next("chat") is fresh
    b.s.cancel(fresh)
    assert b.s._next("chat") is mid  # 2000 + 10000 is still before slow's 15000


def test_an_app_far_ahead_waits_for_the_others():
    b = Bench(blocks=16)
    b.chat(prompt=200, app="other")
    hog = b.chat(app="hog", priority="interactive")
    quiet = b.chat(app="quiet", priority="batch")
    assert b.s._next("chat") is hog
    b.s.served["hog"] = b.s.served["quiet"] + FAIR_GAP + 1
    assert b.s._next("chat") is quiet


def test_an_idle_app_cannot_save_up_credit():
    b = Bench()
    b.chat(app="busy", tokens=200)
    b.step(50)
    assert b.s.served["busy"] > 100
    b.chat(app="new")
    assert b.s.served["new"] == b.s.served["busy"]


def test_urgent_work_pauses_less_urgent_work_only_when_time_is_short():
    b = Bench(blocks=24)
    low = b.chat(prompt=250, priority="batch", tokens=20)
    b.step(3)
    words = low.tokens
    urgent = b.chat(prompt=200, priority="interactive")
    assert urgent.state == "queued"
    b.time += 200
    b.s.dispatch()
    assert urgent.state == "running" and low.state == "queued" and low.pauses == 1
    b.check()
    b.step(4)
    assert urgent.state == "finished" and low.state == "running"
    b.step(30)
    ns = [e["n"] for e in b.events if e["id"] == low.id and "token" in e["type"]]
    assert low.state == "finished" and words > 0 and ns == list(range(20))


def test_when_memory_runs_out_the_least_urgent_newest_chat_is_paused():
    b = Bench("paged", blocks=8)
    old = b.chat(prompt=40, tokens=60, priority="standard")
    new = b.chat(prompt=10, tokens=60, priority="standard")
    b.step(60)
    assert new.pauses == 1 and old.pauses == 0 and old.state == "finished"
    b.step(70)
    assert new.state == "finished" and new.tokens == 60
    b.check()


def test_the_router_picks_the_least_loaded_gpu():
    b = Bench(gpus=2)
    chats = [b.chat(prompt=100) for _ in range(4)]
    assert [c.gpu.id for c in chats] == [0, 1, 0, 1]


def test_a_dead_gpus_work_moves_with_its_words():
    b = Bench(gpus=2)
    chats = [b.chat(tokens=10) for _ in range(4)]
    photo = b.photo()
    b.step(4)  # one of them is the photo
    end = b.begin(0)  # the crash comes in the middle of a step
    moved = [c for c in chats if c.gpu is b.s.gpus[0]]
    b.s.gpu_down(b.s.gpus[0])
    end()
    assert moved and all(c.gpu is b.s.gpus[1] and c.tokens == 3 for c in moved)
    b.check()
    b.step(15, g=1)
    assert all(c.state == "finished" and c.tokens == 10 for c in chats) and photo.live is False


def test_with_every_gpu_down_requests_wait_until_the_queue_is_full():
    b = Bench(gpus=2, limit=5)
    for g in b.s.gpus:
        b.s.gpu_down(g)
    waiting = [b.chat() for _ in range(5)]
    with pytest.raises(Refused, match="queue_full"):
        b.chat()
    b.s.gpu_up(b.s.gpus[1])
    assert all(c.state == "running" for c in waiting)


def test_one_app_cannot_fill_the_queue():
    b = Bench()
    b.s.gpu_down(b.s.gpus[0])
    for _ in range(30):
        b.photo("hog")
    with pytest.raises(Refused, match="app_limit"):
        b.photo("hog")
    b.photo("quiet")


def test_a_chat_that_can_never_fit_is_turned_away():
    b = Bench(blocks=8)
    with pytest.raises(TooLong):
        b.chat(prompt=125, tokens=4)
    b.chat(prompt=124, tokens=4)


def test_results_from_before_a_move_are_ignored():
    b = Bench()
    r = b.chat(tokens=5)
    end = b.begin()
    b.s.cancel(r)
    again = b.chat(tokens=5)  # likely gets the same blocks
    end()
    assert r.tokens == again.tokens == 0
    b.check()


def test_blocks():
    pool = BlockPool(4)
    a, c = (Request("chat", "x", "batch", None) for _ in range(2))
    pool.take(a, 3)
    with pytest.raises(ValueError):
        pool.take(c, 2)
    c.blocks = [a.blocks[0]]
    with pytest.raises(ValueError):
        pool.give_back(c)
    pool.give_back(a)
    assert pool.free == 4


@pytest.mark.parametrize("mode", MODES)
def test_ten_thousand_random_events_lose_nothing(mode):
    rng = random.Random(MODES.index(mode))
    b = Bench(mode, gpus=2, blocks=40)
    requests, running = [], {}
    for i in range(10_000):
        what, g = rng.random(), rng.randrange(2)
        gpu = b.s.gpus[g]
        if what < 0.25:
            try:
                kw = dict(app=rng.choice("abc"), priority=rng.choice(("interactive", "standard", "batch")))
                requests.append(b.photo(**kw) if rng.random() < 0.3 else
                                b.chat(tokens=rng.randint(1, 60), prompt=rng.randint(1, 300), **kw))
            except Refused:
                pass
        elif what < 0.27 and requests:
            b.s.cancel(rng.choice(requests[-20:]))
        elif what < 0.273 and gpu.up:
            b.s.gpu_down(gpu)
            running.pop(g, None)
        elif what < 0.29 and not gpu.up:
            b.s.gpu_up(gpu)
        elif gpu.up:  # begin a step on this GPU, or end the one in progress
            if g in running:
                running.pop(g)()
            else:
                running[g] = b.begin(g)
        b.time += rng.random() * 10
        b.check()
    for g in b.s.gpus:
        if not g.up:
            b.s.gpu_up(g)
    for end in running.values():
        end()
    for _ in range(20_000):
        if not any(r.live for r in requests):
            break
        for g in (0, 1):
            b.time += 15
            b.step(g=g)
    b.check()
    assert len(requests) > 300
    assert Counter(b.ended()) == Counter(r.id for r in requests)  # exactly one ending each
    assert all(g.pool.used == 0 for g in b.s.gpus)
    for r in requests:
        if r.state == "finished" and r.kind == "chat":
            assert r.tokens == r.payload.max_tokens


def test_a_request_that_is_already_late_pauses_nobody():
    b = Bench(blocks=24)
    low = b.chat(prompt=250, priority="batch", tokens=100)
    late = b.chat(prompt=200, priority="interactive")
    b.time = 501
    b.s.dispatch()
    assert low.state == "running" and late.state == "queued"
