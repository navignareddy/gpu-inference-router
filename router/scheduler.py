"""Who runs next, on which GPU, with how much memory. No waiting happens here, only decisions.

Each mode adds one idea to the one before it:

naive       one request at a time on each GPU, in arrival order. This is the baseline.
static      up to 8 photos or 16 chats together. A chat group is closed until all of it is done.
continuous  chats join and leave after every step. Each still reserves memory for the longest answer.
paged       a chat holds only the memory blocks it uses, and is paused if they run out.
deadline    nearest deadline first, with a fair share per app. Urgent work can pause less urgent work.
"""
import asyncio
import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Optional

from .events import EventLog

MODES = ("naive", "static", "continuous", "paged", "deadline")

# Milliseconds until the first token, or the photo label, is due. Most urgent first.
DEADLINES = {"interactive": 500, "standard": 2000, "batch": 15000}
RANK = {name: i for i, name in enumerate(DEADLINES)}

BLOCK = 16  # tokens per memory block
MAX_ANSWER = 256
STEP_BUDGET = 256  # prompt tokens read per step, so a long prompt doesn't freeze other streams
CHAT_BATCH = 16
PHOTO_BATCH = 8
PHOTO_WAIT = 15  # ms a photo waits for company
PHOTO_LINE = 16  # photos one GPU may hold
SPARE = 4  # blocks kept free when adding a chat, so running answers can grow
LATE_STEP_BACK = 10_000  # ms added to a missed deadline
FAIR_GAP = 1500  # work an app may be ahead of the least served one
URGENT = 350  # ms before its deadline when a request may pause a less urgent one
MAX_PAUSES = 2


class Refused(Exception):
    """The queue is full."""


class TooLong(Exception):
    """The chat could never fit in one GPU's memory limit."""


def blocks_for(tokens):
    return math.ceil(tokens / BLOCK)


@dataclass(eq=False)
class Request:
    kind: str  # "chat" or "photo"
    app: str
    priority: str
    payload: Any  # a Chat, or a prepared photo
    id: str = ""
    state: str = "new"  # queued, running, finished, cancelled, failed
    arrived: float = 0
    due: float = 0
    first: Optional[float] = None
    tokens: int = 0
    batch: int = 0  # how many shared the GPU when it started
    pauses: int = 0
    gpu: Any = None
    placed: float = 0
    turn: int = 0  # goes up at every move, so results from before a move are ignored
    blocks: list = field(default_factory=list)
    fed: int = 0  # tokens in GPU memory
    charged: int = 0  # prompt tokens already counted for fairness
    out: asyncio.Queue = field(default_factory=asyncio.Queue)

    @property
    def live(self):
        return self.state in ("queued", "running")


class BlockPool:
    """Hands out the memory blocks of one GPU."""

    def __init__(self, size):
        self.size = size
        self._free = list(range(size - 1, -1, -1))
        self._owner = {}

    @property
    def free(self):
        return len(self._free)

    @property
    def used(self):
        return self.size - len(self._free)

    def take(self, r, n):
        if n > len(self._free):
            raise ValueError("not enough free blocks")
        got = [self._free.pop() for _ in range(n)]
        for b in got:
            self._owner[b] = r
        r.blocks += got
        return got

    def give_back(self, r):
        for b in r.blocks:
            if self._owner.get(b) is not r:
                raise ValueError(f"block {b} does not belong to {r.id}")
            del self._owner[b]
            self._free.append(b)
        r.blocks = []


class Gpu:
    def __init__(self, id, blocks, chat_batch=CHAT_BATCH):
        self.id = id
        self.up = False
        self.chats = []
        self.photos = []  # waiting on this GPU for a batch to fill or its time to run out
        self.photos_running = []
        self.pool = BlockPool(blocks)
        self.closed = False  # a static group has started
        self.chat_slots = self.chat_batch = chat_batch  # chat_batch and photo_batch shrink if real memory runs out
        self.photo_batch = PHOTO_BATCH
        self.photos_went_last = False
        self.wake = asyncio.Event()

    @property
    def idle(self):
        return not (self.chats or self.photos or self.photos_running)

    @property
    def load(self):
        return len(self.chats) / self.chat_slots + self.pool.used / self.pool.size + len(self.photos) / PHOTO_LINE


class Scheduler:
    def __init__(self, log: EventLog, front, gpus=2, blocks=128, mode="deadline", chat_batch=CHAT_BATCH, limit=60,
                 app_limit=30):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.log, self.front, self.mode = log, front, mode
        self.limit, self.app_limit = limit, app_limit
        self.paged = mode in ("paged", "deadline")
        self.gpus = [Gpu(i, blocks, chat_batch) for i in range(gpus)]
        self.queue = []
        self.served = {}  # app -> work done for it: 1 per prompt token, 2 per answer token, 20 per photo
        self._ids = itertools.count(1)

    # Arrivals

    def add(self, r):
        if r.kind == "chat":
            longest = r.payload.prompt_tokens + (r.payload.max_tokens if self.paged else MAX_ANSWER)
            if blocks_for(longest) > self.gpus[0].pool.size:
                raise TooLong
        r.id = f"r{next(self._ids)}"
        about = dict(app=r.app, kind=r.kind, priority=r.priority)
        reason = self.full_for(r.app)
        if reason:
            self.log.emit("reject", r.id, reason=reason, **about)
            raise Refused(reason)
        self._level(r.app)
        r.state = "queued"
        r.arrived = self.log.emit("arrive", r.id, due_ms=DEADLINES[r.priority], **about)["t"]
        r.due = r.arrived + DEADLINES[r.priority]
        self.queue.append(r)
        self.dispatch()

    def full_for(self, app):
        """Why this app can't queue another request right now, or None."""
        if len(self.queue) >= self.limit:
            return "queue_full"
        if sum(w.app == app for w in self.queue) >= self.app_limit:
            return "app_limit"
        return None

    def _level(self, app):
        """An app coming back from idle starts level with the least served busy one. It can't save up credit."""
        busy = {r.app for r in self._active()}
        if app not in busy:
            least = min((self.served[a] for a in busy), default=0)
            self.served[app] = max(self.served.get(app, 0), least)
        if len(self.served) > 1000:
            self.served = {a: n for a, n in self.served.items() if a in busy or a == app}

    def _active(self):
        yield from self.queue
        for g in self.gpus:
            yield from (r for r in g.chats + g.photos + g.photos_running if r.live)

    # Order

    def _next(self, *kinds):
        waiting = [r for r in self.queue if r.kind in kinds]
        if not waiting:
            return None
        if self.mode != "deadline":
            return min(waiting, key=lambda r: r.arrived)
        least = min(self.served[r.app] for r in self.queue)
        fair = [r for r in waiting if self.served[r.app] - least <= FAIR_GAP]
        now = self.log.now()
        # A late request steps back, so ones that can still make it go first. It is not forgotten.
        return min(fair or waiting, key=lambda r: r.due + (LATE_STEP_BACK if r.due < now else 0))

    # Placement

    def dispatch(self):
        """Move as many waiting requests onto GPUs as will fit."""
        for kinds in (("photo", "chat"),) if self.mode == "naive" else (("photo",), ("chat",)):
            while True:
                r = self._next(*kinds)
                if r is None:
                    break
                room = [g for g in self.gpus if self._fits(g, r)]
                if room:
                    self._place(min(room, key=lambda g: g.load), r)
                elif not self._make_room(r):
                    break

    def _need(self, r):
        return blocks_for(len(r.payload.ids) if self.paged else r.payload.prompt_tokens + MAX_ANSWER)

    def _fits(self, g, r):
        if not g.up:
            return False
        if self.mode == "naive":
            return g.idle
        if r.kind == "photo":
            return len(g.photos) < PHOTO_LINE
        if self.mode == "static" and g.closed:
            return False
        spare = SPARE if self.paged and g.chats else 0
        return len(g.chats) < g.chat_batch and g.pool.free >= self._need(r) + spare

    def _place(self, g, r):
        loads = [round(x.load, 2) if x.up else None for x in self.gpus]
        self.queue.remove(r)
        r.state, r.gpu, r.placed = "running", g, self.log.now()
        r.turn += 1
        line = g.photos if r.kind == "photo" else g.chats
        line.append(r)
        r.batch = len(line)
        if r.kind == "chat":
            g.pool.take(r, self._need(r))
        self.log.emit("dispatch", r.id, gpu=g.id, batch=r.batch, blocks=list(r.blocks), loads=loads)
        g.wake.set()

    def _make_room(self, r):
        """Pause one less urgent chat so that an urgent one can start. True if it helped."""
        if self.mode != "deadline" or r.kind != "chat" or not 0 <= r.due - self.log.now() <= URGENT:
            return False  # not urgent yet, or already late, when a pause would only cost speed
        best = None
        for g in self.gpus:
            v = self._victim(g, [c for c in g.chats if RANK[c.priority] > RANK[r.priority] and c.pauses < MAX_PAUSES])
            if g.up and v and g.pool.free + len(v.blocks) >= self._need(r) + SPARE and (not best or v.placed > best.placed):
                best = v
        if best:
            self._send_back(best, "preempt")
        return best is not None

    @staticmethod
    def _victim(g, chats):
        """The least urgent chat, and among those the one that started last."""
        rested = [c for c in chats if c.pauses < MAX_PAUSES]
        return max(reversed(rested or chats), key=lambda c: (RANK[c.priority], c.placed), default=None)

    def _leave(self, r):
        g = r.gpu
        for line in (g.chats, g.photos, g.photos_running):
            if r in line:
                line.remove(r)
        g.pool.give_back(r)
        r.gpu, r.fed = None, 0
        r.turn += 1

    def _send_back(self, r, why):
        """Return a request to the queue. It keeps its words and reads them again when it resumes."""
        gpu = r.gpu.id
        self._leave(r)
        r.state = "queued"
        r.due = self.log.now() + DEADLINES[r.priority]
        r.pauses += why == "preempt"
        self.queue.append(r)
        self.log.emit(why, r.id, gpu=gpu)

    # Steps. A worker asks for a plan, runs it on its GPU, then hands back the results.

    def photo_wait(self, g):
        """Milliseconds until a photo batch should leave, or None if there are no photos."""
        if not g.photos:
            return None
        if len(g.photos) >= g.photo_batch or self.mode == "naive":
            return 0
        return max(0, g.photos[0].placed + PHOTO_WAIT - self.log.now())

    def take_photos(self, g):
        batch, g.photos = g.photos[:g.photo_batch], g.photos[g.photo_batch:]
        g.photos_running = list(batch)
        for r in batch:
            r.batch = len(batch)
        return [(r, r.turn) for r in batch]

    def photo_results(self, plan, results):
        for (r, turn), (label, score) in zip(plan, results):
            if r.turn == turn and r.live:
                self.served[r.app] += 20
                r.first = self.log.now()
                self._finish(r, label=label, score=score)
        self.dispatch()

    def plan_chats(self, g):
        """What each chat reads in the next step: (request, turn, start, tokens)."""
        g.closed = True
        budget, plan = STEP_BUDGET, []
        for r in list(g.chats):
            if r.gpu is not g:
                continue  # paused a moment ago to make room
            ids = r.payload.ids
            if r.payload.done:  # a static group still pays for its finished rows
                plan.append((r, r.turn, len(ids) - 1, ids[-1:]))
                continue
            tokens = ids[r.fed:]
            if len(tokens) > 1:
                tokens = tokens[:budget]
                budget -= len(tokens)
            if tokens and self._grow(g, r, blocks_for(r.fed + len(tokens))):
                plan.append((r, r.turn, r.fed, tokens))
        return [p for p in plan if p[0].turn == p[1]]

    def _grow(self, g, r, need):
        while len(r.blocks) < need:
            if g.pool.free:
                self.log.emit("grow", r.id, gpu=g.id, blocks=g.pool.take(r, 1))
                continue
            v = self._victim(g, g.chats)
            self._send_back(v, "preempt")
            if v is r:
                return False
        return True

    def chat_results(self, g, plan, tokens):
        for (r, turn, start, read), token in zip(plan, tokens):
            if r.turn != turn or not r.live:
                continue
            r.fed = start + len(read)
            prompt = min(r.fed, r.payload.prompt_tokens)
            self.served[r.app] += max(0, prompt - r.charged)
            r.charged = max(prompt, r.charged)
            if r.fed == len(r.payload.ids):
                self._token(r, token)
        if self.mode == "static" and not any(r.live for r in g.chats):
            for r in list(g.chats):
                self._leave(r)
        if not g.chats:
            g.closed = False
        self.dispatch()

    def _token(self, r, token):
        text = self.front.accept(r.payload, token)
        event = self.log.emit("token" if r.tokens else "first_token", r.id, gpu=r.gpu.id, n=r.tokens)
        r.first = r.first if r.tokens else event["t"]
        r.out.put_nowait({"index": r.tokens, "token": text})
        r.tokens += 1
        self.served[r.app] += 2
        if r.payload.done:
            self._finish(r, tokens=r.tokens)

    # Endings. Every request that arrives gets exactly one.

    def _finish(self, r, **result):
        gpu = r.gpu.id
        r.state = "finished"
        if self.mode != "static" or r.kind == "photo":
            self._leave(r)
        wait = round(r.first - r.arrived, 2)
        on_time = wait <= DEADLINES[r.priority]
        end = self.log.emit("finish", r.id, gpu=gpu, kind=r.kind, priority=r.priority,
                            tokens=r.tokens, first_ms=wait, on_time=on_time)["t"]
        r.out.put_nowait({"done": True, **result, "batch": r.batch, "pauses": r.pauses, "first_ms": wait,
                          "total_ms": round(end - r.arrived, 2), "on_time": on_time})

    def cancel(self, r):
        """Safe to call at any time. A step already running finishes, but its result is ignored."""
        if not r.live:
            return
        self._drop(r)
        r.state = "cancelled"
        self.log.emit("cancel", r.id, tokens=r.tokens)
        self.dispatch()

    def fail(self, requests):
        for r in requests:
            if r.live:
                self._drop(r)
                r.state = "failed"
                self.log.emit("error", r.id)
                r.out.put_nowait({"done": True, "error": "The model step failed."})
        self.dispatch()

    def _drop(self, r):
        if r in self.queue:
            self.queue.remove(r)
        else:
            g = r.gpu
            self._leave(r)
            if not any(c.live for c in g.chats):  # only finished static rows are left, or nothing
                for c in list(g.chats):
                    self._leave(c)
                g.closed = False

    # GPUs coming and going

    def gpu_up(self, g):
        g.up = True
        self.log.emit("worker_up", gpu=g.id)
        self.dispatch()

    def gpu_down(self, g):
        if g.up:
            g.up = False
            self.log.emit("worker_down", gpu=g.id)
        self.move_all(g)

    def move_all(self, g):
        """Send everything on this GPU back to the queue with the words so far."""
        for r in g.photos_running + g.photos + g.chats:
            if r.live:
                self._send_back(r, "recover")
            else:
                self._leave(r)
        g.closed = False
        self.dispatch()
