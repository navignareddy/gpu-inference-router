"""The worker decides what the GPU does next.

naive       one request at a time, in arrival order. This is the baseline.
static      photos go out in groups of up to 8, after at most 15 ms of waiting for company.
            Chats run in fixed groups of up to 16: nobody joins until the whole group is done.
continuous  the same photo batches, but chats join and leave the group after every step.

Photo batches and chat steps take turns, so neither starves the other.
"""
import logging

from .queue import DEADLINES

MODES = ("naive", "static", "continuous")


class Worker:
    def __init__(self, engine, queue, log, mode="continuous", gpu=0, photo_batch=8, photo_wait_ms=15, chat_batch=16):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.engine, self.queue, self.log = engine, queue, log
        self.mode, self.gpu = mode, gpu
        self.photo_batch, self.photo_wait_ms, self.chat_batch = photo_batch, photo_wait_ms, chat_batch
        self.chats = []  # the running chat batch
        self.slots = 0  # rows the engine runs: a static batch keeps paying for finished ones
        self._photos_went_last = False

    async def run(self):
        turn = self._naive_turn if self.mode == "naive" else self._batched_turn
        while True:
            await turn()

    async def _naive_turn(self):
        taken = self.queue.take(1)
        if not taken:
            await self.queue.wait()
        elif taken[0].kind == "photo":
            await self._run_photos(taken)
        else:
            self._start_chats(taken)
            while self.chats:
                await self._step_chats()

    async def _batched_turn(self):
        chat_ready = self.chats or self.queue.count("chat")
        if self._photo_wait_left() == 0 and not (self._photos_went_last and chat_ready):
            self._photos_went_last = True
            await self._run_photos(self.queue.take(self.photo_batch, "photo"))
            return
        self._photos_went_last = False
        if self.mode == "continuous":
            self.chats = [r for r in self.chats if r.live]
        if not self.chats or self.mode == "continuous":
            self._start_chats(self.queue.take(self.chat_batch - len(self.chats), "chat"))
        if self.chats:
            await self._step_chats()
        else:
            await self.queue.wait(self._photo_wait_left())

    def _photo_wait_left(self):
        """Milliseconds until a photo batch should leave, or None if no photo is waiting."""
        oldest = self.queue.oldest("photo")
        if oldest is None:
            return None
        if self.queue.count("photo") >= self.photo_batch:
            return 0
        return max(0, oldest.arrived + self.photo_wait_ms - self.log.now())

    def _dispatch(self, batch, size):
        for r in batch:
            r.state, r.batch = "running", size
            self.log.emit("dispatch", r.id, gpu=self.gpu, batch=size)

    async def _run_photos(self, batch):
        self._dispatch(batch, len(batch))
        try:
            results = await self.engine.classify([r.payload for r in batch])
        except Exception as e:
            self._fail(batch, e)
            return
        for r, (label, score) in zip(batch, results):
            if r.live:
                r.first = self.log.now()
                self._finish(r, label=label, score=score)

    def _start_chats(self, joining):
        self.chats = self.chats + joining
        self.slots = len(self.chats)
        self._dispatch(joining, self.slots)

    async def _step_chats(self):
        self.chats = [r for r in self.chats if r.live]
        if not self.chats:
            return
        try:
            tokens = await self.engine.chat_step([r.payload for r in self.chats], self.slots)
        except Exception as e:
            self._fail(self.chats, e)
            self.chats = []
            return
        for r, text in zip(self.chats, tokens):
            if text is None or not r.live:
                continue
            kind = "token" if r.tokens else "first_token"
            event = self.log.emit(kind, r.id, gpu=self.gpu, n=r.tokens)
            r.first = r.first if r.tokens else event["t"]
            r.out.put_nowait({"index": r.tokens, "token": text})
            r.tokens += 1
            if r.payload.done:
                self._finish(r, tokens=r.tokens)

    def _finish(self, r, **result):
        r.state = "finished"
        wait = round(r.first - r.arrived, 2)
        on_time = wait <= DEADLINES[r.priority]
        end = self.log.emit("finish", r.id, gpu=self.gpu, kind=r.kind, priority=r.priority,
                            tokens=r.tokens, first_ms=wait, on_time=on_time)["t"]
        r.out.put_nowait({"done": True, **result, "batch": r.batch, "first_ms": wait, "total_ms": round(end - r.arrived, 2),
                          "on_time": on_time})

    def _fail(self, batch, error):
        """A failed step fails its own batch. The worker carries on with the next one."""
        logging.getLogger("router").error("model step failed", exc_info=error)
        for r in batch:
            if r.live:
                r.state = "failed"
                self.log.emit("error", r.id, gpu=self.gpu)
                r.out.put_nowait({"done": True, "error": "The model step failed."})
