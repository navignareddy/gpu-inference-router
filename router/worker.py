"""One worker per GPU: ask the scheduler for the next step, run it, hand back the results.

Photo batches and chat steps take turns, so neither starves the other.
"""
import asyncio
import logging

from .process import EngineDied, OutOfMemory, StepFailed

RESTART_DELAYS = (3, 6, 12, 30)  # seconds before each restart in a row

log = logging.getLogger("router")


class Worker:
    def __init__(self, engine, scheduler, gpu):
        self.engine, self.scheduler, self.gpu = engine, scheduler, gpu
        self.ready = asyncio.Event()
        engine.on_death = gpu.wake.set  # notice a crash even while idle

    async def run(self):
        failures = 0
        while True:
            try:
                await self.engine.start()
                self.scheduler.gpu_up(self.gpu)
                self.ready.set()
                while True:
                    await self._turn()
                    failures = 0
            except EngineDied:
                if not self.ready.is_set():
                    raise  # it never loaded, so trying again won't help
                self.scheduler.gpu_down(self.gpu)
                delay = RESTART_DELAYS[min(failures, len(RESTART_DELAYS) - 1)]
                failures += 1
                log.warning("GPU %s's process stopped. Restarting it in %s s.", self.gpu.id, delay)
                await asyncio.sleep(delay)

    async def _turn(self):
        g, s = self.gpu, self.scheduler
        if not self.engine.alive:
            raise EngineDied
        wait = s.photo_wait(g)
        if wait == 0 and not (g.photos_went_last and g.chats):
            g.photos_went_last = True
            plan = s.take_photos(g)
            results = await self._try(self.engine.classify, [r.payload for r, _ in plan], [r for r, _ in plan])
            g.photos_running = []
            if results is not None:
                s.photo_results(plan, results)
            return
        g.photos_went_last = False
        if g.chats:
            plan = s.plan_chats(g)
            items = [(list(r.blocks), start, tokens) for r, _, start, tokens in plan]
            results = await self._try(self.engine.step, items, [p[0] for p in plan]) if items else []
            if results is not None:
                s.chat_results(g, plan, results)
            return
        g.wake.clear()
        try:
            await asyncio.wait_for(g.wake.wait(), None if wait is None else wait / 1000)
        except asyncio.TimeoutError:
            pass

    async def _try(self, call, arg, requests):
        """Run one step. If it fails, deal with its requests and return None."""
        g, s = self.gpu, self.scheduler
        try:
            return await call(arg)
        except OutOfMemory:
            if len(requests) > 1:
                fewer = len(requests) // 2
                if requests[0].kind == "photo":
                    g.photo_batch = fewer
                else:
                    g.chat_batch = fewer
                log.warning("GPU %s ran out of memory. Its %s batch is now %s.", g.id, requests[0].kind, fewer)
                s.move_all(g)
            else:
                s.fail(requests)
        except StepFailed as e:
            log.error("A model step failed on GPU %s:\n%s", g.id, e)
            s.fail(requests)
        return None
