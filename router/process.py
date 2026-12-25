"""Runs each model in its own process, so a crash can't take the gateway or the other GPU down."""
import asyncio
import multiprocessing
import signal
import threading
import time
import traceback

BEAT = 0.1  # seconds between heartbeats
SILENCE = 2.0  # a process quiet for this long is treated as dead


class EngineDied(Exception):
    """The process exited or stopped answering."""


class OutOfMemory(Exception):
    """The GPU ran out of real memory during one step."""


class StepFailed(Exception):
    """The model raised an error. The process is still fine."""


class ProcessEngine:
    """The gateway's handle on one model process. `make_model` is called inside the process."""

    def __init__(self, make_model, name="gpu"):
        self._make_model, self._name = make_model, name
        self._process = self._pipe = self._reply = None
        self._heard = 0.0
        self.alive = False
        self.on_death = lambda: None

    async def start(self):
        """Start a fresh process and wait until its model is loaded."""
        self.kill()
        spawn = multiprocessing.get_context("spawn")
        self._pipe, theirs = spawn.Pipe()
        self._process = spawn.Process(target=_serve, args=(theirs, self._make_model), name=self._name, daemon=True)
        self._process.start()
        theirs.close()  # so that reading fails as soon as the process is gone
        loop = asyncio.get_running_loop()
        self._reply = loop.create_future()
        threading.Thread(target=self._listen, args=(self._pipe, loop), daemon=True).start()
        await self._result()
        self.alive = True

    async def step(self, items):
        return await self._ask("step", items)

    async def classify(self, photos):
        return await self._ask("classify", photos)

    async def _ask(self, method, arg):
        if not self.alive:
            raise EngineDied
        self._reply = asyncio.get_running_loop().create_future()
        self._heard = time.monotonic()
        try:
            self._pipe.send((method, arg))
        except OSError:
            raise EngineDied from None
        while not self._reply.done():
            await asyncio.wait({self._reply}, timeout=SILENCE / 4)
            if time.monotonic() - self._heard > SILENCE:
                self.kill()
                raise EngineDied
        return await self._result()

    async def _result(self):
        kind, value = await self._reply
        if kind == "ok":
            return value
        raise {"died": EngineDied, "memory": OutOfMemory}.get(kind, StepFailed)(value)

    def _listen(self, pipe, loop):
        """Runs in a thread for as long as the process lives."""
        while True:
            try:
                message = pipe.recv()
            except (EOFError, OSError):
                message = ("died", None)
            self._heard = time.monotonic()
            if message[0] != "beat":
                try:
                    loop.call_soon_threadsafe(self._settle, pipe, message)
                except RuntimeError:
                    return  # the gateway is closing
            if message[0] == "died":
                return

    def _settle(self, pipe, message):
        if pipe is not self._pipe:
            return  # from a process that has been replaced
        if message[0] == "died":
            self.alive = False
            self.on_death()
        if not self._reply.done():
            self._reply.set_result(message)

    @property
    def pid(self):
        return self._process.pid if self._process else None

    def kill(self):
        """End the process at once, like a crash would."""
        if self._process:
            self._process.kill()


def _serve(pipe, make_model):
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is the gateway's to handle
    lock = threading.Lock()

    def send(*message):
        with lock:
            pipe.send(message)

    def beat():
        while True:
            time.sleep(BEAT)
            try:
                send("beat")
            except OSError:
                return

    try:
        model = make_model()
        threading.Thread(target=beat, daemon=True).start()
        send("ok", None)
        while True:
            method, arg = pipe.recv()
            try:
                send("ok", getattr(model, method)(arg))
            except (EOFError, OSError):
                raise
            except Exception as e:
                kind = "memory" if type(e).__name__ == "OutOfMemoryError" else "failed"
                send(kind, traceback.format_exc())
    except (EOFError, OSError):
        pass  # the gateway is gone


class LocalEngine:
    """The same interface without the process, for tests and checks."""

    alive = True
    on_death = staticmethod(lambda: None)

    def __init__(self, model):
        self.model = model

    async def start(self):
        pass

    async def step(self, items):
        return await asyncio.to_thread(self.model.step, items)

    async def classify(self, photos):
        return await asyncio.to_thread(self.model.classify, photos)
