"""The HTTP front door."""
import asyncio
import json
import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request as HttpRequest
from fastapi.responses import RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from .engine import FakeFront, FakeModel
from .events import EventLog
from .metrics import Metrics
from .process import ProcessEngine
from .scheduler import Refused, Request, Scheduler, TooLong
from .worker import Worker

UI = Path(__file__).resolve().parent.parent / "ui"
MAX_PHOTO_BYTES = 8 * 1024 * 1024
APP_NAME = r"^[a-z0-9_-]{1,32}$"
Priority = Literal["interactive", "standard", "batch"]


class ChatBody(BaseModel):
    prompt: str = Field(min_length=1, max_length=8000)
    max_tokens: int = Field(48, ge=1, le=256)
    app: str = Field("default", pattern=APP_NAME)
    priority: Priority = "standard"
    stream: bool = True


def create_app(front=None, models=None, mode="deadline", blocks=128, chat_batch=16, log_path=None):
    """`models` holds one function per GPU. Each is called in that GPU's process to load its model."""
    front = front or FakeFront()
    models = models or [FakeModel] * 2

    @asynccontextmanager
    async def lifespan(app):
        log = EventLog(log_path, engine=front.name, chat_model=front.chat_model, photo_model=front.photo_model,
                       device=front.device, mode=mode, gpus=len(models), blocks=blocks, chat_batch=chat_batch)
        scheduler = Scheduler(log, front, gpus=len(models), blocks=blocks, mode=mode, chat_batch=chat_batch)
        engines = [ProcessEngine(m, f"gpu{i}") for i, m in enumerate(models)]
        workers = [Worker(e, scheduler, g) for e, g in zip(engines, scheduler.gpus)]
        finishes = deque(maxlen=20)
        log.listen(lambda e: finishes.append(e["t"]) if e["type"] == "finish" else None)
        s = app.state
        s.log, s.scheduler, s.engines, s.finishes, s.metrics = log, scheduler, engines, finishes, Metrics(log, scheduler)
        s.tasks = [asyncio.create_task(w.run()) for w in workers]
        ready = asyncio.gather(*(w.ready.wait() for w in workers))
        try:
            await asyncio.wait({ready, *s.tasks}, return_when=asyncio.FIRST_COMPLETED)
            if not ready.done():
                raise RuntimeError("A model could not be loaded.")
            yield
        finally:
            for t in (ready, *s.tasks):
                t.cancel()
            await asyncio.gather(ready, *s.tasks, return_exceptions=True)
            for e in engines:
                e.kill()
            log.close()

    app = FastAPI(title="GPU inference router", lifespan=lifespan)

    def submit(r):
        try:
            app.state.scheduler.add(r)
        except TooLong:
            raise HTTPException(400, "That is too long for one GPU's memory limit.")
        except Refused as e:
            why = "This app has too many requests waiting." if str(e) == "app_limit" else "The queue is full."
            raise HTTPException(429, why, headers={"Retry-After": str(retry_after(app.state))})

    @app.post("/v1/chat")
    async def chat(body: ChatBody, http: HttpRequest):
        r = Request("chat", body.app, body.priority, front.new_chat(body.prompt, body.max_tokens))
        submit(r)
        if body.stream:
            return RequestStream(app.state.scheduler, r)
        parts = []

        async def collect():
            while True:
                item = await r.out.get()
                if item.get("done"):
                    return item
                parts.append(item["token"])

        result = await finish_or_cancel(http, app.state.scheduler, r, collect())
        return {"id": r.id, "text": "".join(parts).rstrip(), **result}

    preparing = ThreadPoolExecutor(2, "photo")

    @app.post("/v1/classify")
    async def classify(http: HttpRequest, app_name: str = Query("default", alias="app", pattern=APP_NAME),
                       priority: Priority = "standard"):
        """Send the photo's bytes as the request body."""
        photo = bytearray()
        async for chunk in http.stream():
            photo += chunk
            if len(photo) > MAX_PHOTO_BYTES:
                raise HTTPException(413, "Photos can be up to 8 MB.")
        if not photo:
            raise HTTPException(400, "Send the photo's bytes as the request body.")
        r = Request("photo", app_name, priority, None)
        if app.state.scheduler.full_for(app_name):
            submit(r)  # refuses it, before any work goes into the photo
        try:
            r.payload = await asyncio.get_running_loop().run_in_executor(preparing, front.new_photo, bytes(photo))
        except ValueError as e:
            raise HTTPException(400, str(e))
        submit(r)
        return {"id": r.id, **await finish_or_cancel(http, app.state.scheduler, r, r.out.get())}

    @app.get("/v1/models")
    async def list_models():
        return {"engine": front.name, "models": [
            {"id": front.chat_model, "endpoint": "/v1/chat"},
            {"id": front.photo_model, "endpoint": "/v1/classify"}]}

    @app.get("/v1/events")
    async def events():
        async def lines():
            sub = app.state.log.subscribe()
            try:
                while True:
                    batch = await sub.batch()
                    if not batch:
                        return
                    yield "".join(f"data: {line}\n\n" for line in batch)
            finally:
                sub.close()
        return StreamingResponse(lines(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.get("/health")
    async def health(response: Response):
        gpus = [g.up for g in app.state.scheduler.gpus]
        ok = any(gpus)
        response.status_code = 200 if ok else 503
        return {"ok": ok, "engine": front.name, "device": front.device, "mode": mode,
                "gpus": ["up" if up else "down" for up in gpus], "queued": len(app.state.scheduler.queue)}

    @app.post("/v1/gpus/{gpu}/kill", status_code=202)
    async def kill(gpu: int):
        """Kill a GPU's process, to show recovery. It restarts by itself a few seconds later."""
        if not 0 <= gpu < len(models):
            raise HTTPException(404, "There is no such GPU.")
        app.state.engines[gpu].kill()
        return {"killed": gpu}

    @app.get("/metrics")
    async def metrics():
        return Response(generate_latest(app.state.metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", include_in_schema=False)
    async def home():
        return RedirectResponse("/ui/live.html")

    app.mount("/ui", StaticFiles(directory=UI, html=True))
    return app


def retry_after(state):
    """Seconds to clear the queue at the recent finishing rate, from 1 to 30."""
    done = state.finishes
    if len(done) < 2:
        return 1
    per_second = (len(done) - 1) * 1000 / max(1, state.log.now() - done[0])
    return min(30, max(1, math.ceil(len(state.scheduler.queue) / per_second)))


class RequestStream(StreamingResponse):
    """Streams one request's tokens, and cancels it if the caller leaves at any point."""

    def __init__(self, scheduler, r):
        self._scheduler, self._request = scheduler, r
        super().__init__(self._lines(), media_type="text/event-stream",
                         headers={"Cache-Control": "no-cache", "X-Request-Id": r.id})

    async def _lines(self):
        while True:
            item = await self._request.out.get()
            yield f"data: {json.dumps(item)}\n\n"
            if item.get("done"):
                return

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._scheduler.cancel(self._request)


async def finish_or_cancel(http, scheduler, r, result):
    """Wait for the result, or cancel the request if the caller hangs up first."""
    async def hang_up():
        while (await http.receive())["type"] != "http.disconnect":
            pass

    done, gone = asyncio.ensure_future(result), asyncio.ensure_future(hang_up())
    try:
        await asyncio.wait({done, gone}, return_when=asyncio.FIRST_COMPLETED)
        if not done.done():
            raise HTTPException(499, "The caller disconnected.")
        item = done.result()
    finally:
        done.cancel()
        gone.cancel()
        scheduler.cancel(r)
    if "error" in item:
        raise HTTPException(500, item["error"])
    item.pop("done")
    return item
