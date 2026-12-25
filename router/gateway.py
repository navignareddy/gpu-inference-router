"""The HTTP front door."""
import asyncio
import json
import math
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request as HttpRequest
from fastapi.responses import RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from .engine import FakeEngine
from .events import EventLog
from .metrics import Metrics
from .queue import QueueFull, Request, RequestQueue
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


def create_app(engine=None, mode="continuous", log_path=None):
    engine = engine or FakeEngine()

    @asynccontextmanager
    async def lifespan(app):
        log = EventLog(log_path, engine=engine.name, chat_model=engine.chat_model, photo_model=engine.photo_model,
                       device=engine.device, mode=mode, gpus=1)
        queue = RequestQueue(log)
        worker = Worker(engine, queue, log, mode=mode)
        finishes = deque(maxlen=20)
        log.listen(lambda e: finishes.append(e["t"]) if e["type"] == "finish" else None)
        s = app.state
        s.log, s.queue, s.worker, s.finishes, s.metrics = log, queue, worker, finishes, Metrics(log, queue)
        s.task = asyncio.create_task(worker.run())
        yield
        s.task.cancel()
        await asyncio.gather(s.task, return_exceptions=True)
        log.close()

    app = FastAPI(title="GPU inference router", lifespan=lifespan)

    def submit(r):
        try:
            app.state.queue.add(r)
        except QueueFull as e:
            why = "This app has too many requests waiting." if str(e) == "app_limit" else "The queue is full."
            raise HTTPException(429, why, headers={"Retry-After": str(retry_after(app.state))})

    @app.post("/v1/chat")
    async def chat(body: ChatBody, http: HttpRequest):
        r = Request("chat", body.app, body.priority, engine.new_chat(body.prompt, body.max_tokens))
        submit(r)
        if body.stream:
            return RequestStream(app.state.queue, r)
        parts = []

        async def collect():
            while True:
                item = await r.out.get()
                if item.get("done"):
                    return item
                parts.append(item["token"])

        result = await finish_or_cancel(http, app.state.queue, r, collect())
        return {"id": r.id, "text": "".join(parts).rstrip(), **result}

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
        try:
            photo = await asyncio.to_thread(engine.new_photo, bytes(photo))
        except ValueError as e:
            raise HTTPException(400, str(e))
        r = Request("photo", app_name, priority, photo)
        submit(r)
        return {"id": r.id, **await finish_or_cancel(http, app.state.queue, r, r.out.get())}

    @app.get("/v1/models")
    async def models():
        return {"engine": engine.name, "models": [
            {"id": engine.chat_model, "endpoint": "/v1/chat"},
            {"id": engine.photo_model, "endpoint": "/v1/classify"}]}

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
        ok = not app.state.task.done()
        response.status_code = 200 if ok else 503
        return {"ok": ok, "engine": engine.name, "device": engine.device, "mode": mode, "queued": len(app.state.queue)}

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
    return min(30, max(1, math.ceil(len(state.queue) / per_second)))


class RequestStream(StreamingResponse):
    """Streams one request's tokens, and cancels it if the caller leaves at any point."""

    def __init__(self, queue, r):
        self._queue, self._request = queue, r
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
            self._queue.cancel(self._request)


async def finish_or_cancel(http, queue, r, result):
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
        queue.cancel(r)
    if "error" in item:
        raise HTTPException(500, item["error"])
    item.pop("done")
    return item
