"""The HTTP API, against a real server so that disconnects are real too."""
import json
import socket
import threading
import time

import httpx
import pytest
import uvicorn

from router.engine import FakeEngine
from router.gateway import create_app
from router.loadgen import make_traffic
from router.report import load, summarize


@pytest.fixture
def serve(tmp_path):
    running = []

    def start(slowdown=0.1, mode="continuous"):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        app = create_app(FakeEngine(slowdown=slowdown), mode=mode, log_path=tmp_path / "log.jsonl")
        server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="error", timeout_graceful_shutdown=1))
        thread = threading.Thread(target=server.run)
        thread.start()
        running.append((server, thread))
        while not server.started:
            assert thread.is_alive()
            time.sleep(0.01)
        return httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=20)

    yield start
    for server, thread in running:
        server.should_exit = True
        thread.join()


def wait_for_event(path, type):
    for _ in range(300):
        found = [e for e in load_complete(path) if e["type"] == type]
        if found:
            return found
        time.sleep(0.01)
    raise AssertionError(f"no {type} event")


def load_complete(path):
    return [json.loads(x) for x in path.read_text().splitlines(keepends=True) if x.endswith("\n")]


def test_chat_streams_numbered_tokens(serve):
    c = serve()
    with c.stream("POST", "/v1/chat", json={"prompt": "hi", "max_tokens": 5}) as r:
        items = [json.loads(line[6:]) for line in r.iter_lines() if line]
    assert [i["index"] for i in items[:-1]] == [0, 1, 2, 3, 4]
    assert items[-1]["done"] and items[-1]["tokens"] == 5
    whole = c.post("/v1/chat", json={"prompt": "hi", "max_tokens": 5, "stream": False}).json()
    assert whole["text"] == "".join(i["token"] for i in items[:-1]).rstrip()


def test_classify_and_bad_input(serve):
    c = serve()
    r = c.post("/v1/classify", content=b"photo", params={"app": "shop", "priority": "interactive"})
    assert r.status_code == 200 and r.json()["label"] in FakeEngine.LABELS and r.json()["batch"] == 1
    assert c.post("/v1/classify").status_code == 400
    assert c.post("/v1/classify", content=bytes(8 * 1024 * 1024 + 1)).status_code == 413
    assert c.post("/v1/classify", content=b"x", params={"app": "<b>"}).status_code == 422
    assert c.post("/v1/chat", json={"prompt": ""}).status_code == 422
    assert c.post("/v1/chat", json={"prompt": "hi", "priority": "vip"}).status_code == 422


def test_a_file_that_is_not_a_photo_gets_a_400(serve, monkeypatch):
    def refuse(self, data):
        raise ValueError("Not a photo.")
    monkeypatch.setattr(FakeEngine, "new_photo", refuse)
    r = serve().post("/v1/classify", content=b"x")
    assert (r.status_code, r.json()["detail"]) == (400, "Not a photo.")


def test_overload_returns_429_with_retry_after(serve, tmp_path):
    c = serve(slowdown=20, mode="static")
    with c.stream("POST", "/v1/chat", json={"prompt": "hold the GPU"}):
        wait_for_event(tmp_path / "log.jsonl", "dispatch")
        threads = [threading.Thread(target=lambda: _try_chat(c)) for _ in range(30)]
        for t in threads:
            t.start()
        while c.get("/health").json()["queued"] < 30:
            time.sleep(0.01)
        r = c.post("/v1/chat", json={"prompt": "one too many"})
        assert r.status_code == 429 and 1 <= int(r.headers["Retry-After"]) <= 30
    for t in threads:
        t.join()


def _try_chat(c):
    try:
        c.post("/v1/chat", json={"prompt": "x", "stream": False}, timeout=2)
    except httpx.TimeoutException:
        pass  # hanging up is how this caller leaves


@pytest.mark.parametrize("stream", [True, False])
def test_hanging_up_cancels_the_request(serve, tmp_path, stream):
    c = serve(slowdown=3)
    try:
        with c.stream("POST", "/v1/chat", json={"prompt": "x", "max_tokens": 256, "stream": stream}, timeout=0.4) as r:
            next(r.iter_lines())
    except httpx.TimeoutException:
        pass
    cancel = wait_for_event(tmp_path / "log.jsonl", "cancel")[0]
    assert cancel["tokens"] < 256


def test_events_metrics_and_log_agree(serve, tmp_path):
    c = serve()
    with c.stream("GET", "/v1/events") as events:
        lines = events.iter_lines()
        assert json.loads(next(lines)[6:])["type"] == "start"
        c.post("/v1/classify", content=b"x")
        seen = []
        while "finish" not in seen:
            line = next(lines)
            if line:
                seen.append(json.loads(line[6:])["type"])
    assert seen == ["arrive", "dispatch", "finish"]
    text = c.get("/metrics").text
    assert 'router_requests_total{outcome="finish"} 1.0' in text
    s = summarize(load(tmp_path / "log.jsonl"))
    assert (s["offered"], s["finished"], s["on_time"]) == (1, 1, 1)


def test_the_page_and_health_are_served(serve):
    c = serve()
    assert c.get("/", follow_redirects=True).text.startswith("<!DOCTYPE html>")
    assert c.get("/health").json()["ok"] is True
    assert len(c.get("/v1/models").json()["models"]) == 2


def test_traffic_is_repeatable_and_keeps_its_average_rate():
    assert make_traffic(3, 20, 5) == make_traffic(3, 20, 5)
    for bursty in (False, True):
        assert len(make_traffic(3, 50, 80, bursty=bursty)) == pytest.approx(4000, rel=0.08)
