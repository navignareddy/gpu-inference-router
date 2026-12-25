"""The HTTP API, against a real server so that disconnects are real too."""
import json
import os
import signal
import socket
import threading
import time
from functools import partial

import httpx
import pytest
import uvicorn

from router.engine import FakeFront, FakeModel
from router.gateway import create_app
from router.loadgen import make_traffic
from router.report import load, summarize


@pytest.fixture
def serve(tmp_path):
    running = []

    def start(slowdown=0.1, mode="deadline", gpus=1):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        app = create_app(FakeFront(), [partial(FakeModel, slowdown=slowdown)] * gpus, mode=mode, log_path=tmp_path / "log.jsonl")
        server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="error", timeout_graceful_shutdown=1))
        thread = threading.Thread(target=server.run)
        thread.start()
        running.append((server, thread))
        while not server.started:
            assert thread.is_alive()
            time.sleep(0.01)
        client = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=20)
        client.engines = app.state.engines
        return client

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
    assert r.status_code == 200 and r.json()["label"] in FakeModel.LABELS and r.json()["batch"] == 1
    assert c.post("/v1/classify").status_code == 400
    assert c.post("/v1/classify", content=bytes(8 * 1024 * 1024 + 1)).status_code == 413
    assert c.post("/v1/classify", content=b"x", params={"app": "<b>"}).status_code == 422
    assert c.post("/v1/chat", json={"prompt": ""}).status_code == 422
    assert c.post("/v1/chat", json={"prompt": "hi", "priority": "vip"}).status_code == 422
    assert c.post("/v1/gpus/9/kill").status_code == 404


def test_a_file_that_is_not_a_photo_gets_a_400(serve, monkeypatch):
    def refuse(self, data):
        raise ValueError("Not a photo.")
    monkeypatch.setattr(FakeFront, "new_photo", refuse)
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
        lines = (line for line in events.iter_lines() if line)
        assert [json.loads(next(lines)[6:])["type"] for _ in range(2)] == ["start", "worker_up"]
        c.post("/v1/classify", content=b"x")
        seen = []
        while "finish" not in seen:
            seen.append(json.loads(next(lines)[6:])["type"])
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


@pytest.mark.parametrize("how", ["crash", "freeze"])
def test_a_killed_gpu_loses_no_requests(serve, tmp_path, how):
    c = serve(slowdown=1, gpus=2)
    answers = []

    def ask():
        with httpx.stream("POST", f"{c.base_url}/v1/chat", json={"prompt": "hi", "max_tokens": 60}, timeout=30) as r:
            answers.append([json.loads(line[6:]) for line in r.iter_lines() if line])

    threads = [threading.Thread(target=ask) for _ in range(8)]
    for t in threads:
        t.start()
    path = tmp_path / "log.jsonl"
    while sum(e["type"] == "token" for e in load_complete(path)) < 80:
        time.sleep(0.01)
    if how == "crash":
        assert c.post("/v1/gpus/0/kill").status_code == 202
    else:
        os.kill(c.engines[0].pid, signal.SIGSTOP)
    for t in threads:
        t.join()
    assert len(answers) == 8
    for items in answers:
        assert [i["index"] for i in items[:-1]] == list(range(60)) and items[-1]["done"]
    events = load_complete(path)
    moved = [e["id"] for e in events if e["type"] == "recover"]
    assert moved and {e["gpu"] for e in events if e["type"] == "worker_down"} == {0}
    down = next(e["t"] for e in events if e["type"] == "worker_down")
    again = next(e["t"] for e in events if e["t"] >= down and e["type"] == "token" and e["id"] in moved)
    assert again - down < 1000
    if how == "crash":
        up = wait_for(path, lambda e: e["type"] == "worker_up" and e["t"] > down)
        assert up["gpu"] == 0


def test_a_gpu_killed_while_idle_is_noticed_and_restarts(serve, tmp_path):
    c = serve()
    c.post("/v1/gpus/0/kill")
    path = tmp_path / "log.jsonl"
    down = wait_for(path, lambda e: e["type"] == "worker_down")
    assert c.get("/health").status_code == 503
    wait_for(path, lambda e: e["type"] == "worker_up" and e["t"] > down["t"])
    assert c.post("/v1/classify", content=b"x").status_code == 200


def wait_for(path, wanted, seconds=15):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        for e in load_complete(path):
            if wanted(e):
                return e
        time.sleep(0.02)
    raise AssertionError("it never happened")


class Broken(FakeModel):
    def step(self, items):
        if any(len(tokens) == 13 for _, _, tokens in items):
            raise ValueError("boom")
        return super().step(items)


class OutOfMemoryError(Exception):
    """Has the name torch uses."""


class Small(FakeModel):
    def step(self, items):
        if len(items) > 2:
            raise OutOfMemoryError
        return super().step(items)


def run_app(tmp_path, model, bodies):
    """All bodies at once through a gateway with one GPU running `model`."""
    from fastapi.testclient import TestClient
    from concurrent.futures import ThreadPoolExecutor
    app = create_app(FakeFront(), [partial(model, slowdown=0.2)], log_path=tmp_path / "log.jsonl")
    with TestClient(app, raise_server_exceptions=False) as c, ThreadPoolExecutor(len(bodies)) as pool:
        return list(pool.map(lambda b: c.post("/v1/chat", json={"stream": False, **b}), bodies))


def test_a_failed_step_answers_500_and_the_gpu_carries_on(tmp_path):
    bad = run_app(tmp_path, Broken, [{"prompt": "x" * 52}])
    good = run_app(tmp_path, Broken, [{"prompt": "x"}])
    assert (bad[0].status_code, good[0].status_code) == (500, 200)


def test_running_out_of_gpu_memory_shrinks_the_batch(tmp_path):
    replies = run_app(tmp_path, Small, [{"prompt": "x", "max_tokens": 20}] * 8)
    assert [r.status_code for r in replies] == [200] * 8
    assert all(r.json()["tokens"] == 20 for r in replies)
