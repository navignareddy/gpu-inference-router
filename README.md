# GPU Inference Router

One front door for several AI models. It decides which request runs next, on which GPU, and with how much memory, and it shows every decision live.

> **Status: early build.** The gateway, queue, event log and batching work on a fake engine that needs no GPU. Real models come next. Nothing has been measured on a real GPU yet, and no number here is a GPU result.

![Mission control: requests flow from three apps through a queue to two GPUs, with every memory block labeled](docs/mission-control.png)

## Run the router

You need Python 3.9 or newer. There is no GPU, account or model download involved.

```bash
git clone https://github.com/navignareddy/gpu-inference-router.git
cd gpu-inference-router
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m router --demo
```

Open <http://127.0.0.1:8000> to watch sample traffic move through the queue and the batches, and to send your own question or photo. Ctrl+C stops it. Add `--slowdown 5` to see each step, or `--mode naive` to see the one-at-a-time baseline.

From another terminal:

```bash
curl -N http://127.0.0.1:8000/v1/chat -H 'Content-Type: application/json' \
  -d '{"prompt": "Hello", "app": "shop", "priority": "interactive"}'
curl --data-binary @photo.jpg 'http://127.0.0.1:8000/v1/classify?app=shop&priority=interactive'
```

| Endpoint | What it does |
|---|---|
| `POST /v1/chat` | Streams an answer token by token, or returns it whole with `"stream": false` |
| `POST /v1/classify` | Labels the photo sent as the request body, up to 8 MB |
| `GET /v1/models` | Lists the models |
| `GET /v1/events` | Live event stream |
| `GET /health`, `GET /metrics` | Health check and Prometheus metrics |

`priority` is `interactive`, `standard` or `batch`. At most 60 requests wait at once, and 30 from one app. Beyond that the router answers 429 with a `Retry-After` header.

### Compare one at a time with batching

```bash
python -m router.compare
```

This sends the same 10 seconds of photo traffic, about 150 a second, to both modes and reads the results from their event logs. One run on the fake engine:

| | One at a time | Batched |
|---|---|---|
| Photos per second | 91 | 153 |
| Refused | 567 of 1,536 | 0 |
| Wait for a label, p50 | 659 ms | 29 ms |

The step times are assumptions, so this shows that the batching logic works. It does not show how fast a GPU is.

### Replay a run

Every run saves its events in `runs/`. Use "Open a saved log" on the page to play one back, or [replay this saved run](https://navignareddy.github.io/gpu-inference-router/ui/live.html?log=replays/fake-mixed.jsonl) in your browser. Logs hold timings and app names, never prompts, answers or photos.

### Run the tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Try the design preview

This page simulates the finished router in the browser, including the parts that are not built yet.

**[Open the live preview](https://navignareddy.github.io/gpu-inference-router/)**

To run it yourself, it is one HTML file with nothing to install.

```bash
git clone https://github.com/navignareddy/gpu-inference-router.git
cd gpu-inference-router
python3 -m http.server 8000 --directory ui
```

Then open <http://localhost:8000>.

Things to try:

- Send a question and shut down its GPU while the answer streams. The other GPU finishes it.
- Turn on "One app floods the router" and switch the queue order. Watch each app's on-time share.
- Race one-at-a-time serving against the router on the same 40 questions.

## What comes next

- **Continuous batching:** requests join and leave a running batch after every token.
- **Paged KV cache:** memory is handed out in small blocks as answers grow, with preemption when it runs out.
- **Deadline scheduling with fairness:** the nearest deadline goes first, and no app can crowd out the others.
- **Crash recovery:** if a GPU worker dies, its requests finish on the other GPU.

It is designed to run on two free Kaggle T4 GPUs with open-source tools only.

## Contents

| Path | What it is |
|---|---|
| [`router/`](router) | The gateway, queue, worker, fake engine, load generator and reports |
| [`tests/`](tests) | Tests for the scheduling rules and the HTTP API |
| [`ui/live.html`](ui/live.html) | The live page, fed by the router's events or a saved log |
| [`docs/PLAN.md`](docs/PLAN.md) | Architecture, scheduling rules, benchmarks and weekly build plan |
| [`ui/index.html`](ui/index.html) | The interactive preview |
