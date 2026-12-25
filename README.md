# GPU Inference Router

One front door for several AI models. It decides which request runs next, on which GPU, and with how much memory, and it shows every decision live.

> **Status: early build.** The router runs two real open-source models: Qwen2.5-0.5B for chat and ResNet-50 for photos. Queueing, batching and token streaming work. The second GPU, deadline scheduling, paged memory and crash recovery come next. Nothing has been benchmarked on a GPU yet.

![Mission control: requests flow from three apps through a queue to two GPUs, with every memory block labeled](docs/mission-control.png)

## Run it on your Mac

You need a Mac with an Apple chip, [Python](https://www.python.org/downloads/) 3.10 or newer, and about 3 GB of free disk space. Everything is free and open source, and no account is needed. Linux works too.

**1. Get the code and the packages.** Paste this into Terminal:

```bash
git clone https://github.com/navignareddy/gpu-inference-router.git
cd gpu-inference-router
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-real.txt
```

**2. Start it.** The first start downloads the two models, about 1.1 GB.

```bash
python -m router --engine real
```

**3. Open <http://127.0.0.1:8000>.** Ask a question or choose a photo. Ctrl+C in Terminal stops the router.

**Next time,** run `cd gpu-inference-router`, `source .venv/bin/activate`, then step 2.

The small chat model makes mistakes. It was chosen to fit a free GPU, not for its knowledge.

### Without the downloads

A fake engine stands in for the models, with scripted answers and assumed timings. It is how the scheduling is developed and tested.

```bash
pip install -r requirements.txt
python -m router --demo
```

`--demo` adds sample traffic. `--slowdown 5` lets you see each step.

## Run it on a free Kaggle GPU

You need a free [Kaggle](https://www.kaggle.com) account with a verified phone number. No card is needed.

1. [Open the notebook in Kaggle](https://www.kaggle.com/kernels/welcome?src=https://github.com/navignareddy/gpu-inference-router/blob/main/notebooks/kaggle_gpu.ipynb).
2. In the settings on the right, set **Accelerator** to **GPU T4 x2** and turn **Internet** on.
3. Choose **Run All**.
4. When it finishes, download `results.zip` from the Output section.
5. Stop the session so it doesn't use up your weekly GPU hours.

## Use the API

With the router running, from another terminal:

```bash
curl -N http://127.0.0.1:8000/v1/chat -H 'Content-Type: application/json' \
  -d '{"prompt": "Hello", "app": "shop", "priority": "interactive"}'
curl --data-binary @photo.jpg 'http://127.0.0.1:8000/v1/classify?app=shop&priority=interactive'
```

| Endpoint | What it does |
|---|---|
| `POST /v1/chat` | Streams an answer token by token, or returns it whole with `"stream": false` |
| `POST /v1/classify` | Labels the JPEG or PNG sent as the request body, up to 8 MB |
| `GET /v1/models` | Lists the models |
| `GET /v1/events` | Live event stream |
| `GET /health`, `GET /metrics` | Health check and Prometheus metrics |

`priority` is `interactive`, `standard` or `batch`. At most 60 requests wait at once, and 30 from one app. Beyond that the router answers 429 with a `Retry-After` header.

## Compare the versions

```bash
python -m router.compare
```

This sends the same 10 seconds of photo traffic, about 150 a second, to each version and reads the results from their event logs. Add `--mix mixed --rate 5` for chats and photos, or `--engine real` for the real models.

| Mode | What it does |
|---|---|
| `naive` | One request at a time |
| `static` | Groups of up to 8 photos or 16 chats. New chats wait for the group to finish |
| `continuous` | Chats join and leave after every token. This is the default |

One run on the **fake engine**:

| | One at a time | Batched |
|---|---|---|
| Photos per second | 91 | 153 |
| Refused | 567 of 1,536 | 0 |
| Wait for a label, p50 | 659 ms | 29 ms |

Those step times are assumptions, so this shows that the batching logic works. It does not show how fast a GPU is.

## Replay a run

Every run saves its events in `runs/`. Use "Open a saved log" on the page to play one back, or [replay this saved run](https://navignareddy.github.io/gpu-inference-router/ui/live.html?log=replays/fake-mixed.jsonl) in your browser. Logs hold timings and app names, never prompts, answers or photos.

## Run the tests

```bash
pip install -r requirements-dev.txt
pytest
python -m router.check   # do batched answers match answers written alone? Needs the real models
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

- **Paged KV cache:** memory is handed out in small blocks as answers grow, with preemption when it runs out.
- **Deadline scheduling with fairness:** the nearest deadline goes first, and no app can crowd out the others.
- **Crash recovery:** if a GPU worker dies, its requests finish on the other GPU.

It is designed to run on two free Kaggle T4 GPUs with open-source tools only.

## Contents

| Path | What it is |
|---|---|
| [`router/`](router) | The gateway, queue, worker, engines, load generator and reports |
| [`notebooks/`](notebooks) | The Kaggle GPU run |
| [`tests/`](tests) | Tests for the scheduling rules and the HTTP API |
| [`ui/live.html`](ui/live.html) | The live page, fed by the router's events or a saved log |
| [`docs/PLAN.md`](docs/PLAN.md) | Architecture, scheduling rules, benchmarks and weekly build plan |
| [`ui/index.html`](ui/index.html) | The interactive preview |
