# GPU Inference Router

One front door for several AI models. It decides which request runs next, on which GPU, and with how much memory, and it shows every decision live.

> **Status: working, not benchmarked yet.** The router runs two real open-source models, Qwen2.5-0.5B for chat and ResNet-50 for photos, with one process per GPU. Batching, paged memory, deadline scheduling and crash recovery all work. GPU benchmarks come next.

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
3. Choose **Save Version**, then **Save & Run All**. It runs in the background for most of an hour, so you can close the page.
4. When it finishes, download `results.zip` from that version's Output.
5. Stop any open session so it doesn't use up your weekly GPU hours.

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

## Shut down a GPU mid-answer

![The live page: a queue, two GPUs with their running chats, and every memory block colored by priority](docs/live.png)

```bash
python -m router --demo
```

Send a question on the page, then press **Shut down** on the GPU that holds the white blocks. The answer carries on from the other GPU, and the first one restarts a few seconds later. To see it with the real models, use `python -m router --engine real --gpus 2`, which runs two copies on a Mac and needs about 6 GB of free memory.

## Compare the versions

Each mode adds one idea to the one before it:

| Mode | What it adds |
|---|---|
| `naive` | Nothing. One request at a time on each GPU |
| `static` | Groups of up to 8 photos or 16 chats. A chat group is closed until all of it is done |
| `continuous` | Chats join and leave after every token |
| `paged` | A chat holds only the memory it uses, in blocks of 16 tokens, and is paused if they run out |
| `deadline` | Nearest deadline first, with a fair share per app. This is the default |

To send the same traffic to all five and compare them:

```bash
python -m router.compare --bursty
```

Results are read from each run's event log. Add `--engine real` for the real models, or `--mix photos --rate 150` for photos only.

One run on the **fake engine**, two GPUs, 174 requests over 20 seconds:

| | Tokens per second | Wait for the first result, p50 | On time |
|---|---|---|---|
| One at a time | 106 | 38.4 s | 4% |
| + batching | 283 | 13.4 s | 31% |
| + continuous batching | 436 | 6.5 s | 47% |
| + paged memory | 655 | 0.05 s | 74% |
| + deadline scheduling | 656 | 0.05 s | 96% |

The step times are assumptions, so this shows that each idea does its job. It does not show how fast a GPU is. The last step is meant to raise the on-time share and leave the speed alone.

## Replay a run

Every run saves its events in `runs/`. Use "Open a saved log" on the page to play one back, or [replay this saved run](https://navignareddy.github.io/gpu-inference-router/ui/live.html?log=replays/fake-mixed.jsonl) in your browser. Logs hold timings and app names, never prompts, answers or photos.

## Run the tests

```bash
pip install -r requirements-dev.txt
pytest
python -m router.check   # do batched answers match answers written alone? Needs the real models
```

## Try the design preview

This page simulates the router in the browser, with nothing to install. The live page above shows the real one.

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

## How it works

- **The gateway decides, the GPUs compute.** Each GPU has its own process that remembers nothing about requests. If it dies, the gateway still has every word and finishes the work elsewhere.
- **Memory is really paged.** Each GPU has one fixed pool of blocks per model layer, and a chat's memory can sit in any of them. The pool is kept small on purpose (96 MB with the real models), to stand in for larger models and longer chats.
- **Late requests step back** instead of blocking ones that can still be on time.
- **Not covered:** if the gateway itself crashes, running requests are lost.

## What comes next

Benchmarks on two free Kaggle T4 GPUs, a comparison with vLLM, and a recorded GPU run to replay.

## Contents

| Path | What it is |
|---|---|
| [`router/`](router) | The gateway, scheduler, GPU processes, engines, load generator and reports |
| [`notebooks/`](notebooks) | The Kaggle GPU run |
| [`tests/`](tests) | Tests for the scheduling rules and the HTTP API |
| [`ui/live.html`](ui/live.html) | The live page, fed by the router's events or a saved log |
| [`docs/PLAN.md`](docs/PLAN.md) | Architecture, scheduling rules, benchmarks and weekly build plan |
| [`ui/index.html`](ui/index.html) | The interactive preview |
