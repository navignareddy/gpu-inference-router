# GPU Inference Router

One front door for several AI models. It decides which request runs next, on which GPU, and with how much memory, and it shows every decision live.

> **Status: planned, not built.** This repository holds the design and a UI preview that runs on a simulator. Nothing has been measured on a real GPU yet, and the numbers in the preview are not results.

![Mission control: requests flow from three apps through a queue to two GPUs, with every memory block labeled](docs/mission-control.png)

## Try the preview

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

## What the router will do

- **Continuous batching:** requests join and leave a running batch after every token.
- **Paged KV cache:** memory is handed out in small blocks as answers grow, with preemption when it runs out.
- **Deadline scheduling with fairness:** the nearest deadline goes first, and no app can crowd out the others.
- **Crash recovery:** if a GPU worker dies, its requests finish on the other GPU.

It is designed to run on two free Kaggle T4 GPUs with open-source tools only.

## Contents

| Path | What it is |
|---|---|
| [`docs/PLAN.md`](docs/PLAN.md) | Architecture, scheduling rules, benchmarks and weekly build plan |
| [`ui/index.html`](ui/index.html) | The interactive preview |
