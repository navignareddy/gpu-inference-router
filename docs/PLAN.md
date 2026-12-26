# GPU Inference Router (with the Pyre engine)

> One front door for several AI models. It decides who runs next, on which GPU, and with how much memory, and it shows every decision live.

**Build window:** weeks 5-8 (assumes 25-30 hours a week)
**Status:** built and measured. The results are in section 11 and the [write-up](WRITEUP.md). Two recorded GPU runs can be [replayed in the browser](https://navignareddy.github.io/gpu-inference-router/ui/live.html?log=replays/gpu-crash.jsonl). There is also a [two-minute demo video](https://navignareddy.github.io/gpu-inference-router/docs/demo.mp4).
**Cost:** $0. Every platform has a free tier that needs no card, and every tool is open source.
**UI preview:** [`ui/index.html`](../ui/index.html), running on simulated data.

## 1. The problem and the user

A shopping app has a chat model and a product-photo model. Running each on its own server wastes GPU time, and handling requests one at a time makes users wait. The router gives the app one address, batches the work, and shares two GPUs between both models.

Three apps send it work, and they want different things:

| App | Sends | Needs |
|---|---|---|
| Shop app | Short chats and product photos | A reply while the shopper is still looking |
| Support bot | Longer answers | A steady reply within a couple of seconds |
| Catalog job | Overnight bulk text and photos | Everything done eventually, cheaply |

## 2. What makes this project stand out

1. **A feature ladder.** One chart shows what each idea is worth: one at a time, then batching, continuous batching, paged cache, and deadline scheduling. Most projects only show the final number.
2. **Deadline scheduling.** The headline result is the share of requests that finish on time, not only raw speed.
3. **A crash you can cause.** Kill a GPU worker while answers are streaming. The other GPU finishes them.
4. **Fairness you can see.** Let one app flood the router and watch the others stay on time.
5. **One event log runs everything.** The live UI, the benchmarks and the public replay all read the same recorded events, so the demo can't drift from the data.

## 3. What changed from the last version

| Gap | Fix |
|---|---|
| Chat was tied to GPU 0 and photos to GPU 1, so there was nothing to route | Both models load on both GPUs, and the router picks per request (section 5) |
| The cache would never fill a 16 GB GPU | A deliberate cache limit of 96 MB per GPU (section 6) |
| No rules for fairness, preemption, disconnects or crashes | All written down (sections 7 and 8) |
| Benchmarks had no targets, token gaps, fairness test or bursty load | Added, with pass marks (section 11) |
| Week 8 held the whole UI and all benchmarks | Metrics, event log and a basic UI start in week 5 (section 10) |

## 4. Scope

| Week | Must have |
|---|---|
| 5 | Fake engine, gateway, queue, event log, basic UI, naive baseline, photo batching |
| 6 | Pyre: continuous batching for a small language model, token streaming |
| 7 | Paged cache, two GPUs, deadline scheduling, crash recovery |
| 8 | Benchmarks, UI polish, public replay, video, write-up |

**Stretch, only after week 8 is done:** prefix caching, ONNX Runtime comparison, Rust gateway, model hot-swap, TensorRT, custom kernels.

**Cut first if time runs short:** the fairness test, then the vLLM comparison. Never cut the ladder or the crash demo.

## 5. How it works

```mermaid
flowchart LR
  A[Shop app] --> G[Gateway]
  B[Support bot] --> G
  C[Catalog job] --> G
  G --> Q[Deadline queue]
  Q --> S[Scheduler and router]
  S --> W0
  S --> W1
  subgraph W0[Worker on GPU 0]
    P0[Pyre: chat]
    R0[ResNet-50: photos]
  end
  subgraph W1[Worker on GPU 1]
    P1[Pyre: chat]
    R1[ResNet-50: photos]
  end
  W0 -- tokens, heartbeats --> S
  W1 -- tokens, heartbeats --> S
  S --> E[Event log]
  E --> U[Live UI]
  E --> M[Benchmarks]
  E --> Y[Public replay]
```

- **One process per GPU.** Each worker loads both models. A crash in one can't take down the gateway or the other GPU.
- **Dynamic batching for photos.** Wait up to 15 ms or until 8 photos arrive. Photo batches and text steps take turns, so neither starves the other.
- **Continuous batching for chat.** After each token step, remove finished requests and admit new ones.
- **Prompt chunks.** Read at most 256 prompt tokens per step, so a long prompt doesn't freeze everyone else's stream.
- **Routing.** Among healthy GPUs with enough free blocks, pick the lowest score: share of batch slots used, plus share of cache blocks used, plus waiting photos divided by 16.

### API

`POST /v1/chat` (streaming), `POST /v1/classify`, `GET /v1/models`, `GET /v1/events` (live event stream), `GET /health`, `GET /metrics`

Each request may set `app` and `priority`. Overload returns status 429 with a `Retry-After` header.

### Event log

One JSON line per event: time, event type, request, app, GPU, batch size, blocks held.

`arrive, dispatch, grow, first_token, token, preempt, recover, finish, reject, cancel, error, worker_down, worker_up`

## 6. Memory: making the hard part happen

Qwen2.5-0.5B has 24 layers, 2 key/value heads and a head size of 64 ([published config](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json)). In 16-bit precision:

`24 layers x 2 (key and value) x 2 heads x 64 x 2 bytes = 12,288 bytes, or 12 KB per token`

So 64 chats of 1,000 tokens need about 750 MB, and a 16 GB T4 would never fill. The project sets its own limit instead:

| Setting | Block size | Blocks per GPU | Cache per GPU | Holds about |
|---|---|---|---|---|
| UI demo | 16 tokens, 192 KB | 128 | 24 MB | 2,000 tokens |
| Benchmark | 16 tokens, 192 KB | 512 | 96 MB | 8,000 tokens |
| No pressure (control) | 16 tokens, 192 KB | 8,192 | 1.5 GB | 131,000 tokens |

Always report which setting was used. Say plainly that the limit is artificial, and that it stands in for larger models and longer chats, where the cache really does fill the GPU.

**Why paging helps:** without it, each chat must reserve room for its longest possible answer. With it, a chat holds only what it has used, so more chats fit in the same memory.

## 7. Scheduling rules

**Priority sets the deadline.** There is one queue, not three.

| Priority | First token (or photo label) due within |
|---|---|
| Interactive | 0.5 s |
| Standard | 2 s |
| Batch | 15 s |

1. **Order:** nearest deadline first.
2. **Already late:** a late request steps back by 10 seconds. Requests that can still make it go first, and the late one is not forgotten.
3. **Fairness:** count work per app (1 per prompt token, 2 per output token). An app more than 1,500 ahead of the least-served waiting app sits out until the others catch up. This is a simplified form of the [Virtual Token Counter](https://arxiv.org/abs/2401.00588v2). An app returning from idle starts level and can't save up credit.
4. **Queue limit:** 60 requests in total, and at most 30 from one app. Beyond that, return 429.
5. **Preemption, when blocks run out:** pause the least urgent class first, and within it the request that started most recently. Free its blocks, keep its words, and re-read them when it resumes.
6. **No thrashing:** avoid pausing the same request more than twice, and keep 4 blocks spare when admitting new work.

## 8. When things go wrong

| Event | What the router does |
|---|---|
| User disconnects | Cancel before the next token step and free the blocks |
| Worker crashes | Notice an exited process at once, or after 2 seconds without a heartbeat (500 ms gave a busy laptop too little room). Requeue its requests with the words so far, and finish them on the other GPU |
| Same token sent twice | Tokens are numbered, so the gateway drops repeats |
| Both GPUs are down | Hold the queue up to its limit, then return 429 |
| GPU runs out of real memory | Fail that one step, requeue the batch, and lower the batch limit |
| Gateway crashes | Not covered. Running requests are lost, and the write-up says so |

After a recovery, the continued text may differ slightly from an uninterrupted run, because batch size can change 16-bit rounding. Measure how often it happens instead of promising it never does.

## 9. Free and open-source tools

Limits checked on 25 December 2026. They change, so check again in week 5.

| Job | Tool | License or limit |
|---|---|---|
| Chat model | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Apache 2.0, free download |
| Photo model | ResNet-50 from torchvision | Open source; pre-trained on ImageNet |
| Model code | PyTorch, Hugging Face Transformers | Open source |
| Gateway | Python, FastAPI, asyncio | Open source |
| GPUs | [Kaggle Notebooks](https://www.kaggle.com/code), two T4s | Free with phone verification. [Reported](https://fastero.com/blog/kaggle-gpu) at about 30 GPU hours a week and 12 hours a session. Your own quota page is the authority |
| Backup GPU | [Google Colab](https://research.google.com/colaboratory/faq.html) | Free, but a GPU is not guaranteed. One GPU only, so no scaling test |
| Comparison | [vLLM](https://github.com/vllm-project/vllm) | Open source; test on a T4 in week 5 |
| Real traffic pattern | [BurstGPT](https://github.com/hpmll/burstgpt) | CC BY 4.0, credit it |
| Metrics | Prometheus client, optional local Grafana | Open source |
| Load testing | Your own asyncio replayer | A closed-loop tool hides queueing delay |
| UI | React, TypeScript, Vite, Tailwind | Open source |
| Fonts | Red Hat Display, Text and Mono | Open Font License |
| Code and checks | GitHub public repository and [Actions](https://docs.github.com/en/billing/concepts/product-billing/github-actions) | Standard runners are free for public repositories |
| Public demo | [GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits) | Free for public repositories, about 100 GB a month |

**Staying at $0:** don't add a card anywhere. Skip Colab Pro, paid model APIs, larger GitHub runners and cloud GPU trials.

**T4 limits:** the T4 has no native bfloat16, which is the format these weights ship in. Load them as fp16 and check the output against fp32 on a few prompts first.

**GPU budget:** aim for 10 hours a week or less. Build everything against the fake engine on a laptop, and use GPU time only for real runs.

## 10. Build plan

| Week | Work | Proof it works |
|---|---|---|
| 5 | Fake engine with adjustable step times. Gateway, queue, event log, live flow in the UI. Naive baseline, then ResNet-50 batching. Try vLLM on a T4 for one hour | Batched photos beat one at a time. The UI replays a saved log |
| 6 | Token loop, admit and remove mid-batch, streaming, disconnects. Playground in the UI | Same output as generating alone, with greedy decoding, on at least 95% of 50 prompts, with every mismatch explained |
| 7 | Block allocator, custom attention reads, second GPU, deadlines, preemption, crash recovery. Memory view in the UI | 10,000 random events with no leaked block. A killed worker loses no requests |
| 8 | Final benchmarks, ladder chart, public replay, video, write-up. No new features | A stranger understands it in 2 minutes |

**Week 7 is the hardest, so build it in this order:** allocator, admission by free blocks, second GPU, deadlines, crash recovery, then real paged attention. If paged attention stalls, keep the allocator for memory accounting and admission control, and describe it as exactly that.

**Tests that run free on every push:** the allocator, the scheduler rules and crash recovery all run against the fake engine, with no GPU needed.

## 11. Benchmarks and targets

**Targets are goals.** Results are medians of three recorded runs on two Kaggle T4s, at commit `f184469` unless a row says otherwise.

| Measure | Target | Result |
|---|---|---|
| Tokens per second vs one at a time | At least 4x | 16x (1,046 against 65) |
| Continuous vs static batching, mixed answer lengths | At least 1.5x | 1.8x (892 against 502) |
| Paged vs reserved cache, same 96 MB | At least 1.3x more chats at once | 2.2x (49 against 22) |
| Share of vLLM's throughput on the same T4 | At least 30% | 30% (706 against 2,329) |
| Time to first token, interactive, p50 and p99 | p99 under 500 ms at 70% of peak load | p50 86 ms, p99 154 ms at 907 tokens per second. That is about 70% of the most measured in this mode (1,272) |
| Time between tokens, p50 and p99 | p99 under 150 ms | p50 35 ms, p99 77 ms at the same load |
| Requests on time | At least 95% at 70% of peak load | 100% at the same load |
| Scaling from 1 to 2 GPUs | At least 1.7x | 1.8x in an earlier run that kept both GPUs full (commit `73b58e7`, 16 chats at most). In the final run two GPUs kept up with all the traffic, so its 1.5x is not a limit |
| Fairness: on-time drop for the quiet apps during a flood | Under 10 points | Half a point, from 100% to 99.5%. Without deadline scheduling it fell to 49% |
| Recovery after a killed worker | Work restarts within 2 s, no request lost | 0.13 s (0.15 s at worst in three runs), no request lost |
| Peak GPU memory | Within the set limit | Chat memory is one fixed 96 MB pool. Total GPU memory was not recorded |

### The feature ladder

Run the same saved traffic through five versions and change one thing at a time.

| Version | Tokens per second | On time |
|---|---|---|
| One at a time | 65 | 1% |
| + batching | 502 | 19% |
| + continuous batching | 892 | 40% |
| + paged cache | 1,047 | 100% |
| + deadline scheduling | 1,046 | 100% |

The last step was expected to improve the on-time share. It did not here, because paged memory already kept up with this traffic. It does during a flood.

### Traffic

1. **Steady:** random arrivals at a fixed average rate.
2. **Bursty:** three times the average for 2 seconds in every 8.
3. **Real:** a slice of BurstGPT, sped up or slowed down to fit two T4s. Not run yet.
4. **Flood:** one app sends far more than its share and marks it all interactive.

Send requests on schedule even when the server is behind. Waiting for replies first would hide the queueing you want to measure.

**Record with every result:** model, GPU, precision, cache limit, prompt and answer lengths, code version and traffic file. Run each test at least 3 times and show the spread. For vLLM, use the same model, precision, cache limit and traffic.

## 12. UI: mission control

The [clickable preview](../ui/index.html) already runs these scheduling rules on a simulated engine. Download the file and open it in a browser.

| Part | What it shows |
|---|---|
| Live flow | Requests move from three apps into the queue and on to a GPU. Color is priority, round means photo |
| Queue | Sorted by deadline, with time left on each request and the reason each GPU was picked |
| Memory view | Every cache block on both GPUs, labeled with its owner |
| Kill switch | Shut down a GPU mid-answer and watch its requests move |
| Captions | One plain sentence about what just happened |
| Playground | Ask a question or pick a photo, then see where its time went |
| Controls | Users, bursts, a flooding app, queue order, slow motion |
| Race | The same 40 questions through a naive server and the router |
| Ladder | What each feature adds |

**Look:** the Aurora palette. Midnight indigo background, white for the user's own request and main actions, and rose, violet and cyan for the three priorities. Rose also marks the router's own result in the race and the ladder. Graphite and Paper (light) are one click away. The priority colors were checked for color blindness and always carry a label too.

**Moving to the real thing:** keep the layout and swap the simulator for `/v1/events`. Add photo upload at that point.

## 13. Hosting for free

An always-on GPU is not realistic for free, so there are three ways to see it:

1. **Public replay** on GitHub Pages: recorded GPU runs played through the same UI, labeled "recorded".
2. **Laptop mode:** one command starts the real router with the fake engine, so anyone can click the kill switch.
3. **Kaggle notebook:** the reproducible GPU version.

Do not tunnel a public service out of a free notebook. Colab's free tier restricts using it mainly through a separate web UI, and Kaggle's terms should be read before trying anything similar.

## 14. Risks

| Risk | Plan |
|---|---|
| GPU quota runs out | Fake engine for most work; benchmark runs scripted and under an hour |
| No GPU available | Save results after every run; don't leave final runs to the last two days |
| vLLM's current version won't run on a T4 | Find out in week 5. Pin an older version, or drop the comparison and say why |
| Paged attention stalls | Use the fallback in section 10 |
| Scope creep | No stretch item until week 8 is done |

## 15. Two-minute demo script

Everything runs in a browser, so no GPU is needed while recording. Open these in tabs first: the [crash replay](https://navignareddy.github.io/gpu-inference-router/ui/live.html?log=replays/gpu-crash.jsonl), the [flood replay](https://navignareddy.github.io/gpu-inference-router/ui/live.html?log=replays/gpu-flood.jsonl) and the README on GitHub.

| Time | Show | Say |
|---|---|---|
| 0:00 | The README's ladder chart | "Two GPUs, one shopping app. Handling one request at a time, users wait a minute. With this router, a tenth of a second." |
| 0:20 | The crash replay, pressing Restart | "This is a recording of a real run on two free GPUs. Pink is urgent, violet is standard, teal can wait. Each small square is a block of GPU memory." |
| 0:40 | GPU 0 goes down, 13 seconds into the replay | "I killed this GPU. Its answers move to the other one and carry on from the same word. Nothing was lost." |
| 1:00 | The flood replay, at the app cards | "Now one app floods the router. The other apps stay on time, because each app gets a fair share." |
| 1:30 | The ladder chart again | "Paged memory was the biggest step: twice as many chats in the same memory." |
| 1:45 | The vLLM line in the README | "vLLM is still three times faster on one GPU. It uses GPU code written for paged memory." |

## 16. Interview questions to prepare

1. Static vs dynamic vs continuous batching?
2. Why does the KV cache limit concurrency, and why did you cap yours?
3. What do you do when blocks run out? Why recompute instead of copying to CPU memory?
4. Why is time to first token different from throughput?
5. Nearest deadline first can collapse under overload. How did you handle that?
6. How can fairness and deadlines conflict, and which wins here?
7. What happens to a half-written answer when its GPU dies?
8. Why is vLLM faster, and what did you learn from it?

## 17. Skills and resume bullet

**Skills:** Python, PyTorch, CUDA concepts, LLM serving, asyncio, scheduling, fault tolerance, Prometheus, performance benchmarking, React.

> Built a two-GPU inference router with continuous batching, paged KV-cache management and deadline scheduling, reaching 16x the throughput of one-at-a-time serving, keeping other apps' requests 99.5% on time while one app floods the router, and recovering from a GPU worker crash with no lost requests.

Do not carry over the earlier A100, under 10 ms or TensorRT figures unless you reproduce them in this build. Never quote numbers from the simulated preview as results.
