# What I learned building a GPU inference router

A shopping app wants to run a chat model and a photo model on two GPUs. If each GPU handles one request at a time, users wait a minute for a reply. This project puts one router in front of both GPUs. It decides which request runs next, where, and with how much memory.

I measured what each idea is worth on two free Kaggle T4 GPUs, with Qwen2.5-0.5B for chat and ResNet-50 for photos.

![Speed and on-time share for five versions of the server](ladder.svg)

## Batching is the first big win

A GPU can write the next word for many chats in nearly the time it takes for one. Grouping up to 16 chats raised the speed from 65 to 502 tokens per second.

Plain groups have a flaw: a finished chat holds its place until the slowest one is done. Letting chats join and leave after every token took the speed to 892.

## Memory decided how many chats could run

Each running chat keeps its history in GPU memory. The simple approach reserves room for the longest possible answer, and most of that is never used. The paged version hands out memory in blocks of 16 tokens as a chat grows. If the blocks run out, it pauses a less urgent chat, which later rereads its text and carries on.

In the same 96 MB, one GPU went from 22 chats at once to 49. Now the router kept up with all 613 requests, and the median wait fell from 3.3 s to 0.10 s.

The 96 MB limit is deliberate. This model is far too small to fill a T4, so the limit stands in for a larger model or longer chats.

## Deadlines only matter when something has to wait

Each request has a deadline: 0.5, 2 or 15 seconds to its first result, depending on its priority. The last version runs the nearest deadline first and gives each app a fair share.

On the main test it changed nothing, because nothing was late. So I added an app that floods the router with 15 extra requests a second, all marked urgent:

| During the flood | Arrival order | Deadlines and fair shares |
|---|---|---|
| Other apps' requests on time | 49% | 99.5% |
| All requests on time | 26% | 58% |
| Tokens per second | 1,347 | 1,272 |
| Slowest 1% wait at least | 4.8 s | 10.7 s |

The price is 6% of the speed and a longer wait for the slowest requests. [Watch the flood](https://navignareddy.github.io/gpu-inference-router/ui/live.html?log=replays/gpu-flood.jsonl).

## How it holds up as load grows

| Requests per second | Tokens per second | Wait, p50 | Wait, p99 | On time |
|---|---|---|---|---|
| 4 | 301 | 73 ms | 116 ms | 100% |
| 7 | 522 | 76 ms | 139 ms | 100% |
| 10 | 694 | 79 ms | 148 ms | 100% |
| 13 | 907 | 82 ms | 154 ms | 100% |
| 16 | 1,114 | 86 ms | 176 ms | 100% |

Two GPUs were not full even at the top of this table. One GPU on the bursty 16-a-second test was: it reached 694 tokens per second, refused about a quarter of the requests and had 47% on time.

## Killing a GPU

The router keeps every word of every answer, and the GPU processes remember nothing about requests. So when one dies, the other rereads the text and continues. I killed a GPU's process 12 seconds into the test, three times. About 10 requests moved each time, work resumed in 0.13 s, and all 222 finished. [Watch it happen](https://navignareddy.github.io/gpu-inference-router/ui/live.html?log=replays/gpu-crash.jsonl).

If the router itself crashes, running requests are lost.

## What vLLM does better

vLLM is a widely used open-source engine. On one GPU, with the same model, precision, memory limit and 200 chats, it wrote 2,329 tokens per second. Mine wrote 706, about 30%. vLLM compiles the model and uses GPU code written for paged memory. Mine runs standard PyTorch and copies each chat's blocks together at every step. I have not measured how much each difference accounts for.

## Do the answers change?

I compared 50 answers with the plain model's, token by token. 46 were identical, short of my 95% goal. In the other four, the model's top two choices were tied or one rounding step apart in 16-bit precision, so a different batch can tip the choice.

## What these numbers don't show

- The traffic is generated, with random arrivals and bursts. I have not replayed real traffic.
- It is one small chat model on one kind of GPU.
- The sender and the router ran on the same machine, so there is no network delay.
- Two GPUs gave 1.8 times the speed of one in an earlier run that kept both full. The final traffic did not fill two, so it can't confirm that.

Every number is a median of three runs, except the answer check, which ran once. They come from the [Kaggle notebook](../notebooks/kaggle_gpu.ipynb) at commit `f184469`, which anyone can run for free.
