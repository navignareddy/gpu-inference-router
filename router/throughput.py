"""Raw chat speed on one GPU, this engine or vLLM, on exactly the same work.

    python -m router.throughput --write runs/jobs.json     make the work and time this engine on it
    python -P router/throughput.py --vllm runs/jobs.json   time vLLM on it, in vLLM's own environment

All prompts are ready at the start, every answer runs to its full length, and both engines get the
same model, 16-bit precision, chat limit and 96 MB of chat memory.
"""
import argparse
import json
import statistics
import time

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MEMORY = 96 * 2**20


def report(name, tokens, seconds):
    speeds = [tokens / s for s in seconds]
    print(f"{name}: {statistics.median(speeds):.0f} tokens per second "
          f"(range {min(speeds):.0f}-{max(speeds):.0f}, {tokens} tokens, {len(speeds)} runs)")


def time_router(a):
    import asyncio

    from .events import EventLog
    from .loadgen import make_traffic
    from .process import LocalEngine
    from .scheduler import Request, Scheduler
    from .torch_engine import TorchFront, TorchModel
    from .worker import Worker

    front = TorchFront.load(a.chat_model, a.device)
    model = TorchModel.load(a.blocks, a.chat_model, front.device)
    front.eos = set()  # every answer runs to its full length
    specs = [s for _, s in make_traffic(1, 10, 1000) if s["kind"] == "chat"][:a.count]
    chats = [(front.new_chat(s["prompt"], s["max_tokens"]).ids, s) for s in specs]
    with open(a.write, "w") as f:
        json.dump([{"ids": ids, "max_tokens": s["max_tokens"]} for ids, s in chats], f)

    async def once():
        n = len(specs)
        scheduler = Scheduler(EventLog(), front, gpus=1, blocks=a.blocks, mode="paged", chat_batch=a.chat_batch,
                              limit=n, app_limit=n)
        requests = [Request("chat", "speed", "batch", front.new_chat(s["prompt"], s["max_tokens"])) for s in specs]
        worker = asyncio.create_task(Worker(LocalEngine(model), scheduler, scheduler.gpus[0]).run())
        start = time.perf_counter()
        for r in requests:
            scheduler.add(r)
        for r in requests:
            while not (await r.out.get()).get("done"):
                pass
        seconds = time.perf_counter() - start
        worker.cancel()
        assert all(r.state == "finished" for r in requests)
        return seconds

    report("This engine", sum(s["max_tokens"] for s in specs), [asyncio.run(once()) for _ in range(a.runs)])


def time_vllm(a):
    from vllm import LLM, SamplingParams

    with open(a.vllm) as f:
        jobs = json.load(f)
    llm = LLM(a.chat_model or MODEL, dtype="float16", max_num_seqs=a.chat_batch, kv_cache_memory_bytes=MEMORY,
              max_model_len=2048, enable_prefix_caching=False)
    prompts = [{"prompt_token_ids": j["ids"]} for j in jobs]
    params = [SamplingParams(temperature=0, max_tokens=j["max_tokens"], ignore_eos=True) for j in jobs]
    llm.generate(prompts[:4], params[:4], use_tqdm=False)  # warm up
    seconds = []
    for _ in range(a.runs):
        start = time.perf_counter()
        done = llm.generate(prompts, params, use_tqdm=False)
        seconds.append(time.perf_counter() - start)
        assert [len(d.outputs[0].token_ids) for d in done] == [j["max_tokens"] for j in jobs]
    report("vLLM", sum(j["max_tokens"] for j in jobs), seconds)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--write", help="time this engine, and save the work to this file")
    what.add_argument("--vllm", help="time vLLM on the work in this file")
    p.add_argument("--chat-model")
    p.add_argument("--device")
    p.add_argument("--blocks", type=int, default=512, help="512 blocks are 96 MB in 16-bit precision")
    p.add_argument("--chat-batch", type=int, default=64)
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--runs", type=int, default=3)
    a = p.parse_args()
    if a.vllm:
        time_vllm(a)
    else:
        time_router(a)


if __name__ == "__main__":
    main()
