"""Does batching change the answers? python -m router.check

Answers 50 questions with the plain model one at a time, then again through the router with chats
joining, leaving and being paused for memory, and compares them token by token. Both always pick the likeliest token.
"""
import argparse
import asyncio
import random
import sys

import torch

from .events import EventLog
from .process import LocalEngine
from .scheduler import DEADLINES, Request, Scheduler
from .torch_engine import TorchFront, TorchModel
from .worker import Worker

TOPICS = ("rain", "a bicycle", "the moon", "bread", "a battery", "sleep", "gold", "a rainbow", "chess", "salt")
ASKS = ("What is {}?", "Write two sentences about {}.", "List three facts about {}.",
        "Explain {} to a child, then to an engineer.", "Why do people care about {}?")


def alone(front, model, prompt, max_tokens):
    """The answer from the plain model, with none of this project's code in the way."""
    ids = torch.tensor([front.new_chat(prompt, max_tokens).ids], device=model.device)
    out = model.chat.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_tokens, do_sample=False,
                              temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                              pad_token_id=next(iter(front.eos)))
    return out[0, ids.shape[1]:].tolist()


async def together(front, model, jobs, blocks, seed=1, pause=0.05):
    """The answers from the router, with random arrivals and priorities. Also counts pauses."""
    rng, log = random.Random(seed), EventLog()
    scheduler = Scheduler(log, front, gpus=1, blocks=blocks, limit=len(jobs), app_limit=len(jobs))
    worker = asyncio.create_task(Worker(LocalEngine(model), scheduler, scheduler.gpus[0]).run())
    requests = []
    for job in jobs:
        requests.append(Request("chat", "check", rng.choice(list(DEADLINES)), front.new_chat(*job)))
        scheduler.add(requests[-1])
        await asyncio.sleep(rng.choice((0, 0, pause)))
    for r in requests:
        while not worker.done() and not (await r.out.get()).get("done"):
            pass
    worker.cancel()
    return [r.payload.ids[r.payload.prompt_tokens:] for r in requests], sum(r.pauses for r in requests)


@torch.inference_mode()
def gap(front, model, prompt, answer):
    """How far apart the two likeliest next tokens are after this much of the answer."""
    ids = torch.tensor([front.new_chat(prompt, 1).ids + answer], device=model.device)
    first, second = model.chat(input_ids=ids).logits[0, -1].float().topk(2).values.tolist()
    return first - second


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device")
    p.add_argument("--chat-model")
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--blocks", type=int, default=48, help="small on purpose, so that chats get paused")
    a = p.parse_args()
    front = TorchFront.load(a.chat_model, a.device)
    model = TorchModel.load(a.blocks, a.chat_model, front.device)
    prompts = [ask.format(topic) for ask in ASKS for topic in TOPICS][:a.count]
    jobs = [(q, 16 + 12 * (i % 5)) for i, q in enumerate(prompts)]
    expected = [alone(front, model, *job) for job in jobs]
    answers, pauses = asyncio.run(together(front, model, jobs, a.blocks))
    same = 0
    for (prompt, _), want, got in zip(jobs, expected, answers):
        if want == got:
            same += 1
            continue
        at = next((i for i, (x, y) in enumerate(zip(want, got)) if x != y), min(len(want), len(got)))
        print(f"Differs at token {at}: {prompt!r}. The top two choices there were {gap(front, model, prompt, want[:at]):.4f} apart.")
    print(f"{same} of {len(jobs)} answers are identical ({front.chat_model} on {front.device}, {pauses} pauses).")
    sys.exit(same < 0.95 * len(jobs))


if __name__ == "__main__":
    main()
