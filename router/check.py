"""Does batching change the answers? python -m router.check

Answers 50 questions with the plain model one at a time, then again through the engine with chats
joining and leaving, and compares them word piece by word piece. Both always pick the likeliest token.
"""
import argparse
import random
import sys

import torch

from .torch_engine import TorchEngine

TOPICS = ("rain", "a bicycle", "the moon", "bread", "a battery", "sleep", "gold", "a rainbow", "chess", "salt")
ASKS = ("What is {}?", "Write two sentences about {}.", "List three facts about {}.",
        "Explain {} to a child, then to an engineer.", "Why do people care about {}?")


def alone(engine, prompt, max_tokens):
    ids = torch.tensor([engine.new_chat(prompt, max_tokens).ids], device=engine.device)
    out = engine.model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_tokens, do_sample=False,
                                temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                                pad_token_id=next(iter(engine.eos)))
    return out[0, ids.shape[1]:].tolist()


def together(engine, jobs, seed=1, most=16):
    """Run the jobs with random arrivals so that batches keep changing."""
    rng, waiting, running, chats = random.Random(seed), list(jobs), [], []
    while waiting or running:
        for _ in range(rng.choice((0, 0, 1, 3))):
            if waiting and len(running) < most:
                chats.append(engine.new_chat(*waiting.pop(0)))
                running.append(chats[-1])
        if running:
            engine._chat_step(running, len(running))
            running = [c for c in running if not c.done]
    return [c.ids[c.prompt_tokens:] for c in chats]


@torch.inference_mode()
def gap(engine, prompt, answer):
    """How far apart the two likeliest next tokens are after this much of the answer."""
    ids = torch.tensor([engine.new_chat(prompt, 1).ids + answer], device=engine.device)
    first, second = engine.model(input_ids=ids).logits[0, -1].float().topk(2).values.tolist()
    return first - second


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device")
    p.add_argument("--chat-model")
    p.add_argument("--count", type=int, default=50)
    a = p.parse_args()
    engine = TorchEngine.load(a.chat_model, a.device)
    prompts = [ask.format(topic) for ask in ASKS for topic in TOPICS][:a.count]
    jobs = [(q, 16 + 12 * (i % 5)) for i, q in enumerate(prompts)]
    expected = [alone(engine, *job) for job in jobs]
    same = 0
    for (prompt, _), want, got in zip(jobs, expected, together(engine, jobs)):
        if want == got:
            same += 1
            continue
        at = next((i for i, (x, y) in enumerate(zip(want, got)) if x != y), min(len(want), len(got)))
        print(f"Differs at token {at}: {prompt!r}. The top two choices there were {gap(engine, prompt, want[:at]):.4f} apart.")
    print(f"{same} of {len(jobs)} answers are identical ({engine.chat_model} on {engine.device}).")
    sys.exit(same < 0.95 * len(jobs))


if __name__ == "__main__":
    main()
