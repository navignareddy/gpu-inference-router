"""Engines run the models. The fake one here only sleeps, so it needs no GPU and no download.
The real one is in torch_engine.py. Both have the same methods:

    new_chat(prompt, max_tokens)  -> a Chat
    new_photo(data)               -> whatever classify() takes; ValueError if it isn't a photo
    classify(photos)              -> one (label, score) per photo
    chat_step(chats, slots)       -> one piece of text or None per chat; sets chat.done at the end
"""
import asyncio
import hashlib
import math
from dataclasses import dataclass

PROMPT_TOKENS_PER_STEP = 256


@dataclass(eq=False)
class Chat:
    """What the engine knows about one chat."""

    prompt: str
    max_tokens: int
    prompt_tokens: int = 0
    prompt_left: int = 0
    generated: int = 0
    done: bool = False


@dataclass(frozen=True)
class FakeCosts:
    """Milliseconds. These are assumptions, the same ones as the UI preview, not measurements."""

    step: float = 17
    per_chat: float = 0.35
    per_prompt_token: float = 0.1
    photo_base: float = 8
    per_photo: float = 2.2


class FakeEngine:
    name = "fake"
    device = "none"
    chat_model = "fake-chat"
    photo_model = "fake-photo"

    LABELS = ("sneaker", "backpack", "coffee mug", "sunglasses", "wristwatch", "desk lamp")
    WORDS = (
        "This answer comes from the fake engine, so the words are scripted and only the timing matters. "
        "Your request waited in the queue, joined a batch, and is now streaming back one token at a time. "
    ).split()

    def __init__(self, costs=FakeCosts(), slowdown=1.0):
        self.costs = costs
        self.slowdown = slowdown

    def new_chat(self, prompt, max_tokens):
        tokens = max(1, math.ceil(len(prompt) / 4))  # about four characters per token
        return Chat(prompt, max_tokens, prompt_tokens=tokens, prompt_left=tokens)

    def new_photo(self, data):
        return data

    async def classify(self, photos):
        await self._work(self.costs.photo_base + self.costs.per_photo * len(photos))
        return [self._label(p) for p in photos]

    async def chat_step(self, chats, slots):
        """One model step. `slots` can exceed len(chats): a static batch still pays for finished rows."""
        budget = PROMPT_TOKENS_PER_STEP
        tokens = []
        for c in chats:
            if c.prompt_left:
                n = min(budget, c.prompt_left)
                c.prompt_left -= n
                budget -= n
                if c.prompt_left:
                    tokens.append(None)
                    continue
            tokens.append(self.WORDS[c.generated % len(self.WORDS)] + " ")
            c.generated += 1
            c.done = c.generated >= c.max_tokens
        read = PROMPT_TOKENS_PER_STEP - budget
        await self._work(self.costs.step + self.costs.per_chat * slots + self.costs.per_prompt_token * read)
        return tokens

    async def _work(self, ms):
        await asyncio.sleep(ms * self.slowdown / 1000)

    def _label(self, photo):
        h = hashlib.sha256(photo).digest()
        return self.LABELS[h[0] % len(self.LABELS)], round(0.6 + h[1] / 255 * 0.39, 2)
