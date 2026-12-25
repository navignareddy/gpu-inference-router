"""What an engine is, and the fake one, which only sleeps and needs no GPU or download.

An engine has two halves. The front runs in the gateway and handles text and photos:

    new_chat(prompt, max_tokens) -> Chat
    new_photo(data)              -> whatever classify() takes; ValueError if it isn't a photo
    accept(chat, token)          -> the text the token adds; sets chat.done at the end

The model runs in its own process, one per GPU, and remembers nothing about requests:

    step(items)       -> the next token for each (blocks, start, tokens). It reads the tokens into
                         the chat's memory blocks, beginning at position `start`.
    classify(photos)  -> one (label, score) per photo
"""
import hashlib
import math
import time
from dataclasses import dataclass


@dataclass(eq=False)
class Chat:
    ids: list  # prompt tokens, then answer tokens
    prompt_tokens: int
    max_tokens: int
    done: bool = False
    shown: int = 0  # ids[:shown] have been turned into text
    start: int = 0  # where decoding restarts, so spaces and accents come out right

    @property
    def generated(self):
        return len(self.ids) - self.prompt_tokens


@dataclass(frozen=True)
class FakeCosts:
    """Milliseconds. These are assumptions, the same ones as the UI preview, not measurements."""

    step: float = 17
    per_chat: float = 0.35
    per_prompt_token: float = 0.1
    photo_base: float = 8
    per_photo: float = 2.2


class FakeFront:
    name = "fake"
    device = "none"
    chat_model = "fake-chat"
    photo_model = "fake-photo"

    WORDS = (
        "This answer comes from the fake engine, so the words are scripted and only the timing matters. "
        "Your request waited in the queue, joined a batch, and is now streaming back one token at a time. "
    ).split()

    def new_chat(self, prompt, max_tokens):
        n = max(1, math.ceil(len(prompt) / 4))  # about four characters per token
        return Chat([0] * n, n, max_tokens)

    def new_photo(self, data):
        return data

    def accept(self, chat, token):
        text = self.WORDS[chat.generated % len(self.WORDS)] + " "
        chat.ids.append(token)
        chat.done = chat.generated >= chat.max_tokens
        return text


class FakeModel:
    LABELS = ("sneaker", "backpack", "coffee mug", "sunglasses", "wristwatch", "desk lamp")

    def __init__(self, costs=FakeCosts(), slowdown=1.0):
        self.costs, self.slowdown = costs, slowdown

    def step(self, items):
        read = sum(len(tokens) for _, _, tokens in items if len(tokens) > 1)
        self._work(self.costs.step + self.costs.per_chat * len(items) + self.costs.per_prompt_token * read)
        return [0] * len(items)

    def classify(self, photos):
        self._work(self.costs.photo_base + self.costs.per_photo * len(photos))
        return [self._label(p) for p in photos]

    def _work(self, ms):
        time.sleep(ms * self.slowdown / 1000)

    def _label(self, photo):
        h = hashlib.sha256(photo).digest()
        return self.LABELS[h[0] % len(self.LABELS)], round(0.6 + h[1] / 255 * 0.39, 2)
