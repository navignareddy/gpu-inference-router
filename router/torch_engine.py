"""The real engine: Qwen2.5-0.5B-Instruct for chat and ResNet-50 for photos, on a CPU or one GPU.

Chats share one KV cache tensor per layer, one row per chat, padded on the left so every row ends
in the same column. Joining pads and appends a row. Leaving drops it. Nothing is recomputed.
"""
import asyncio
import inspect
import io
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision.models import ResNet50_Weights, resnet50
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from .engine import PROMPT_TOKENS_PER_STEP, Chat

CHAT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_PIXELS = 50_000_000


@dataclass(eq=False)
class TorchChat(Chat):
    ids: list = field(default_factory=list)  # prompt, then answer
    cache: Any = None  # its own cache until it joins the shared one
    shown: int = 0  # ids[:shown] have been turned into text
    start: int = 0  # where decoding restarts, so spaces and accents come out right


class TorchEngine:
    name = "real"

    def __init__(self, model, tokenizer, photo_net, chat_model=CHAT_MODEL, device="cpu"):
        self.model, self.tokenizer, self.photo_net = model, tokenizer, photo_net
        self.chat_model, self.photo_model, self.device = chat_model, "ResNet-50", device
        # Newer versions of transformers renamed this argument.
        takes = inspect.signature(model.forward).parameters
        self._cache_arg = "cache" if "cache" in takes else "past_key_values"
        eos = model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self._photo_weights = ResNet50_Weights.IMAGENET1K_V2
        self._prepare = self._photo_weights.transforms()
        self._thread = ThreadPoolExecutor(1, "model")  # one model step at a time, off the event loop
        self._words = threading.Lock()  # the tokenizer can't encode and decode at the same time
        self._empty()

    @classmethod
    def load(cls, chat_model=None, device=None):
        chat_model = chat_model or CHAT_MODEL
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Half precision on a GPU. The T4 has no native bfloat16, so it is fp16.
        dtype = torch.float32 if device == "cpu" else torch.float16
        model = AutoModelForCausalLM.from_pretrained(chat_model, dtype=dtype).to(device).eval()
        photo_net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).to(device, dtype).eval()
        engine = cls(model, AutoTokenizer.from_pretrained(chat_model), photo_net,
                     chat_model=chat_model.rstrip("/").split("/")[-1], device=device)
        engine.warm_up()
        return engine

    def warm_up(self):
        """The first pass on a GPU is slow. Take it before any request does."""
        chat = self.new_chat("Hi", 2)
        while not chat.done:
            self._chat_step([chat], 1)
        self._classify([torch.zeros(3, 224, 224)])

    # Photos

    def new_photo(self, data):
        try:
            image = Image.open(io.BytesIO(data))
            if image.width * image.height > MAX_PIXELS:
                raise ValueError
            image = ImageOps.exif_transpose(image).convert("RGB")
        except Exception:
            raise ValueError("That file could not be read as a photo. Use a JPEG or PNG up to 50 megapixels.")
        return self._prepare(image)

    async def classify(self, photos):
        return await self._run(self._classify, photos)

    @torch.inference_mode()
    def _classify(self, photos):
        batch = torch.stack(photos).to(self.device, next(self.photo_net.parameters()).dtype)
        scores, labels = self.photo_net(batch).float().softmax(1).max(1)
        names = self._photo_weights.meta["categories"]
        return [(names[i], round(s, 2)) for s, i in zip(scores.tolist(), labels.tolist())]

    # Chats

    def new_chat(self, prompt, max_tokens):
        with self._words:
            text = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                      tokenize=False, add_generation_prompt=True)
            ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        n = len(ids)
        return TorchChat(prompt, max_tokens, prompt_tokens=n, prompt_left=n, ids=ids, shown=n, start=n)

    async def chat_step(self, chats, slots):
        return await self._run(self._chat_step, chats, slots)

    async def _run(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self._thread, fn, *args)

    def _empty(self):
        self.rows, self.cache, self.mask = [], None, None

    @torch.inference_mode()
    def _chat_step(self, chats, slots):
        """One token for every running chat, then up to 256 prompt tokens for the ones still reading."""
        text = {}
        staying = [i for i, c in enumerate(self.rows) if c in chats]
        if not staying:
            self._empty()
        elif len(staying) < len(self.rows) and slots <= len(chats):
            self._keep(staying)  # a static batch (slots > chats) carries its finished rows to the end
        if self.rows:
            for c, token in zip(self.rows, self._next_tokens()):
                if c in chats:
                    text[c] = self._accept(c, token)
        budget = PROMPT_TOKENS_PER_STEP
        for c in chats:
            if c.prompt_left and budget:
                n = min(budget, c.prompt_left)
                budget -= n
                token = self._read_prompt(c, n)
                if not c.prompt_left:
                    text[c] = self._accept(c, token)
                    self._join(c)
        return [text.get(c) for c in chats]

    def _next_tokens(self):
        last = torch.tensor([[c.ids[-1]] for c in self.rows], device=self.device)
        position = self.mask.sum(1, keepdim=True)
        self.mask = F.pad(self.mask, (0, 1), value=1)
        logits = self._forward(last, self.cache, attention_mask=self.mask, position_ids=position)
        return logits.argmax(-1).tolist()

    def _forward(self, ids, cache, **kw):
        """Scores for the token after `ids`. The cache grows in place."""
        return self.model(input_ids=ids, use_cache=True, logits_to_keep=1, **{self._cache_arg: cache}, **kw).logits[:, -1]

    def _read_prompt(self, c, n):
        at = c.prompt_tokens - c.prompt_left
        ids = torch.tensor([c.ids[at:at + n]], device=self.device)
        if c.cache is None:
            c.cache = DynamicCache()
        c.prompt_left -= n
        return self._forward(ids, c.cache).argmax().item()

    def _accept(self, c, token):
        c.generated += 1
        ended = token in self.eos
        c.done = ended or c.generated >= c.max_tokens
        c.ids.append(token)
        with self._words:
            decode = lambda ids: self.tokenizer.decode(ids, skip_special_tokens=True)
            before, now = decode(c.ids[c.start:c.shown]), decode(c.ids[c.start:])
        if now.endswith("\ufffd") and not c.done:
            return ""  # half a character: wait for the rest
        c.start, c.shown = c.shown, len(c.ids)
        return now[len(before):]

    def _join(self, c):
        mine, c.cache = c.cache, None
        mask = torch.ones(1, mine.get_seq_length(), dtype=torch.long, device=self.device)
        if self.rows:
            width = max(mask.shape[1], self.mask.shape[1])
            pad = lambda kv: F.pad(kv, (0, 0, width - kv.shape[2], 0))
            self.cache = rebuild(torch.cat([pad(a), pad(b)]) for a, b in zip(tensors(self.cache), tensors(mine)))
            mask = torch.cat([F.pad(m, (width - m.shape[1], 0)) for m in (self.mask, mask)])
        else:
            self.cache = mine
        self.mask = mask
        self.rows = self.rows + [c]

    def _keep(self, rows):
        self.rows = [self.rows[i] for i in rows]
        mask = self.mask[rows]
        padding = int((mask.sum(0) == 0).sum())  # columns no remaining row uses, always on the left
        self.mask = mask[:, padding:]
        self.cache = rebuild(kv[rows][:, :, padding:] for kv in tensors(self.cache))


def tensors(cache):
    """Keys and values of every layer, in order."""
    return [kv for layer in cache.layers for kv in (layer.keys, layer.values)]


def rebuild(kvs):
    cache, kvs = DynamicCache(), iter(kvs)
    for i, (keys, values) in enumerate(zip(kvs, kvs)):
        cache.update(keys, values, i)
    return cache
