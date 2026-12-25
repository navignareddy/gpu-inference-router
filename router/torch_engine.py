"""The real engine: Qwen2.5-0.5B-Instruct for chat and ResNet-50 for photos, on a CPU or a GPU.

Chat memory is paged. Each GPU has one fixed pool of blocks per layer, and a chat's keys and values
live in whichever blocks the scheduler gave it, in any order. For each layer, a step writes its new
entries into the pool, then gathers every chat's entries through its list of blocks.
"""
import inspect
import io

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.transforms.functional import center_crop, normalize, resize
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, GenerationConfig

from .engine import Chat
from .scheduler import BLOCK

CHAT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PHOTO_RECIPE = ResNet50_Weights.IMAGENET1K_V2.transforms()
MAX_PIXELS = 50_000_000


def pick_device(name=None):
    return name or ("cuda" if torch.cuda.is_available() else "cpu")


class TorchFront:
    """Text and photo handling. Runs in the gateway and needs no GPU."""

    name = "real"
    photo_model = "ResNet-50"

    def __init__(self, tokenizer, eos, chat_model=CHAT_MODEL, device="cpu"):
        self.tokenizer, self.eos = tokenizer, set(eos)
        self.chat_model, self.device = chat_model.rstrip("/").split("/")[-1], device

    @classmethod
    def load(cls, chat_model=None, device=None):
        chat_model = chat_model or CHAT_MODEL
        eos = GenerationConfig.from_pretrained(chat_model).eos_token_id
        return cls(AutoTokenizer.from_pretrained(chat_model), eos if isinstance(eos, list) else [eos],
                   chat_model, pick_device(device))

    def new_photo(self, data):
        try:
            image = Image.open(io.BytesIO(data))
            if image.width * image.height > MAX_PIXELS:
                raise ValueError
            image = ImageOps.exif_transpose(image).convert("RGB")
        except Exception:
            raise ValueError("That file could not be read as a photo. Use a JPEG or PNG up to 50 megapixels.")
        # The model's own recipe, minus the arithmetic, which the GPU does faster.
        return np.asarray(center_crop(resize(image, [PHOTO_RECIPE.resize_size[0]]), PHOTO_RECIPE.crop_size))

    def new_chat(self, prompt, max_tokens):
        text = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                  tokenize=False, add_generation_prompt=True)
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        n = len(ids)
        return Chat(ids, n, max_tokens, shown=n, start=n)

    def accept(self, c, token):
        c.ids.append(token)
        c.done = token in self.eos or c.generated >= c.max_tokens
        decode = lambda ids: self.tokenizer.decode(ids, skip_special_tokens=True)
        before, now = decode(c.ids[c.start:c.shown]), decode(c.ids[c.start:])
        if now.endswith("\ufffd") and not c.done:
            return ""  # half a character: wait for the rest
        c.start, c.shown = c.shown, len(c.ids)
        return now[len(before):]


class TorchModel:
    """Both models on one GPU. Runs in that GPU's process."""

    def __init__(self, chat, photo_net, blocks, device="cpu"):
        self.chat, self.photo_net, self.device = chat, photo_net, device
        self.pool = PagedCache(chat.config, blocks, device, chat.dtype)
        # Newer versions of transformers renamed this argument.
        takes = inspect.signature(chat.forward).parameters
        self._cache_arg = "cache" if "cache" in takes else "past_key_values"
        self._labels = ResNet50_Weights.IMAGENET1K_V2.meta["categories"]

    @classmethod
    def load(cls, blocks, chat_model=None, device=None, threads=None):
        device = pick_device(device)
        if threads:
            torch.set_num_threads(threads)
        # Half precision on a GPU. The T4 has no native bfloat16, so it is fp16.
        dtype = torch.float32 if device == "cpu" else torch.float16
        chat = AutoModelForCausalLM.from_pretrained(chat_model or CHAT_MODEL, dtype=dtype).to(device).eval()
        photo_net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).to(device, dtype).eval()
        model = cls(chat, photo_net, blocks, device)
        # The first pass on a GPU is slow. Take it before any request does.
        model.step([([0], 0, [0, 0]), ([1], 0, [0])])
        model.classify([np.zeros((224, 224, 3), np.uint8)])
        return model

    @torch.inference_mode()
    def classify(self, photos):
        batch = torch.stack([torch.from_numpy(np.array(p)) for p in photos])
        batch = batch.to(self.device).permute(0, 3, 1, 2).to(next(self.photo_net.parameters()).dtype) / 255
        batch = normalize(batch, PHOTO_RECIPE.mean, PHOTO_RECIPE.std)
        scores, labels = self.photo_net(batch).float().softmax(1).max(1)
        return [(self._labels[i], round(s, 2)) for s, i in zip(scores.tolist(), labels.tolist())]

    @torch.inference_mode()
    def step(self, items):
        """Two passes at most: one for chats writing a token, one for chats reading their prompts."""
        out = [None] * len(items)
        writing = [i for i, (_, _, tokens) in enumerate(items) if len(tokens) == 1]
        reading = [i for i, (_, _, tokens) in enumerate(items) if len(tokens) > 1]
        for group in filter(None, (writing, reading)):
            for i, token in zip(group, self._forward([items[i] for i in group])):
                out[i] = token
        return out

    def _forward(self, items):
        lengths = [len(t) for _, _, t in items]
        width = max(lengths)
        tokens = torch.tensor([t + [0] * (width - len(t)) for _, _, t in items], device=self.device)
        start = torch.tensor([[s] for _, s, _ in items], device=self.device)
        position = start + torch.arange(tokens.shape[1], device=self.device)
        self.pool.aim([blocks for blocks, _, _ in items], position, lengths)
        seen = torch.arange(self.pool.slots.shape[1], device=self.device)  # each token sees itself and what came before
        mask = (seen <= position[:, :, None])[:, None]
        ends = torch.tensor(lengths, device=self.device) - 1  # each row's last real token
        keep, which = ends.unique(return_inverse=True)
        logits = self.chat(input_ids=tokens, position_ids=position, attention_mask=mask, use_cache=True,
                           logits_to_keep=keep, **{self._cache_arg: self.pool}).logits
        return logits[torch.arange(len(items), device=self.device), which].argmax(-1).tolist()


class PagedCache(DynamicCache):
    """Keys and values for one GPU, in a fixed pool of blocks. Block b holds slots b*16 to b*16+15."""

    def __init__(self, config, blocks, device, dtype):
        super().__init__()
        size = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.spare = blocks * BLOCK  # one extra slot that catches writes from padding
        shape = (config.num_hidden_layers, self.spare + 1, config.num_key_value_heads, size)
        self.pool = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(2)]
        self.slots = self.new = None

    def aim(self, blocks, position, lengths):
        """Choose the chats for the next pass, and where their new tokens go."""
        used = int(position.max()) // BLOCK + 1
        table = torch.tensor([(b + [0] * used)[:used] for b in blocks], device=position.device)  # the mask hides padding
        self.slots = (table[:, :, None] * BLOCK + torch.arange(BLOCK, device=position.device)).flatten(1)
        self.slots = self.slots[:, :int(position.max()) + 1]
        padding = torch.arange(position.shape[1], device=position.device) >= torch.tensor(lengths, device=position.device)[:, None]
        self.new = self.slots.gather(1, position).masked_fill(padding, self.spare)

    def update(self, keys, values, layer_idx, *args, **kwargs):
        full = []
        for pool, fresh in zip(self.pool, (keys, values)):
            pool[layer_idx][self.new] = fresh.transpose(1, 2)
            full.append(pool[layer_idx][self.slots].transpose(1, 2))
        return tuple(full)

    def get_seq_length(self, layer_idx=0):
        return 0  # positions are always given, so nothing needs to be guessed from here

    @property
    def bytes(self):
        return sum(p.numel() * p.element_size() for p in self.pool)
