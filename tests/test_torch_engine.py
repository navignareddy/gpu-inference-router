"""The real engine's code, on a tiny untrained model. Skipped when torch is not installed."""
import asyncio
import io
import random
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("torchvision")

from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50
from transformers import Qwen2Config, Qwen2ForCausalLM

from router.check import alone, together
from router.torch_engine import TorchFront, TorchModel


class Letters:
    """One token per byte, so answers can stop halfway through a character."""

    def apply_chat_template(self, messages, **kw):
        return messages[0]["content"]

    def __call__(self, text, **kw):
        return {"input_ids": list(text.encode())}

    def decode(self, ids, **kw):
        return bytes(i for i in ids if i < 256).decode(errors="replace")


@pytest.fixture(scope="module")
def front():
    return TorchFront(Letters(), [257])


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(1)  # quicker for a model this small
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=258, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2, eos_token_id=257, pad_token_id=257)
    return TorchModel(Qwen2ForCausalLM(config).double().eval(), resnet50(num_classes=1000).eval(), blocks=60)


def test_answers_match_running_alone_through_joins_and_pauses(front, model):
    rng = random.Random(0)
    jobs = [("".join(rng.choices("abcdefgh ", k=rng.choice((3, 40, 700)))), rng.randint(1, 60)) for _ in range(40)]
    answers, pauses = asyncio.run(together(front, model, jobs, blocks=60, pause=0))
    assert answers == [alone(front, model, *job) for job in jobs]
    assert pauses > 0


def test_blocks_can_be_in_any_order_and_are_safe_to_reuse(front, model):
    prompt = front.new_chat("the quick brown fox jumps over it", 1).ids  # 33 tokens
    model.pool.pool[0].fill_(1e3)  # leftovers from another chat
    first = model.step([([0, 1, 2], 0, prompt)])
    model.pool.pool[1].fill_(1e3)
    assert model.step([([41, 7, 59], 0, prompt[:20])]) and model.step([([41, 7, 59], 20, prompt[20:])]) == first


def test_the_pool_is_the_size_the_plan_says():
    from router.torch_engine import PagedCache
    qwen = Qwen2Config(hidden_size=896, num_hidden_layers=24, num_attention_heads=14, num_key_value_heads=2)
    assert PagedCache(qwen, 512, "cpu", torch.float16).bytes // 2**20 == 96


def test_text_waits_for_whole_characters(front):
    c = front.new_chat("x", 10)
    assert [front.accept(c, b) for b in "é!".encode()] == ["", "é", "!"]


def test_photos_are_prepared_the_way_the_model_expects(front, model):
    photo = Path(__file__).parent.parent / "router" / "sample.jpg"
    ready = ResNet50_Weights.IMAGENET1K_V2.transforms()(Image.open(photo).convert("RGB"))[None]
    with torch.inference_mode():
        score, label = model.photo_net(ready).softmax(1).max(1)
    name = ResNet50_Weights.IMAGENET1K_V2.meta["categories"][label]
    assert model.classify([front.new_photo(photo.read_bytes())]) == [(name, round(score.item(), 2))]


def test_photos(front, model):
    buffer = io.BytesIO()
    Image.new("RGBA", (300, 80), "red").save(buffer, "PNG")
    results = model.classify([front.new_photo(buffer.getvalue())] * 3)
    assert len(results) == 3 and all(isinstance(label, str) and 0 <= score <= 1 for label, score in results)
    with pytest.raises(ValueError):
        front.new_photo(b"not a photo")
