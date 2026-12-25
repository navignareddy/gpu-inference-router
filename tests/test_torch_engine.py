"""The real engine's code, on a tiny untrained model. Skipped when torch is not installed."""
import io
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("torchvision")

from PIL import Image
from torchvision.models import resnet50
from transformers import Qwen2Config, Qwen2ForCausalLM

from router.check import alone, together
from router.torch_engine import TorchEngine


class Letters:
    """One token per byte, so answers can stop halfway through a character."""

    def apply_chat_template(self, messages, **kw):
        return messages[0]["content"]

    def __call__(self, text, **kw):
        return {"input_ids": list(text.encode())}

    def decode(self, ids, **kw):
        return bytes(i for i in ids if i < 256).decode(errors="replace")


@pytest.fixture(scope="module")
def engine():
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=258, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2, eos_token_id=257, pad_token_id=257)
    return TorchEngine(Qwen2ForCausalLM(config).double().eval(), Letters(), resnet50(num_classes=1000).eval())


def test_answers_match_running_alone_while_chats_join_and_leave(engine):
    rng = random.Random(0)
    jobs = [("".join(rng.choices("abcdefgh ", k=rng.choice((3, 40, 700)))), rng.randint(1, 30)) for _ in range(40)]
    assert together(engine, jobs) == [alone(engine, *job) for job in jobs]


def test_a_static_batch_carries_finished_rows_and_a_new_one_starts_clean(engine):
    short, long = engine.new_chat("one", 1), engine.new_chat("three", 6)
    engine._chat_step([short, long], 2)
    for _ in range(5):
        engine._chat_step([long], 2)
        assert len(engine.rows) == 2
    fresh = engine.new_chat("new", 4)
    while not fresh.done:
        engine._chat_step([fresh], 1)
    assert engine.rows == [fresh]
    for c, job in ((long, ("three", 6)), (fresh, ("new", 4))):
        assert c.ids[c.prompt_tokens:] == alone(engine, *job)


def test_leaving_frees_the_columns_only_that_chat_used(engine):
    long, short = engine.new_chat("x" * 200, 9), engine.new_chat("hi", 9)
    engine._chat_step([long, short], 2)
    assert engine.mask.shape == (2, 200)
    engine._chat_step([short], 1)
    assert engine.mask.shape == (1, 3) and engine.mask.all()


def test_text_waits_for_whole_characters(engine):
    c = engine.new_chat("x", 10)
    pieces = [engine._accept(c, b) for b in "é!".encode()]
    assert pieces == ["", "é", "!"]


def test_photos(engine):
    buffer = io.BytesIO()
    Image.new("RGBA", (300, 80), "red").save(buffer, "PNG")
    results = engine._classify([engine.new_photo(buffer.getvalue())] * 3)
    assert len(results) == 3 and all(isinstance(label, str) and 0 <= score <= 1 for label, score in results)
    with pytest.raises(ValueError):
        engine.new_photo(b"not a photo")
