"""Numbers worked out by hand from a tiny log."""
from router.report import cell, percentile, summarize


def test_summary():
    start = {"t": 0, "type": "start", "engine": "fake", "mode": "naive", "chat_model": "c", "photo_model": "p",
             "device": "none", "gpus": 1, "blocks": 8}
    about = dict(kind="chat", priority="interactive")
    s = summarize([
        start,
        {"t": 0, "type": "arrive", "id": "a", **about},
        {"t": 100, "type": "first_token", "id": "a"},
        {"t": 130, "type": "token", "id": "a"},
        {"t": 180, "type": "token", "id": "a"},
        {"t": 200, "type": "reject", "id": "b", **about},
        {"t": 2000, "type": "finish", "id": "a", "first_ms": 100, "on_time": True, **about},
    ])
    assert (s["offered"], s["finished"], s["refused"], s["on_time"]) == (2, 1, 1, 0.5)
    assert (s["tokens_per_s"], s["gap_p99_ms"], s["urgent_p99_ms"]) == (1.5, 50, 100)


def test_percentile_and_ranges():
    assert percentile(range(1, 101), 99) == 99 and percentile([], 50) is None
    assert cell([3, 1, 2], "{:.0f}") == "2 (1-3)" and cell([5], "{:.0f}") == "5" and cell([None], "{}") == "-"
