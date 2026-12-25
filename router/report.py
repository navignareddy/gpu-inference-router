"""Turn an event log into a short summary: python -m router.report runs/some.jsonl"""
import json
import math
import sys


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def percentile(values, p):
    """Nearest-rank percentile."""
    values = sorted(values)
    return values[max(0, math.ceil(p / 100 * len(values)) - 1)] if values else None


def summarize(events):
    of = lambda *types: [e for e in events if e["type"] in types]
    arrivals, finishes = of("arrive"), of("finish")
    offered = len(arrivals) + len(of("reject"))
    seconds = (finishes[-1]["t"] - of("arrive", "reject")[0]["t"]) / 1000 if finishes else 0
    waits = [e["first_ms"] for e in finishes]
    rate = lambda n: n / seconds if seconds else 0
    return {
        "engine": events[0]["engine"],
        "mode": events[0]["mode"],
        "ran_on": "{chat_model} and {photo_model} on {gpus} x {device}, {blocks} blocks each".format(**events[0]),
        "offered": offered,
        "finished": len(finishes),
        "refused": len(of("reject")),
        "paused": len(of("preempt")),
        "photos_per_s": rate(sum(e["kind"] == "photo" for e in finishes)),
        "tokens_per_s": rate(len(of("first_token", "token"))),
        "wait_p50_ms": percentile(waits, 50),
        "wait_p99_ms": percentile(waits, 99),
        # A refused, cancelled or failed request counts as missed.
        "on_time": sum(e["on_time"] for e in finishes) / offered if offered else None,
    }


ROWS = [
    ("Requests sent", "offered", "{:.0f}"),
    ("Finished", "finished", "{:.0f}"),
    ("Refused (429)", "refused", "{:.0f}"),
    ("Paused for memory or urgency", "paused", "{:.0f}"),
    ("Photos per second", "photos_per_s", "{:.0f}"),
    ("Tokens per second", "tokens_per_s", "{:.0f}"),
    ("Wait for first result, p50 ms", "wait_p50_ms", "{:.0f}"),
    ("Wait for first result, p99 ms", "wait_p99_ms", "{:.0f}"),
    ("On time, share of all sent", "on_time", "{:.0%}"),
]


def table(summaries):
    lines = [f"{'':32}" + "".join(f"{s['mode']:>12}" for s in summaries)]
    for title, key, fmt in ROWS:
        cells = ("-" if s[key] is None else fmt.format(s[key]) for s in summaries)
        lines.append(f"{title:32}" + "".join(f"{c:>12}" for c in cells))
    if any(s["engine"] == "fake" for s in summaries):
        lines.append("\nFake engine: these timings come from assumed costs. They are not GPU results.")
    else:
        lines.append("\n" + "\n".join(sorted({s["ran_on"] for s in summaries})))
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print(table([summarize(load(p)) for p in sys.argv[1:]]))
