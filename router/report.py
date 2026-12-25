"""Turn an event log into a short summary: python -m router.report runs/some.jsonl"""
import json
import math
import statistics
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
    urgent = {e["id"] for e in arrivals if e["priority"] == "interactive"}
    last, gaps = {}, []
    for e in of("first_token", "token"):
        if e["id"] in last:
            gaps.append(e["t"] - last[e["id"]])
        last[e["id"]] = e["t"]
    rate = lambda n: n / seconds if seconds else 0
    return {
        "engine": events[0]["engine"],
        "mode": events[0]["mode"],
        "ran_on": "{chat_model} and {photo_model} on {gpus} x {device}, {blocks} blocks each".format(**{"blocks": "unlimited", **events[0]}),
        "offered": offered,
        "finished": len(finishes),
        "refused": len(of("reject")),
        "paused": len(of("preempt")),
        "photos_per_s": rate(sum(e["kind"] == "photo" for e in finishes)),
        "tokens_per_s": rate(len(of("first_token", "token"))),
        "wait_p50_ms": percentile(waits, 50),
        "wait_p99_ms": percentile(waits, 99),
        "urgent_p99_ms": percentile([e["first_ms"] for e in finishes if e["id"] in urgent], 99),
        "gap_p99_ms": percentile(gaps, 99),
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
    ("Same, interactive only, p99 ms", "urgent_p99_ms", "{:.0f}"),
    ("Time between tokens, p99 ms", "gap_p99_ms", "{:.0f}"),
    ("On time, share of all sent", "on_time", "{:.0%}"),
]


def table(runs):
    """One column per mode. Several runs of a mode become their median, with the range in brackets."""
    modes = list(dict.fromkeys(s["mode"] for s in runs))
    width = 12 if len(runs) == len(modes) else 20
    lines = [f"{'':32}" + "".join(f"{m:>{width}}" for m in modes)]
    for title, key, fmt in ROWS:
        cells = (cell([s[key] for s in runs if s["mode"] == m], fmt) for m in modes)
        lines.append(f"{title:32}" + "".join(f"{c:>{width}}" for c in cells))
    if any(s["engine"] == "fake" for s in runs):
        lines.append("\nFake engine: these timings come from assumed costs. They are not GPU results.")
    else:
        lines.append("\n" + "\n".join(sorted({s["ran_on"] for s in runs})))
    return "\n".join(lines)


def cell(values, fmt):
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    text = fmt.format(statistics.median(values))
    return text if len(values) == 1 else f"{text} ({fmt.format(min(values))}-{fmt.format(max(values))})"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print(table([summarize(load(p)) for p in sys.argv[1:]]))
