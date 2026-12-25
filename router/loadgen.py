"""Send traffic to a running router: python -m router.loadgen --rate 8 --seconds 20

Requests go out on schedule even when the router is behind. Waiting for replies first
would hide the queueing. The same seed always gives the same traffic.
"""
import argparse
import asyncio
import json
import random
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

PHOTO = Path(__file__).with_name("sample.jpg").read_bytes()
NOTES = ("Our shop sells shoes, bags and lamps. Orders ship in two days and returns are free for a month. "
         "Most questions are about sizes, delivery times and how to clean leather. ")
QUESTIONS = ("Write a friendly reply to a customer who asks about delivery.", "Suggest names for a new backpack.",
             "Explain how to clean leather shoes.", "Write a product description for a desk lamp.",
             "What should a customer check before returning an item?")
APPS = ("shop", "support", "catalog")


def make_traffic(seed, rate, seconds, mix="mixed", bursty=False, flood=0):
    """A list of (send time in seconds, request) with random arrivals at the given average rate."""
    if flood:
        rng = random.Random(seed + 1)
        extra = [(t, chat(rng, "flood", "interactive", (60, 160), (80, 200))) for t, _ in make_traffic(seed + 1, flood, seconds)]
        return sorted(make_traffic(seed, rate, seconds, mix, bursty) + extra, key=lambda x: x[0])
    rng = random.Random(seed)
    out, t = [], 0.0
    peak = rate * 3 if bursty else rate
    while True:
        t += rng.expovariate(peak)
        if t >= seconds:
            return out
        # Bursty: three times the average for 2 seconds in every 8, a third of it otherwise.
        if bursty and t % 8 >= 2 and rng.random() > 1 / 9:
            continue
        out.append((t, photo(rng) if mix == "photos" else mixed(rng)))


def photo(rng):
    return dict(kind="photo", app=rng.choice(APPS), priority="interactive")


def mixed(rng):
    x = rng.random()
    if x < 0.5:
        if rng.random() < 0.35:
            return dict(kind="photo", app="shop", priority="interactive")
        return chat(rng, "shop", "interactive", (20, 90), (30, 120))
    if x < 0.8:
        return chat(rng, "support", "standard", (60, 180), (60, 200))
    if rng.random() < 0.4:
        return dict(kind="photo", app="catalog", priority="batch")
    return chat(rng, "catalog", "batch", (100, 240), (120, 256))


def chat(rng, app, priority, prompt, answer):
    """Prompt and answer are (fewest, most) tokens. A real model may stop before its limit."""
    notes = (NOTES * 20)[:4 * rng.randint(*prompt)]  # about four characters per token
    return dict(kind="chat", app=app, priority=priority,
                prompt=f"{notes}\n\n{rng.choice(QUESTIONS)}", max_tokens=rng.randint(*answer))


def encode(spec):
    """The whole HTTP request as bytes, made ahead of time so that sending costs almost nothing."""
    if spec["kind"] == "photo":
        path, kind, body = f"/v1/classify?app={spec['app']}&priority={spec['priority']}", "image/jpeg", PHOTO
    else:
        path, kind = "/v1/chat", "application/json"
        body = json.dumps({k: v for k, v in spec.items() if k != "kind"}).encode()
    head = f"POST {path} HTTP/1.1\r\nHost: router\r\nContent-Type: {kind}\r\n" \
           f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
    return head.encode() + body


async def send(host, port, request):
    """Send one request and read the whole reply. Plain sockets, because a full HTTP client is too slow here."""
    try:
        reader, writer = await asyncio.open_connection(host, port)
        try:
            writer.write(request)
            status = await reader.readline()
            while await reader.read(65536):
                pass
            return int(status.split()[1])
        finally:
            writer.close()
    except (OSError, IndexError, ValueError) as e:
        return type(e).__name__


async def play(url, traffic):
    """Send everything on time. Returns the count of each status and the worst send delay in ms."""
    to = urlsplit(url)
    requests = [(t, encode(spec)) for t, spec in traffic]
    start, tasks, lag = time.monotonic(), [], 0.0
    for t, request in requests:
        await asyncio.sleep(max(0, start + t - time.monotonic()))
        lag = max(lag, time.monotonic() - start - t)
        tasks.append(asyncio.create_task(send(to.hostname, to.port, request)))
    return Counter(await asyncio.gather(*tasks)), lag * 1000


def add_traffic_args(p, rate, seconds, mix):
    p.add_argument("--rate", type=float, default=rate, help="average requests per second")
    p.add_argument("--seconds", type=float, default=seconds)
    p.add_argument("--mix", choices=("mixed", "photos"), default=mix)
    p.add_argument("--bursty", action="store_true")
    p.add_argument("--flood", type=float, default=0,
                   help="extra requests per second from one more app that marks everything interactive")
    p.add_argument("--seed", type=int, default=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    add_traffic_args(p, rate=5, seconds=20, mix="mixed")
    a = p.parse_args()
    statuses, lag = asyncio.run(play(a.url, make_traffic(a.seed, a.rate, a.seconds, a.mix, a.bursty, a.flood)))
    print("Replies by status:", dict(statuses))
    print(f"Latest send was {lag:.0f} ms behind schedule.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
