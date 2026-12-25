"""Send traffic to a running router: python -m router.loadgen --rate 8 --seconds 20

Requests go out on schedule even when the router is behind. Waiting for replies first
would hide the queueing. The same seed always gives the same traffic.
"""
import argparse
import asyncio
import random
import time
from collections import Counter

import httpx

PHOTO = b"\xff\xd8\xff\xe0" + bytes(2048)  # the fake engine never decodes it
APPS = ("shop", "support", "catalog")


def make_traffic(seed, rate, seconds, mix="mixed", bursty=False):
    """A list of (send time in seconds, request) with random arrivals at the given average rate."""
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
    return dict(kind="chat", app=app, priority=priority,
                prompt="word" * rng.randint(*prompt), max_tokens=rng.randint(*answer))


async def send(client, spec):
    try:
        if spec["kind"] == "photo":
            r = await client.post("/v1/classify", content=PHOTO,
                                  params={"app": spec["app"], "priority": spec["priority"]})
            return r.status_code
        async with client.stream("POST", "/v1/chat", json={k: v for k, v in spec.items() if k != "kind"}) as r:
            async for _ in r.aiter_bytes():
                pass
            return r.status_code
    except httpx.HTTPError as e:
        return type(e).__name__


async def play(url, traffic):
    """Send everything on time. Returns the count of each status and the worst send delay in ms."""
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(base_url=url, limits=limits, timeout=120) as client:
        start, tasks, lag = time.monotonic(), [], 0.0
        for t, spec in traffic:
            await asyncio.sleep(max(0, start + t - time.monotonic()))
            lag = max(lag, time.monotonic() - start - t)
            tasks.append(asyncio.create_task(send(client, spec)))
        return Counter(await asyncio.gather(*tasks)), lag * 1000


def add_traffic_args(p, rate, seconds, mix):
    p.add_argument("--rate", type=float, default=rate, help="average requests per second")
    p.add_argument("--seconds", type=float, default=seconds)
    p.add_argument("--mix", choices=("mixed", "photos"), default=mix)
    p.add_argument("--bursty", action="store_true")
    p.add_argument("--seed", type=int, default=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    add_traffic_args(p, rate=5, seconds=20, mix="mixed")
    a = p.parse_args()
    statuses, lag = asyncio.run(play(a.url, make_traffic(a.seed, a.rate, a.seconds, a.mix, a.bursty)))
    print("Replies by status:", dict(statuses))
    print(f"Latest send was {lag:.0f} ms behind schedule.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
