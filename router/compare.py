"""Play the same traffic through each mode and compare: python -m router.compare

Starts a fresh router for each mode, then reads the results from its event log.
"""
import argparse
import asyncio
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

from .__main__ import add_engine_args
from .loadgen import add_traffic_args, make_traffic, play
from .report import load, summarize, table
from .scheduler import MODES


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def play_and_kill(url, traffic, kill_at):
    async def kill():
        await asyncio.sleep(kill_at)
        async with httpx.AsyncClient() as client:
            await client.post(url + "/v1/gpus/0/kill")

    killer = asyncio.create_task(kill()) if kill_at else None
    result = await play(url, traffic)
    if killer:
        await killer
    return result


def run(mode, traffic, path, extra, kill_at=None):
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    server = subprocess.Popen([sys.executable, "-m", "router", "--mode", mode, "--port", str(port), "--log", str(path), *extra],
                              stdout=subprocess.DEVNULL)
    try:
        for _ in range(6000):
            if server.poll() is not None:
                sys.exit("The router did not start.")
            try:
                if httpx.get(url + "/health").status_code == 200:
                    break
            except httpx.TransportError:
                pass
            time.sleep(0.1)
        else:
            sys.exit("The router did not answer within 10 minutes.")
        statuses, lag = asyncio.run(play_and_kill(url, traffic, kill_at))
    finally:
        server.terminate()
        server.wait()
    odd = {k: v for k, v in statuses.items() if k not in (200, 429)}
    if odd:
        print(f"Warning: unexpected replies in {mode} mode: {odd}")
    if lag > 100:
        print(f"DO NOT USE the {mode} numbers: requests went out up to {lag:.0f} ms late. This computer could not "
              "send them on time, so the router never got the full load. Try a lower --rate.")
    return {**summarize(load(path)), "log": path.name, "sent_late_ms": round(lag)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_traffic_args(p, rate=8, seconds=20, mix="mixed")
    p.add_argument("--out", type=Path, default=Path("runs"), help="folder for the event logs")
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--kill-at", type=float, help="kill GPU 0 this many seconds into the traffic")
    p.add_argument("--repeat", type=int, default=1, help="play the traffic this many times and show the median and range")
    add_engine_args(p)
    a = p.parse_args()
    extra = ["--engine", a.engine]
    for flag, value in (("--device", a.device), ("--chat-model", a.chat_model), ("--gpus", a.gpus), ("--blocks", a.blocks),
                        ("--chat-batch", a.chat_batch)):
        extra += [flag, str(value)] if value else []
    a.out.mkdir(parents=True, exist_ok=True)
    traffic = make_traffic(a.seed, a.rate, a.seconds, a.mix, a.bursty, a.flood)
    print(f"{len(traffic)} requests over {a.seconds:g} s, mix {a.mix}, seed {a.seed}\n")
    runs = [run(mode, traffic, a.out / f"compare-{mode}-{i}.jsonl", extra, a.kill_at)
            for i in range(1, a.repeat + 1) for mode in a.modes]  # in turn, so a slow spell hits every mode
    (a.out / "summary.json").write_text(json.dumps({"traffic": vars(a) | {"out": str(a.out)}, "runs": runs}, indent=1))
    print(table(runs))


if __name__ == "__main__":
    main()
