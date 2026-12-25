"""Play the same traffic through both modes and compare: python -m router.compare

Starts a fresh router for each mode, then reads the results from its event log.
"""
import argparse
import asyncio
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

from .loadgen import add_traffic_args, make_traffic, play
from .report import load, summarize, table
from .worker import MODES


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run(mode, traffic, folder):
    port, path = free_port(), folder / f"compare-{mode}.jsonl"
    url = f"http://127.0.0.1:{port}"
    server = subprocess.Popen([sys.executable, "-m", "router", "--mode", mode, "--port", str(port), "--log", str(path)],
                              stdout=subprocess.DEVNULL)
    try:
        for _ in range(100):
            if server.poll() is not None:
                sys.exit("The router did not start.")
            try:
                httpx.get(url + "/health")
                break
            except httpx.TransportError:
                time.sleep(0.1)
        else:
            sys.exit("The router did not answer within 10 seconds.")
        statuses, lag = asyncio.run(play(url, traffic))
    finally:
        server.terminate()
        server.wait()
    odd = {k: v for k, v in statuses.items() if k not in (200, 429)}
    if odd:
        print(f"Warning: unexpected replies in {mode} mode: {odd}")
    if lag > 50:
        print(f"Warning: in {mode} mode a request went out {lag:.0f} ms late, so waits may be off.")
    return summarize(load(path))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_traffic_args(p, rate=150, seconds=10, mix="photos")
    p.add_argument("--out", type=Path, default=Path("runs"), help="folder for the event logs")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    traffic = make_traffic(a.seed, a.rate, a.seconds, a.mix, a.bursty)
    print(f"{len(traffic)} requests over {a.seconds:g} s, mix {a.mix}, seed {a.seed}\n")
    print(table([run(mode, traffic, a.out) for mode in MODES]))


if __name__ == "__main__":
    main()
