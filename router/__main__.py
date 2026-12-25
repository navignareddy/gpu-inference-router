"""Start the router: python -m router --demo"""
import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import uvicorn

from .engine import FakeEngine
from .gateway import create_app
from .worker import MODES


def positive(text):
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be above 0")
    return value


def add_engine_args(p):
    p.add_argument("--engine", choices=("fake", "real"), default="fake",
                   help="fake needs no download; real runs Qwen2.5-0.5B and ResNet-50")
    p.add_argument("--device", help="cpu, cuda or mps for the real engine (default: cuda if there is one, else cpu)")
    p.add_argument("--chat-model", help="another chat model name or folder for the real engine")


def make_engine(a):
    if a.engine == "fake":
        return FakeEngine(slowdown=a.slowdown)
    try:
        from .torch_engine import TorchEngine
    except ImportError as e:
        sys.exit(f"The real engine needs more packages ({e.name} is missing). Run: pip install -r requirements-real.txt")
    print("Loading the models. The first time also downloads about 1.1 GB.", flush=True)
    return TorchEngine.load(chat_model=a.chat_model, device=a.device)


def main():
    p = argparse.ArgumentParser(prog="python -m router", description="Start the router.")
    p.add_argument("--mode", choices=MODES, default="continuous")
    add_engine_args(p)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--slowdown", type=positive, default=1.0, help="multiply the fake engine's step times, e.g. 5 to watch it work")
    p.add_argument("--log", type=Path, help="where to save the event log (default: a new file in runs/)")
    p.add_argument("--demo", action="store_true", help="also send steady sample traffic")
    a = p.parse_args()
    path = a.log or Path("runs") / f"{datetime.now():%Y%m%d-%H%M%S}-{a.mode}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{a.port}"
    engine = make_engine(a)
    app = create_app(engine, mode=a.mode, log_path=path)
    server = Server(uvicorn.Config(app, host="127.0.0.1", port=a.port, log_level="warning",
                                   timeout_graceful_shutdown=1))
    server.on_ready = lambda: print(f"Router is up at {url} ({a.mode} mode, {engine.chat_model} on {engine.device}). Ctrl+C stops it.\n"
                                    f"Event log: {path}", flush=True)
    if a.demo:
        rate = 0.3 if engine.device in ("cpu", "mps") else 3 / a.slowdown  # a laptop runs the real model slowly
        server.sidecar = [sys.executable, "-m", "router.loadgen", "--url", url, "--rate", str(rate), "--seconds", "3600"]
    server.run()


class Server(uvicorn.Server):
    """Runs the sample traffic only while the server is really listening."""

    on_ready = staticmethod(lambda: None)
    sidecar = None
    _child = None

    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started:
            self.on_ready()
            if self.sidecar:
                self._child = subprocess.Popen(self.sidecar, stdout=subprocess.DEVNULL)

    async def shutdown(self, sockets=None):
        if self._child:
            self._child.terminate()
            self._child.wait()
        await super().shutdown(sockets=sockets)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
