"""Prometheus metrics, counted from the event log. App names stay out of the labels on purpose:
callers choose them, so they could create any number of time series. Use the log for per-app numbers."""
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class Metrics:
    def __init__(self, log, scheduler):
        self.registry = r = CollectorRegistry()
        self.requests = Counter("router_requests", "Requests by outcome", ["outcome"], registry=r)
        self.tokens = Counter("router_tokens", "Chat tokens generated", registry=r)
        self.late = Counter("router_late", "Finished requests that missed their deadline", ["priority"], registry=r)
        self.first = Histogram("router_first_result_seconds", "Arrival to first token or photo label",
                               ["kind", "priority"], registry=r,
                               buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 15, 30))
        Gauge("router_queue_depth", "Requests waiting", registry=r).set_function(lambda: len(scheduler.queue))
        used = Gauge("router_blocks_used", "Memory blocks in use", ["gpu"], registry=r)
        up = Gauge("router_gpu_up", "1 if the GPU's process is running", ["gpu"], registry=r)
        for g in scheduler.gpus:
            used.labels(g.id).set_function(lambda g=g: g.pool.used)
            up.labels(g.id).set_function(lambda g=g: g.up)
        self.moves = Counter("router_moves", "Requests sent back to the queue", ["why"], registry=r)
        log.listen(self._on)

    def _on(self, e):
        kind = e["type"]
        if kind in ("finish", "cancel", "error", "reject"):
            self.requests.labels(kind).inc()
        if kind in ("first_token", "token"):
            self.tokens.inc()
        if kind in ("preempt", "recover"):
            self.moves.labels(kind).inc()
        if kind == "finish":
            self.first.labels(e["kind"], e["priority"]).observe(e["first_ms"] / 1000)
            if not e["on_time"]:
                self.late.labels(e["priority"]).inc()
