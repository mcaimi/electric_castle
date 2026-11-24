#!/usr/bin/env python3
"""Stand-in for ``vllm`` used by tests and GPU-less development. Standard library only.

Accepts ``vllm --version`` and ``vllm serve MODEL [--host H] [--port P] ...``; unknown flags are
ignored. Serves ``/health``, ``/metrics`` (vLLM metric names) and ``/v1/models``.

Behaviour flags (pass through ``extra_args``):

  --fake-startup-delay S      wait S seconds before listening
  --fake-crash-after S        exit with --fake-exit-code S seconds after becoming ready
  --fake-exit-code N          exit code used by --fake-crash-after (default 3)
  --fake-crash-once PATH      only crash if PATH does not exist yet (and create it)
  --fake-health-fail-after S  /health returns 500 after S seconds
  --fake-ignore-sigterm       ignore SIGTERM (forces the manager to SIGKILL)
  --fake-shutdown-delay S     take S seconds to shut down after SIGTERM
  --fake-spawn-worker         start a worker child process, like vLLM's EngineCore
  --fake-worker-setsid        put the worker in its own session so it escapes the process group
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

VERSION = "0.0.0+fake"

WORKER_CODE = (
    "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_DFL)\nwhile True: time.sleep(1)"
)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="vllm")
    parser.add_argument("--version", action="store_true")
    sub = parser.add_subparsers(dest="command")
    serve = sub.add_parser("serve")
    serve.add_argument("model")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    serve.add_argument("--tensor-parallel-size", type=int, default=1)
    serve.add_argument("--served-model-name", default=None)
    serve.add_argument("--fake-startup-delay", type=float, default=0.0)
    serve.add_argument("--fake-crash-after", type=float, default=None)
    serve.add_argument("--fake-exit-code", type=int, default=3)
    serve.add_argument("--fake-crash-once", default=None)
    serve.add_argument("--fake-health-fail-after", type=float, default=None)
    serve.add_argument("--fake-ignore-sigterm", action="store_true")
    serve.add_argument("--fake-shutdown-delay", type=float, default=0.0)
    serve.add_argument("--fake-spawn-worker", action="store_true")
    serve.add_argument("--fake-worker-setsid", action="store_true")
    args, _unknown = parser.parse_known_args(argv)
    return args


def say(message: str) -> None:
    print(f"[fake-vllm pid={os.getpid()}] {message}", flush=True)


class State:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.ready_at = time.monotonic()
        self.requests = 0

    @property
    def model_name(self) -> str:
        return str(self.args.served_model_name or self.args.model)

    def healthy(self) -> bool:
        fail_after = self.args.fake_health_fail_after
        return fail_after is None or time.monotonic() - self.ready_at < fail_after


def make_handler(state: State) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: str, content_type: str) -> None:
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            state.requests += 1
            if self.path == "/health":
                self._send(200 if state.healthy() else 500, "", "text/plain")
            elif self.path == "/metrics":
                self._send(200, metrics(state), "text/plain; version=0.0.4")
            elif self.path == "/v1/models":
                payload: dict[str, Any] = {
                    "object": "list",
                    "data": [{"id": state.model_name, "object": "model", "owned_by": "vllm"}],
                }
                self._send(200, json.dumps(payload), "application/json")
            else:
                self._send(404, json.dumps({"detail": "Not Found"}), "application/json")

        def log_message(self, format: str, *args: Any) -> None:
            say("http " + format % args)

    return Handler


def metrics(state: State) -> str:
    labels = f'engine="0",model_name="{state.model_name}"'
    return "\n".join(
        [
            "# TYPE vllm:num_requests_running gauge",
            f"vllm:num_requests_running{{{labels}}} 0.0",
            "# TYPE vllm:num_requests_waiting gauge",
            f"vllm:num_requests_waiting{{{labels}}} 0.0",
            "# TYPE vllm:kv_cache_usage_perc gauge",
            f"vllm:kv_cache_usage_perc{{{labels}}} 0.0",
            "# TYPE vllm:prompt_tokens_total counter",
            f"vllm:prompt_tokens_total{{{labels}}} {state.requests * 10}.0",
            "# TYPE vllm:generation_tokens_total counter",
            f"vllm:generation_tokens_total{{{labels}}} {state.requests * 20}.0",
            "# TYPE vllm:request_success_total counter",
            f'vllm:request_success_total{{{labels},finished_reason="stop"}} {state.requests}.0',
            f'vllm:request_success_total{{{labels},finished_reason="length"}} 1.0',
            "# TYPE vllm:time_to_first_token_seconds histogram",
            f'vllm:time_to_first_token_seconds_bucket{{{labels},le="+Inf"}} {state.requests}.0',
            f"vllm:time_to_first_token_seconds_sum{{{labels}}} {state.requests * 0.05}",
            f"vllm:time_to_first_token_seconds_count{{{labels}}} {state.requests}.0",
            "",
        ]
    )


def serve(args: argparse.Namespace) -> int:
    say(
        f"serving model={args.model} host={args.host} port={args.port} "
        f"gpu_memory_utilization={args.gpu_memory_utilization} "
        f"tp={args.tensor_parallel_size} "
        f"visible={os.environ.get('CUDA_VISIBLE_DEVICES', '')!r}"
    )
    stop = threading.Event()

    def on_signal(signum: int, _frame: Any) -> None:
        if signum == signal.SIGTERM and args.fake_ignore_sigterm:
            say("ignoring SIGTERM")
            return
        stop.set()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    worker = None
    if args.fake_spawn_worker:
        worker = subprocess.Popen(
            [sys.executable, "-c", WORKER_CODE],
            start_new_session=args.fake_worker_setsid,
        )
        say(f"worker pid={worker.pid} setsid={args.fake_worker_setsid}")

    if stop.wait(args.fake_startup_delay):
        return 0

    if args.fake_crash_once:
        marker = args.fake_crash_once
        if os.path.exists(marker):
            args.fake_crash_after = None
        else:
            open(marker, "w").close()

    state = State(args)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    say("ready")

    while not stop.wait(0.05):
        crash_after = args.fake_crash_after
        if crash_after is not None and time.monotonic() - state.ready_at >= crash_after:
            say(f"crashing with exit code {args.fake_exit_code}")
            os._exit(args.fake_exit_code)

    say("shutting down")
    time.sleep(args.fake_shutdown_delay)
    server.shutdown()
    if worker is not None and not args.fake_worker_setsid:
        worker.terminate()
        worker.wait()
    say("stopped")
    return 0


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.version:
        print(VERSION)
        return 0
    if args.command != "serve":
        print("usage: vllm serve MODEL [options]", file=sys.stderr)
        return 2
    return serve(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
