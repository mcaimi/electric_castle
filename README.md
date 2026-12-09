# Electric Castle

Manager and REST API for vLLM instances running on shared GPUs. Run LLMs on local GPUs, share GPUs across instances, expose OpenAI-compatible inference endpoints.

## Purpose

AI Inference is expensive, especially for small-to-medium deployments that do not need extreme scale. GPUs are premium resources and usage needs to be maximised.

Plus, in many enviroments, simplicity still wins over enterprise features: this project aims to be a simple solution to a seemingly hard problem: expose LLMs to application in a straightforward way.

Key drivers:

- Easy, small-to-medium sized deployment on Linux servers: manage the lifecycle of one or more models on shared GPUs effortlessly via API
- LLM deployments are mostly static, so no overengineering in the management machinery is needed. Especially for single multi-gpu linux nodes.

These are naturally followed by the last key driver:

- No Kubernetes, **never**. Performant inference is hard enough without having to manage a big cluster which for many use cases is overkill.

## A word of caution

This project aims to support Linux machines with these configurations:

1- NVIDIA

- Single NVIDIA Cards on Single Nodes
- Multiple NVIDIA Cards on Single Nodes
- NVIDIA Cards with MIG (Single/Multiple per Node)

2- AMD

- Single and Multiple AMD Accelerators on Linux Nodes

3- Apple Metal devices (for development purposes currently)

4- Fake Devices (used in synthetic tests)

I currently **do not own** any NVIDIA or AMD card, so I tested only the Apple backend on real hardware.

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- A fairly recent Linux distribution (arch, fedora, debian... you choose)
- Accelerator cards for any real work

## Quick start

```bash
uv sync
uv run electric-castle serve
```

The server listens on `0.0.0.0:8800` by default.

| Endpoint | Purpose |
|---|---|
| `GET /healthz` | Liveness |
| `GET /readyz` | Readiness (startup finished, database reachable) |
| `/api/v1/instances` | Create, list, update, start, stop, restart, delete vLLM instances |
| `POST /api/v1/scheduling/plan` | Dry-run GPU placement |
| `GET /api/v1/gpus` | GPU and MIG slice inventory with reservations, live telemetry and per-process memory |
| `POST /api/v1/gpus/rescan` | Re-enumerate devices, for example after changing a MIG layout |
| `GET /api/v1/nodes` | Nodes with their runtime profiles and vLLM versions |
| `GET /api/v1/runtimes` | Runtime profiles; `/{name}` details, `/{name}/models` cached Hugging Face models, `/{name}/env` (admin) |
| `POST /api/v1/runtimes/rescan` | Re-validate runtime profiles (`vllm --version`), for example after upgrading vLLM; `/{name}/rescan` for one |
| `GET /api/v1/events` | Lifecycle event log |
| `GET /api/v1/metrics/summary` | GPU and instance resource and serving metrics (JSON) |
| `GET /api/v1/instances/{ref}/metrics` | Metrics of one instance |
| `GET /api/v1/prometheus/targets` | Prometheus `http_sd` targets for the vLLM instances |
| `GET /metrics` | Prometheus exposition of the manager (open unless `auth.metrics_require_auth`) |
| `/api/v1/api-keys` | API key management |
| `GET /api/v1/openapi.json` | OpenAPI schema |
| `GET /api/v1/docs` | Swagger UI |
| `GET /api/v1/redoc` | ReDoc |

All `/api/v1` endpoints except the docs require `Authorization: Bearer <token>`. Create the first
admin key with the CLI:

```bash
uv run electric-castle apikey create --name admin --scope admin
```

Then create an instance. A fraction-mode request shares a GPU; `"mode": "whole"` with
`"count": N` gives N dedicated GPUs with tensor parallelism:

```bash
curl -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"name": "qwen", "model": "Qwen/Qwen2.5-0.5B-Instruct", "gpu": {"memory_fraction": 0.3}}' \
  http://localhost:8800/api/v1/instances
```

The instance's `endpoint` field is its OpenAI-compatible base URL once `status` is `running`.

Instances are supervised:
- **Crashes:** crashed or wedged instances, the latter detected by `/health` checks, are restarted
  with exponential backoff until the restart policy gives up.
- **Startup:** only one instance starts on a GPU at a time.
- **GPU memory:** a GPU is reused only after its memory has been released.
- **Manager restarts:** instances keep running while the manager restarts and are picked up again.
- **Logs:** `GET /api/v1/instances/{ref}/logs` returns the vLLM output of any recent run.

## Architecture

electric_castle is a single process: a FastAPI application that also runs the background tasks
supervising vLLM. Each vLLM instance is a separate process tree that the manager starts and
watches, and that keeps running when the manager restarts.

```
            HTTP clients, Prometheus
                      │
┌─────────────────────▼──────────────────────────────────────────────────┐
│ api/          AppState · routers · bearer auth · deps · errors         │
├────────────────────────────────────────────────────────────────────────┤
│ controller/   InstanceManager facade · Supervisor package (per inst.)  │
│               gates · reconcile · scheduler · ports · restart · …      │
├────────────────────────────────────────────────────────────────────────┤
│ agent/        NodeAgent protocol ── LocalNodeAgent                     │
├──────────────────────────────┬─────────────────────────────────────────┤
│ gpu/   NVML · amdsmi · Apple │ runtime/   subprocess package           │
│        · fake (devices)      │            (start / stop / discover)    │
└──────────────────────────────┴─────────────────────────────────────────┘
  domain/   pydantic models: specs, lifecycle, GPU telemetry, runtime, metrics (no I/O)
  db/       SQLAlchemy async + SQLite (WAL) · mappers · Alembic migrations
  metrics/  GPU sampler · per-instance collector · vLLM scraper · Prometheus
```

### Layers

| Package | Responsibility |
|---|---|
| `domain` | Data models and rules without I/O: `InstanceSpec`, the lifecycle transition table, placements, `GpuTelemetry`, runtime handles, metrics |
| `db` | ORM models, repositories (the only code issuing queries), GPU row → domain mappers, migrations bundled with the package |
| `gpu` | `GpuProvider` implementations for NVIDIA (NVML), AMD (amdsmi), Apple Silicon, and a configurable fake. Device lists, telemetry, per-process GPU memory, device visibility variables |
| `runtime` | `RuntimeBackend` and the subprocess package (start, stop, discover, logs). Builds the `vllm serve` command line and a clean environment |
| `agent` | `NodeAgent`: everything the controller and API need from a node (GPUs, processes, runtime probes, HF cache listing, health probes, metric scrapes, port checks), with pydantic arguments and results |
| `controller` | Instance lifecycle: the manager facade, per-instance supervisors, startup gates and restart-storm tracking, reconcile-on-start, GPU placement, port allocation, restart decisions, inventory sync, housekeeping |
| `metrics` | Background GPU sampling and per-instance measurement into in-memory caches, and their Prometheus exposition |
| `api` | Typed `AppState` (`app.state.ec`), HTTP routers, dependencies, authentication, the error format, OpenAPI |

**Layering rule:** the controller never touches GPUs or processes directly. It goes through
`NodeAgent`, and only `LocalNodeAgent` imports `gpu` and `runtime`. That separation lets the
controller drive other nodes through an HTTP agent without redesign.

### Instance lifecycle

```
PENDING ─placed─▶ SCHEDULED ─launched─▶ STARTING ─healthy─▶ RUNNING ─health checks fail─▶ UNHEALTHY
                   ▲     │                 │                   │                            │
                   │     │ launch failed   └───────────────────┴──── process gone ──────────┘
                   │     ▼                                     │     (exit, startup timeout,
                   │   FAILED ◀────────── give up ─────────────┤      killed when unhealthy)
                   │                                           │
                   └── relaunch ── BACKOFF ◀── retry later ────┘

stop:   PENDING, SCHEDULED, BACKOFF ─▶ STOPPED
        STARTING, RUNNING, UNHEALTHY ─▶ STOPPING ─▶ STOPPED
start:  STOPPED, FAILED ─▶ PENDING
```

- **Desired vs actual state.** API calls only record *intent* (`desired_state`: running or
  stopped) or a request (start, restart), then wake the instance's supervisor.
- **One writer of `status`.** The supervisor is an asyncio task per instance. It compares intent
  with reality and applies one transition at a time. Each transition is checked against the
  transition table and stored together with an event row in one transaction.
- **Failures.** Process exits, startup timeouts, failed health checks, and processes that died
  while the manager was down all go through the restart policy. The policy either backs off
  (keeping GPUs and port) or gives up (FAILED, releasing the GPUs). It uses exponential backoff
  with jitter, a maximum number of restarts per window, and a reset after a stable run.
- **Restart and spec changes.** A restart, or a spec update of an active instance, stops it and
  starts it again, so it is placed again.

### GPU placement

- **Two modes.**
  - `fraction` packs several instances on a GPU, each with a fixed share of its memory, passed as
    `--gpu-memory-utilization`.
  - `whole` gives instances dedicated GPUs. `count > 1` means tensor parallelism.
- **Capacity.** Capacity comes from reservations in the database, minus configurable headroom and
  a per-instance overhead for memory vLLM does not budget. The GPU's observed free memory is a
  second check, against processes the manager does not own.
- **Choice of GPUs.** Fraction placements pick the fullest GPU that still fits (best fit), keeping
  whole GPUs free. Tensor-parallel ranks use GPUs of the same size or model.
- **Startup gate.** Only one instance starts per GPU at a time, because vLLM sizes its memory pool
  from the free memory it sees at startup. Node-wide, at most `max_concurrent_starts` instances
  start at once.
- **Release.** Reservations are released, and relaunches happen, only after the GPU driver no
  longer lists the old processes.

### Process supervision

- **Session per instance.** Each run is started in its own session and process group, with output
  appended to a per-run log file. It survives a manager restart and can be signalled as a whole.
- **Clean environment.** The environment is built from an allowlist, the runtime profile's
  variables, the instance's variables and GPU visibility variables. The manager's own virtualenv
  never leaks into vLLM's.
- **Identity.** Every process carries marker variables, including a random token unique to each
  launch. A stored handle matches a live process only if PID, start time and token all match,
  which guards against PID reuse.
- **Stop.** A stop sends SIGTERM to the group, waits for the grace period, then SIGKILL, and
  finally kills any process carrying the launch token that escaped the group.
- **Log size.** Logs are capped at `log_max_bytes`; older output moves to `run-N.log.1`.

### Startup reconciliation

Before any supervisor runs, a starting manager compares the database with reality:

1. Instances placed on GPUs that are no longer present fail.
2. Instances whose process died while the manager was down go through their restart policy.
   Live processes simply continue.
3. Marked processes that no instance claims are handled by `orphan_policy` (`kill`, `adopt` or
   `ignore`). `adopt` recovers a launch the previous manager made but never recorded.

### Metrics

- **Background measurement.** A GPU sampler and a per-instance collector run in the background.
  The collector measures process trees (RSS, CPU, GPU memory) and scrapes each vLLM's
  `/metrics`; metric names are mapped across vLLM releases. Results go to in-memory caches.
- **JSON.** `GET /api/v1/metrics/summary` and `GET /api/v1/instances/{ref}/metrics` serve the
  caches as JSON.
- **Prometheus.** `GET /metrics` exposes them, plus HTTP request metrics. Neither ever waits on
  the database or a GPU library.
- **Discovery.** `GET /api/v1/prometheus/targets` lists the instances in `http_sd` format, so
  Prometheus can scrape vLLM's full histograms directly.

### Persistence and security

- **State.** All state lives in one SQLite database in WAL mode: nodes, GPUs, instances,
  reservations, runs, events and API keys. Migrations are applied at startup.
- **One worker.** The server runs as a single process, because supervisors live in it.
- **API keys.** Tokens look like `ec_<prefix>_<secret>`. Only a SHA-256 of the secret is stored,
  and lookup is by prefix.
- **Scopes.** `read`, `write` and `admin`; each includes the ones below it. Every protected
  operation documents its scope in the OpenAPI schema (`x-required-scope`).

## Configuration

Settings are read from `EC_*` environment variables (nested keys separated by `__`) and from a TOML
file: `--config`, `$EC_CONFIG_FILE`, or `./electric_castle.toml`.

```toml
data_dir = "~/.local/share/electric_castle"
node_name = ""        # default: hostname

[server]
host = "0.0.0.0"
port = 8800
openapi_enabled = true

[logging]
level = "info"        # debug | info | warning | error
format = "json"       # json | console

[database]
event_retention_days = 30
url = ""              # default: SQLite file in data_dir
auto_migrate = true   # apply migrations at startup

[gpu]
provider = "auto"     # auto | nvidia | amd | apple | fake  (auto never picks apple or fake)
sample_interval_s = 5
inventory_resync_s = 60 # re-enumerate devices periodically; 0 disables
amd_visibility = "hip"  # hip | rocr
fake_devices = [{ name = "Fake GPU 80GB", memory_gib = 80 }]

[auth]
enabled = true
bootstrap_keys = []   # optional tokens with admin scope, format ec_<8 hex>_<secret>

[metrics]
interval_s = 5
scrape_timeout_s = 2

[ports]               # instance endpoint ports
range_start = 8100
range_end = 8199

[health]               # defaults; instances can override any field
startup_timeout_s = 900
interval_s = 10
timeout_s = 5
failure_threshold = 3

[restart]              # defaults; instances can override any field
policy = "always"      # always | on-failure | never
backoff_base_s = 5
backoff_max_s = 300
max_restarts = 5       # within window_s, then the instance fails
window_s = 600
stable_reset_s = 600

[runtime]
instance_bind_host = "127.0.0.1"
stop_grace_s = 30
log_retention_runs = 5
orphan_policy = "kill"          # kill | adopt | ignore: unclaimed instance processes at startup
gpu_release_timeout_s = 30
log_max_bytes = 104857600       # per run log; older output moves to <log>.1

[supervision]                   # node-wide protection against mass failures
max_concurrent_starts = 4
storm_restarts = 20             # automatic restarts within storm_window_s ...
storm_window_s = 300
storm_backoff_s = 300           # ... delay further restarts to at least this

[runtime.profiles.default]       # one entry per vLLM installation
vllm_executable = "/opt/vllm/.venv/bin/vllm"
env = { HF_HOME = "/models/hf" }
```

vLLM is not a dependency of electric_castle. Install it in its own environment and reference it
from a runtime profile, for example:

```bash
uv venv /opt/vllm/.venv && uv pip install --python /opt/vllm/.venv vllm
```

## CLI

```bash
uv run electric-castle serve [--host H] [--port P]
uv run electric-castle db upgrade [REVISION]
uv run electric-castle db current
uv run electric-castle gpus [--json]
uv run electric-castle profiles [--json]
uv run electric-castle apikey create --name NAME --scope read|write|admin
uv run electric-castle apikey list
uv run electric-castle apikey revoke ID_OR_PREFIX
uv run electric-castle openapi [-o openapi.json]
uv run electric-castle version
```

## GPU support

NVIDIA GPUs are read through NVML, AMD GPUs through amdsmi, and Apple Silicon through the `apple`
provider (explicit only). With `provider = "auto"` the first of NVIDIA or AMD that reports devices
wins; `auto` never selects Apple or the fake provider. On machines without GPUs, set
`provider = "fake"` to work with simulated devices.

### NVIDIA MIG

GPUs partitioned with MIG (`nvidia-smi mig`, `nvidia-mig-parted`) are discovered automatically:
each slice is listed as its own device with `kind: "mig"`, its parent GPU and its profile. An
instance asks for a slice with `mig_profile`:

```json
{"gpu": {"mode": "whole", "mig_profile": "3g.40gb"}}
```

`"any"` accepts any slice, and pinning a `MIG-` UUID works too. Requests without them never land
on slices. An instance uses a single slice (`count` 1, no tensor parallelism across slices), and
`fraction` mode shares a slice between instances. The manager does not create or destroy slices.
After changing a layout, call `POST /api/v1/gpus/rescan` or wait for the periodic resync;
instances placed on removed slices move to `failed`.

Optional extras install vendor telemetry bindings:

```bash
uv sync --extra nvidia
uv sync --extra amd        # Linux only; amdsmi must match the installed ROCm version
```

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy src tests
uv run pytest
```

The OpenAPI schema is pinned by `tests/api/openapi_snapshot.json`. After an intended API change,
regenerate it with `UPDATE_SNAPSHOTS=1 uv run pytest tests/api/test_openapi_snapshot.py`.

Without GPUs, use `[gpu] provider = "fake"` and a runtime profile pointing at a wrapper around
`tests/fixtures/fake_vllm.py`, a stand-in for `vllm serve`.

Smoke tests for a real GPU host are deselected by default:

```bash
ELECTRIC_CASTLE_HW_VLLM=/opt/vllm/.venv/bin/vllm \
uv run --extra nvidia pytest -m gpu tests/hardware -v      # or --extra amd
uv run --extra nvidia pytest -m mig tests/hardware -v      # needs a MIG layout
```

## Apple Silicon Devices

Install `vllm-metal` as a backend:

```bash
brew tap vllm-project/vllm-metal https://github.com/vllm-project/vllm-metal
brew install vllm-project/vllm-metal/vllm-metal
```

then install the `apple` extra via uv:

```bash
uv sync --extra apple
```

and add the runtime to the configuration:

```toml

[runtime.profiles.apple]
vllm_executable = "/opt/homebrew/bin/vllm"
env = { HF_HOME = "/models/hf" }

```

## License

This project is released under the GPLv3 License
