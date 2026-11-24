# electric_castle

Manager and REST API for vLLM instances running on shared GPUs.

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)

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
| `GET /api/v1/gpus` | GPU inventory with reservations, live telemetry and per-process memory |
| `GET /api/v1/events` | Lifecycle event log |
| `/api/v1/api-keys` | API key management |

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
| `GET /api/v1/openapi.json` | OpenAPI schema |
| `GET /api/v1/docs` | Swagger UI |
| `GET /api/v1/redoc` | ReDoc |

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
url = ""              # default: SQLite file in data_dir
auto_migrate = true   # apply migrations at startup

[gpu]
provider = "auto"     # auto | nvidia | amd | fake
sample_interval_s = 5
amd_visibility = "hip"  # hip | rocr
fake_devices = [{ name = "Fake GPU 80GB", memory_gib = 80 }]

[auth]
enabled = true
bootstrap_keys = []   # optional tokens with admin scope, format ec_<8 hex>_<secret>

[ports]               # instance endpoint ports
range_start = 8100
range_end = 8199

[health]
startup_timeout_s = 900
timeout_s = 5

[runtime]
instance_bind_host = "127.0.0.1"
stop_grace_s = 30
log_retention_runs = 5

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

NVIDIA GPUs are read through NVML and AMD GPUs through amdsmi. With `provider = "auto"` the first
library that reports devices wins. On machines without GPUs, set `provider = "fake"` to work with
simulated devices.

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
