# How to operate Electric Castle

## Host prerequisites

- **NVIDIA:** a driver new enough for the vLLM build. Install the manager with the `nvidia` extra.

- **AMD:** ROCm installed. Install the `amdsmi` package that ships with ROCm, at a matching version.
- **Apple:** `actop` library installed, `vllm-metal` runtime needs to be properly installed.
- **vLLM:** one or more installs in their own environments, referenced by runtime profiles.
- **Models:** download them ahead of time into `HF_HOME`. Put `HF_TOKEN` in the profile env for
  gated models.

For NVIDIA MIG:

- **NVIDIA MIG:** partition GPUs out of band (`nvidia-smi mig`, `nvidia-mig-parted`); the manager
  only discovers slices. After changing a layout, call `POST /api/v1/gpus/rescan` or wait for the
  periodic resync (`gpu.inventory_resync_s`). Instances on removed slices fail and must be started
  again. Grant the privileges NVML needs for per-process data on MIG, or the GPU-release wait
  cannot work on slices.

## Running

```bash
uv run electric-castle db upgrade
uv run electric-castle apikey create --name admin --scope admin
uv run electric-castle serve
```

Run under systemd or similar with `KillMode=process`. That way a manager restart doesn't take the
vLLM instances down with it: they live in their own sessions and are adopted again on startup.

```ini
# /etc/systemd/system/electric-castle.service
[Unit]
Description=electric_castle vLLM manager
After=network-online.target nvidia-persistenced.service

[Service]
User=vllm
WorkingDirectory=/srv/electric_castle
Environment=EC_CONFIG_FILE=/etc/electric_castle.toml
ExecStart=/usr/local/bin/uv run --project /srv/electric_castle electric-castle serve
KillMode=process
Restart=on-failure
TimeoutStopSec=30

[Install]
WantedBy=multi-user.target
```

To stop the instances too, stop them through the API (or delete them) before stopping the
service. On the next start the manager restarts instances whose desired state is `running`.

## Manager restart behaviour

- **Running instances** are picked up again without a restart if their identity checks out (PID +
  create time + launch token).
- **Instances that died while the manager was down** go through their restart policy. Their run
  ends with `end_reason = lost`.
- **Instances on GPUs that are gone** fail with `GPU(s) no longer present: ...`. The GPU row is
  kept with `present = false`.
- **Marked processes with no matching instance** are handled by `orphan_policy` (`kill`, `adopt`
  or `ignore`). Unmarked processes are never touched.

## Failure handling

| Situation | What happens |
|---|---|
| Process exits | Restart policy: BACKOFF (exponential, jittered) or FAILED |
| Never becomes healthy | Killed after `startup_timeout_s`, then the restart policy |
| Stops answering `/health` | After `failure_threshold` failures: UNHEALTHY, killed, restart policy |
| Too many restarts | FAILED with `gave up after N restart(s) within Ws`. `start` resets the streak |
| GPU memory not released after exit | Waits up to `gpu_release_timeout_s`, then records `instance.gpu_release_timeout` |
| Many instances failing at once | Restart storm breaker: restarts are delayed to `storm_backoff_s`, with a `node.restart_storm` event and `ec_restart_storm = 1`. Fix the host problem; instances resume on their own |
| Instance log too big | Trimmed at `log_max_bytes`; the previous part is kept as `.log.1` |

## Monitoring

- Scrape `http://<host>:8800/metrics` for the manager's aggregate metrics. Open by default; set
  `auth.metrics_require_auth = true` to require a `read` key.
- `GET /api/v1/metrics/summary` gives the same picture as JSON for dashboards and CLIs.
- Use `/api/v1/prometheus/targets` as an `http_sd_configs` URL to scrape each vLLM instance
  directly.
- `/api/v1/events` records every state transition, restart and orphan action.

## Logs

- **Instance logs:** `{data_dir}/instances/{id}/run-{n}.log`.
  - The last `log_retention_runs` runs are kept.
  - A log over `runtime.log_max_bytes` is moved to `run-{n}.log.1` and started afresh.
  - `GET /api/v1/instances/{ref}/logs` reads across both parts.
- **Manager logs:** JSON on stderr (or `logging.format = "console"`).

## Backups

The state lives in one SQLite database (`{data_dir}/ec.db`, WAL mode). Back it up online with
SQLite's backup command instead of copying the file:

```bash
sqlite3 /var/lib/electric_castle/ec.db ".backup '/backups/ec-$(date +%F).db'"
```

API keys are stored as hashes, and running processes are found again by their markers. So
restoring an older backup is safe, but instances created after it are treated as orphans.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| Instance stuck PENDING | No device fits the request. Check `/api/v1/gpus` and `/scheduling/plan` |
| Start fails with a free-memory error | A neighbour is still releasing memory, or a foreign process holds VRAM |
| Instance FAILED after restarts | Read the latest run log (`GET /instances/{ref}/logs`). Common causes: bad model name, OOM, unsupported flags for that vLLM version |
| Instance stays SCHEDULED | Another instance is still starting on the same GPU, or the node limit `max_concurrent_starts` is reached; see `status_reason` |
| Instance cycles between BACKOFF and RUNNING | It passes startup but crashes or fails health checks later. Check `restart_streak`, the events and the logs of each run |
| GPU memory still used after stop | An escaped worker. Check events for the marker sweep result |
