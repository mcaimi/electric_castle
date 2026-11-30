# Running electric_castle in a container

electric_castle ships as a base image plus one image per GPU backend:

| File | Image | Contents |
|---|---|---|
| `Containerfile.base` | `electric-castle-base` | Python, uv, electric_castle in `/opt/venv`, no GPU extras, no entrypoint |
| `Containerfile.nvidia` | `electric-castle-nvidia` | base + `nvidia` extra (`nvidia-ml-py`) |
| `Containerfile.amd` | `electric-castle-amd` | base + `amd` extra (`amdsmi`) |
| `Containerfile.apple` | `electric-castle-apple` | base + `apple` extra (installs nothing on Linux, see [Apple](#apple-silicon)) |

The images do **not** contain vLLM. vLLM installations are mounted into the container as
volumes and referenced from runtime profiles, so electric_castle and vLLM can be upgraded
independently and several vLLM versions can run side by side.

## Building

The builds use `RUN --mount=type=cache`, which requires BuildKit (Docker) or a recent
podman/buildah.

Build the base image first, then the variant you need:

```sh
podman build -f Containerfile.base   -t electric-castle-base .
podman build -f Containerfile.nvidia -t electric-castle-nvidia .
podman build -f Containerfile.amd    -t electric-castle-amd .
podman build -f Containerfile.apple  -t electric-castle-apple .
```

The variants start `FROM localhost/electric-castle-base:latest`, which is how podman names
local images. With Docker, or to use a base image from a registry, pass `BASE_IMAGE`:

```sh
docker build -f Containerfile.base -t electric-castle-base .
docker build -f Containerfile.nvidia --build-arg BASE_IMAGE=electric-castle-base:latest \
  -t electric-castle-nvidia .
```

Build arguments:

| Argument | File | Default | Purpose |
|---|---|---|---|
| `UV_IMAGE` | base | `ghcr.io/astral-sh/uv:debian-slim` | Build stage image |
| `RUNTIME_IMAGE` | base | `docker.io/library/debian:latest` | Runtime stage image |
| `UV_SYNC_ARGS` | base | empty | Extra `uv sync` arguments, e.g. `--extra nvidia` |
| `BASE_IMAGE` | variants | `localhost/electric-castle-base:latest` | Image the variant builds on |

## Running

The variant images start:

```sh
uv run electric-castle serve --host "$HOST" --port "$PORT"
```

with `HOST=0.0.0.0` and `PORT=8800` by default. Everything else is configured through a
mounted TOML file and/or `EC_*` environment variables (nested keys use `__`, for example
`EC_GPU__PROVIDER=nvidia`).

A minimal NVIDIA example, explained in the sections below:

```sh
podman run -d --name electric-castle \
  --device nvidia.com/gpu=all \
  --security-opt label=disable \
  --ipc host \
  -p 8800:8800 -p 8100-8199:8100-8199 \
  -e EC_CONFIG_FILE=/etc/electric_castle/electric_castle.toml \
  -e EC_DATA_DIR=/var/lib/electric_castle \
  -e EC_RUNTIME__INSTANCE_BIND_HOST=0.0.0.0 \
  -v ./electric_castle.toml:/etc/electric_castle/electric_castle.toml:ro,Z \
  -v electric-castle-data:/var/lib/electric_castle \
  -v /opt/vllm:/opt/vllm:ro \
  -v /srv/models/hf:/models/hf \
  electric-castle-nvidia
```

### Configuration and state

- **Configuration file.** Mount it anywhere and point `EC_CONFIG_FILE` at it. Without
  `EC_CONFIG_FILE`, `./electric_castle.toml` relative to the working directory (`/app`) is
  read if present.
- **Data directory.** The SQLite database, instance logs and run state live in `data_dir`
  (default `~/.local/share/electric_castle`, i.e. under `/root` in the container). Set
  `EC_DATA_DIR` to a mounted volume so they survive container restarts.

### Networking

electric_castle serves its API on `PORT` and starts each vLLM instance on a port from
`[ports] range_start..range_end` (default `8100-8199`). Instances bind to
`[runtime] instance_bind_host`, which defaults to `127.0.0.1`; inside a container that is
the container's own loopback, unreachable from outside. Pick one:

- **Published ports:** set `EC_RUNTIME__INSTANCE_BIND_HOST=0.0.0.0` and publish the API port
  and the whole instance range (`-p 8800:8800 -p 8100-8199:8100-8199`).
- **Host networking:** `--network host`. Instances keep binding to `127.0.0.1`, which is now
  the host loopback, and `HOST`/`PORT` apply directly on the host.

### Shared memory

vLLM uses shared memory between worker processes (tensor parallelism, multiprocessing
front end). The container default of 64 MiB is far too small: use `--ipc host` or a large
`--shm-size` (e.g. `--shm-size 16g`).

## GPU setup

Set the provider explicitly in the configuration (`[gpu] provider = "nvidia" | "amd"`) or
with `EC_GPU__PROVIDER`; `auto` also works when exactly the expected libraries are visible.

### NVIDIA

1. Install the NVIDIA driver and the
   [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
   on the host.
2. Generate the CDI specification (repeat after driver upgrades or MIG layout changes):

   ```sh
   sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
   nvidia-ctk cdi list
   ```

3. Pass the GPUs to the container:

   ```sh
   # podman
   podman run --device nvidia.com/gpu=all --security-opt label=disable ... electric-castle-nvidia
   # docker
   docker run --gpus all ... electric-castle-nvidia
   ```

The toolkit injects the driver libraries, including `libnvidia-ml.so` used by
`nvidia-ml-py` and `libcuda.so` used by vLLM. `--security-opt label=disable` is needed on
SELinux hosts (Fedora, RHEL) so the container can open the device nodes.

**MIG.** Configure the MIG layout on the host, regenerate the CDI spec, and pass either
the whole GPU (`nvidia.com/gpu=all`) or specific MIG devices as listed by
`nvidia-ctk cdi list`. electric_castle only reads the layout; it does not change it.

### AMD (ROCm)

1. Install the `amdgpu` kernel driver and ROCm on the host.
2. Pass the compute and render devices, and the groups that own them:

   ```sh
   podman run \
     --device /dev/kfd --device /dev/dri \
     --group-add keep-groups \
     --security-opt seccomp=unconfined \
     --security-opt label=disable \
     ... electric-castle-amd
   ```

   With Docker, or rootful podman, use `--group-add video --group-add render` instead of
   `keep-groups`. If the [AMD Container Toolkit](https://instinct.docs.amd.com/projects/container-toolkit/)
   is installed, `--device amd.com/gpu=all` (CDI) replaces the two `--device` flags.
3. The `amdsmi` Python package loads `libamd_smi.so` from the ROCm installation, which is
   not part of the image. Mount it from the host:

   ```sh
   -v /opt/rocm:/opt/rocm:ro -e LD_LIBRARY_PATH=/opt/rocm/lib
   ```

`[gpu] amd_visibility` selects how devices are assigned to instances: `hip` sets
`HIP_VISIBLE_DEVICES` (and a matching `CUDA_VISIBLE_DEVICES`), `rocr` sets
`ROCR_VISIBLE_DEVICES`.

### Apple Silicon

The `apple` extra (`actop`, `pyobjc-framework-metal`) only installs on macOS, and
containers on a Mac run in a Linux VM without Metal access. `electric-castle-apple` is
therefore a CPU-only image, useful for exercising the API with `[gpu] provider = "fake"`.
For real Apple Silicon GPUs, run electric_castle natively.

## Mounting vLLM installations

Each `[runtime.profiles.<name>]` entry points at a `vllm` executable. In a container, that
executable comes from a volume:

```toml
[runtime.profiles.default]
vllm_executable = "/opt/vllm/.venv/bin/vllm"
env = { HF_HOME = "/models/hf" }

[runtime.profiles.nightly]
vllm_executable = "/opt/vllm-nightly/.venv/bin/vllm"
env = { HF_HOME = "/models/hf" }
```

```sh
-v /opt/vllm:/opt/vllm:ro -v /opt/vllm-nightly:/opt/vllm-nightly:ro
```

### Make the installation self-contained

A virtualenv is not portable on its own: `bin/python` is a symlink to the interpreter it was
created from. If that interpreter is not visible inside the container at the same path,
vLLM will not start. Keep the interpreter inside the mounted directory by creating the venv
with a uv-managed Python installed under it, and mount it at the same path it was created
at.

The simplest way to get a compatible installation is to build it with the base image
itself, so libc and Python match the runtime exactly:

```sh
sudo mkdir -p /opt/vllm
podman run --rm \
  -v /opt/vllm:/opt/vllm \
  -v uv-cache:/root/.cache/uv \
  -e UV_PYTHON_DOWNLOADS=automatic \
  -e UV_PYTHON_INSTALL_DIR=/opt/vllm/python \
  electric-castle-base \
  sh -c 'uv venv --managed-python --python 3.12 /opt/vllm/.venv \
         && uv pip install --python /opt/vllm/.venv vllm'
```

On the host, the equivalent is:

```sh
UV_PYTHON_INSTALL_DIR=/opt/vllm/python uv venv --managed-python --python 3.12 /opt/vllm/.venv
uv pip install --python /opt/vllm/.venv vllm
```

For ROCm, install a ROCm build of vLLM into the venv following the vLLM ROCm installation
guide; it also needs the host ROCm libraries mounted as described in [AMD](#amd-rocm).

### C compiler for Triton

vLLM kernels are compiled at runtime by Triton, which needs a C compiler. The runtime image
does not include one; derive an image that adds it:

```Dockerfile
FROM localhost/electric-castle-nvidia:latest
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
```

### Environment of vLLM processes

vLLM instances do **not** inherit the container environment. They get a small allowlist
(`HOME`, `USER`, `LOGNAME`, `LANG`, `LC_ALL`, `LC_CTYPE`, `TZ`, `TMPDIR`), a `PATH` starting
with the profile's `bin` directory, the profile's `env`, the instance's `extra_env` and the
GPU visibility variables. Anything vLLM needs (`HF_HOME`, `HF_TOKEN`, `LD_LIBRARY_PATH`,
`VLLM_*`) must go into the profile `env` or the instance `extra_env`, not into
`podman run -e`.

Verify the profiles from inside the container:

```sh
podman exec electric-castle electric-castle profiles
podman exec electric-castle electric-castle gpus
curl -H "Authorization: Bearer $TOKEN" http://localhost:8800/api/v1/runtimes
```

A profile whose executable is missing or not executable is reported with an error.

## Mounting the Hugging Face cache

Models are downloaded by vLLM into the Hugging Face hub cache. Without a volume they land
in the container layer and are lost with the container. Mount a host directory or named
volume and point the profile at it:

```sh
-v /srv/models/hf:/models/hf          # host directory
-v hf-cache:/models/hf                # or a named volume
```

```toml
[runtime.profiles.default]
vllm_executable = "/opt/vllm/.venv/bin/vllm"
env = { HF_HOME = "/models/hf", HF_TOKEN = "hf_..." }
```

The cache directory is resolved like `huggingface_hub` does, first match wins:
`HF_HUB_CACHE`, `HF_HOME/hub`, `XDG_CACHE_HOME/huggingface/hub`, `~/.cache/huggingface/hub`.
electric_castle reads the same location to list cached models
(`GET /api/v1/runtimes/{name}/models`), so the volume must be mounted in the electric_castle
container at the path set in the profile.

Notes:

- The volume must be writable for vLLM to download models. Mount it read-only (`:ro`) only
  if every model is pre-populated, and set `HF_HUB_OFFLINE=1` in the profile `env`.
- Profiles can share one cache or use separate ones; mount one volume per distinct path.
- On SELinux hosts, add `:z` to host-directory mounts shared with other containers, or `:Z`
  for a private one.
- vLLM, Triton and torch.compile also cache compiled artifacts under `~/.cache`
  (`/root/.cache`). Mounting a volume there (`-v vllm-cache:/root/.cache`) avoids
  recompiling after every container restart.
