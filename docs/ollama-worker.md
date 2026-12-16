# Ollama worker installation

An Ollama worker runs coding-agent inference for `alexd` on another machine.
Each Alex agent has its own `ollama_host`, so different agents can use different
workers concurrently. Classification, planning, and orchestration remain on the
machine running `alexd`.

This procedure uses the official Ollama Docker image. It gives us a persistent
service without depending on each distribution's Ollama package version. See
the [official Docker instructions](https://docs.ollama.com/docker) for the
upstream variants.

Add workers to the TOML file selected by `ALEXD_INFRA` (normally
`/var/lib/alex/infra.toml`). The daemon accepts one `[[ollama_endpoint]]` row
per worker:

```toml
[[ollama_endpoint]]
name = "laptop"
url = "192.0.2.75:11434"
gpu_memory_bytes = 6442450944  # 6 GiB
max_parallel = 1
```

`max_parallel` controls the per-endpoint semaphore. `gpu_memory_bytes` is the
physical GPU capacity used with Ollama's `/api/ps` `size_vram` field to compute
free GPU memory. Use `max_parallel = 1` unless the endpoint has enough VRAM for
multiple contexts.

When at least one row is configured, the pool becomes the daemon's Ollama
backend and endpoint lifecycle is owned by the workers. Keep the daemon's own
Ollama URL in this list if local inference should remain available; otherwise
all Ollama calls (including classification and planning) use the listed pool.

## Installed worker: `laptop`

State verified on 2026-09-17:

- endpoint: `http://192.0.2.75:11434`
- container: `ollama`, image `ollama/ollama:latest`, Ollama 0.34.1
- persistence: Docker volume `ollama-data`; restart policy `unless-stopped`
- accelerator: RTX 4050 Laptop GPU, 6 GiB, through Ollama's Vulkan backend and
  the host's `nouveau`/NVK stack
- model: `qwen3:14b` (9.3 GB)
- observed allocation at Alex's 16,384-token context: 62% CPU / 38% GPU, about
  12 GB total
- free root disk after installation: about 20 GiB

The port is bound only to the current LAN address. Reserve `192.0.2.75` in
DHCP or recreate the container with the new address if it changes.

## Install another worker

### 1. Preflight

The target needs Docker, enough memory for the selected model and context, and
roughly 20 GB of free disk for the current image plus `qwen3:14b`. Leave extra
space for image upgrades, because Docker temporarily retains the old image.

```sh
docker info
df -h /
lspci | grep -Ei 'vga|3d|display'
ss -lntp | grep ':11434' || true
```

Choose an address reachable from the `alexd` host but not from an untrusted
network. Ollama has no built-in API authentication. Do not publish it on a
public interface.

```sh
OLLAMA_BIND_IP=192.0.2.75
```

### 2. Start Ollama

Pull the image and create the persistent model volume:

```sh
docker pull ollama/ollama:latest
docker volume create ollama-data
```

Use exactly one of the following hardware variants.

For a Vulkan-capable GPU exposed through `/dev/dri` (the `laptop` setup):

```sh
docker run -d \
  --name ollama \
  --restart unless-stopped \
  --device /dev/dri \
  -e OLLAMA_VULKAN=1 \
  -v ollama-data:/root/.ollama \
  -p "$OLLAMA_BIND_IP:11434:11434" \
  ollama/ollama:latest
```

For NVIDIA with the proprietary driver and NVIDIA Container Toolkit already
installed and configured:

```sh
docker run -d \
  --name ollama \
  --restart unless-stopped \
  --gpus all \
  -v ollama-data:/root/.ollama \
  -p "$OLLAMA_BIND_IP:11434:11434" \
  ollama/ollama:latest
```

For CPU-only inference, omit `--device`, `--gpus`, and `OLLAMA_VULKAN`:

```sh
docker run -d \
  --name ollama \
  --restart unless-stopped \
  -v ollama-data:/root/.ollama \
  -p "$OLLAMA_BIND_IP:11434:11434" \
  ollama/ollama:latest
```

### 3. Pull only the models the worker serves

A coding-only worker needs the coding agent's configured model:

```sh
docker exec ollama ollama pull qwen3:14b
```

Do not pull `qwen3:1.7b` merely because it appears in the main installation
instructions. That classifier runs on the `alexd` host unless the architecture
changes. Check an agent's current model before pulling a different tag.

### 4. Verify locally and from the Alex host

On the worker:

```sh
docker inspect ollama --format '{{.State.Status}} {{.HostConfig.RestartPolicy.Name}}'
docker exec ollama ollama list
docker logs --tail 100 ollama
```

The startup log should name the intended GPU under `inference compute`. From
the `alexd` host, test reachability and a real inference at Alex's context cap:

```sh
OLLAMA_WORKER=http://192.0.2.75:11434

curl -fsS "$OLLAMA_WORKER/api/version"
curl -fsS --max-time 180 "$OLLAMA_WORKER/api/chat" \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"qwen3:14b",
    "messages":[{"role":"user","content":"Reply with exactly OK"}],
    "stream":false,
    "think":false,
    "options":{"num_ctx":16384,"num_predict":16}
  }'
```

While the model is loaded, inspect its actual placement:

```sh
docker exec ollama ollama ps
```

`PROCESSOR` reports the CPU/GPU split. A worker can be functional even when a
model is only partially offloaded, but generation will be slower.

### 5. Assign Alex agents to workers

List agents, then patch the agents that should use this worker. Set different
agent rows to different worker addresses to distribute concurrent work.

```sh
curl -fsS http://127.0.0.1:8080/agents \
  -H "Authorization: Bearer $TOKEN"

curl -fsS -X PATCH http://127.0.0.1:8080/agents/AGENT_ID \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"ollama_host":"192.0.2.75:11434"}'
```

An unreachable remote endpoint fails explicitly; `alexd` will not try to start
a replacement container on its own host. Restore an agent to local inference
with an empty value:

```sh
curl -fsS -X PATCH http://127.0.0.1:8080/agents/AGENT_ID \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"ollama_host":""}'
```

Routing is per agent, not a request-level load balancer. Parallel use therefore
comes from concurrent agents or conversations assigned across worker endpoints;
one agent request is handled by one Ollama server.

Optionally add each worker's `/api/version` endpoint to the deployed
`infra.toml`, following `alexd/infra.example.toml`, so Alex's infrastructure
poller reports worker outages.

The scheduler table is also available (behind alexd authentication) at
`GET /ollama/endpoints`.

## Operations

```sh
# Health and logs
curl -fsS http://192.0.2.75:11434/api/version
docker logs --tail 100 ollama

# Models and active placement
docker exec ollama ollama list
docker exec ollama ollama ps

# Stop/start without losing models
docker stop ollama
docker start ollama
```

To upgrade, pull the new image, remove only the container, and repeat the
matching `docker run` command above. The named volume keeps the models:

```sh
docker pull ollama/ollama:latest
docker stop ollama
docker rm ollama
# repeat docker run ...
```

After an upgrade, repeat the remote inference test. Do not remove
`ollama-data` unless the downloaded models are intentionally being deleted.
