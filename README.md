# GPU Wire

A distributed GPU inference fabric that connects NVIDIA GPU machines across a LAN or WireGuard tunnel to a central AI server running [llama.cpp](https://github.com/ggerganov/llama.cpp) and [Open WebUI](https://github.com/open-webui/open-webui).

---

## The Problem

You have an AI server — maybe a small VM or NUC — running a chat interface like Open WebUI. It has no GPU, so inference runs on CPU and is painfully slow. Meanwhile, you have an NVIDIA GPU sitting in a desktop or gaming machine doing nothing most of the time.

GPU Wire solves this by:

1. Replacing Ollama on the AI server with llama.cpp's `llama-server`
2. Running a lightweight **worker agent** on each GPU machine that auto-detects hardware and registers with the server
3. Routing all inference through the GPU(s) via llama.cpp's built-in RPC layer
4. Exposing the whole thing as a drop-in OpenAI-compatible API — Open WebUI needs zero changes

Workers can be LAN machines (RTX 3090, etc.) or remote machines connected over WireGuard.

---

## Architecture

```
[Browser]
    |
Open WebUI  (:8080)
    |
GPU Wire Orchestrator  (:11434)   ← FastAPI — OpenAI proxy + worker manager
    |
llama-server  (managed subprocess) ← loads model, distributes layers via RPC
    |
    ├── Orchestrator CPU (fallback)
    ├── GPU Worker A — RTX 3090  (:50052, LAN)
    ├── GPU Worker B — RTX 4090  (:50052, LAN)
    └── GPU Worker C — Remote    (:50052, WireGuard)
```

**Orchestrator** runs on the AI server as a systemd service. It proxies OpenAI-compatible requests and manages the worker pool and llama-server lifecycle.

**Workers** run `llama-rpc-server` (llama.cpp binary) and a Python agent that auto-registers and sends heartbeats. When a worker connects or disconnects, the orchestrator gracefully restarts llama-server with the updated worker list (~1-2 second disruption).

---

## Requirements

### Orchestrator (AI Server)
- Linux (Ubuntu 22.04+)
- Python 3.10+
- No GPU required
- Ports open: `11434` (proxy), `50051` (worker registration)

### Worker Machines
- NVIDIA GPU with CUDA 12.x drivers
- `nvidia-smi` available
- Python 3.10+ (Windows: 3.12+)
- Port `50052` open inbound from orchestrator IP
- Linux or Windows

---

## Setup

### 1. Deploy the Orchestrator

Clone this repo on your Ansible control node. Edit `ansible/deploy_orchestrator.yml` and update:

- `hosts: ai-01` → your server's Ansible inventory name
- `desktop_subnet` → your desktop LAN subnet
- UFW `from_ip` values → your actual VLAN/subnet ranges

Set your auth token in Ansible vault:
```yaml
# inventory/group_vars/vault.yml
vault_gpu_wire_auth_token: "your-secure-random-token"
```

Deploy:
```bash
# Upload playbook to Ansible server
scp -i ~/.ssh/id_ed25519_ansible ansible/deploy_orchestrator.yml ansible_service@<ansible-server>:/tmp/

# Run it
ansible-playbook /tmp/deploy_orchestrator.yml \
  --vault-password-file .vault_pass.txt \
  -e '@inventory/group_vars/vault.yml'
```

### 2. Download a Model

SSH into the orchestrator server and drop a GGUF file into `/opt/gpu-wire/models/`:

```bash
cd /opt/gpu-wire/models
# Example: grab a 4-bit quantized 8B model (~5GB)
wget https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
```

Then update the orchestrator's model config:
```bash
# /etc/systemd/system/gpu-wire-orchestrator.service.d/override.conf
[Service]
Environment="GPU_WIRE_AUTH_TOKEN=your-secure-random-token"
Environment="GPU_WIRE_DEFAULT_MODEL=Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
Environment="GPU_WIRE_MODEL_DIRECTORY=/opt/gpu-wire/models"
Environment="GPU_WIRE_LLAMA_SERVER_BINARY=/opt/gpu-wire/llama-cpp/llama-b8322/llama-server"

sudo systemctl daemon-reload && sudo systemctl restart gpu-wire-orchestrator
```

### 3. Switch Open WebUI to GPU Wire

If you're migrating from Ollama, run the included playbook:
```bash
ansible-playbook /tmp/remove_ollama.yml \
  --vault-password-file .vault_pass.txt \
  -e '@inventory/group_vars/vault.yml'
```

Or manually update your Open WebUI `docker-compose.yml`:
```yaml
environment:
  OLLAMA_BASE_URL: ''
  OPENAI_API_BASE_URL: 'http://host.docker.internal:11434/v1'
  OPENAI_API_KEY: 'gpu-wire-local'
```

### 4. Enroll a GPU Worker

#### Windows (RTX desktop)

Run from an **Admin PowerShell** in the `worker/` directory:

```powershell
.\gpu-wire-install.ps1 `
  -OrchestratorUrl "http://10.10.10.10:11434" `
  -AuthToken "your-secure-random-token" `
  -HostIP "192.168.x.x"   # This machine's IP, reachable from orchestrator
```

Installs as a Windows scheduled task (runs silently at boot, no console window). Requires Python 3.12+ and NVIDIA drivers with `nvidia-smi` in PATH. Uses [NSSM](https://nssm.cc/) as a proper Windows service if available.

#### Linux (CUDA machine)

```bash
curl -sSL https://raw.githubusercontent.com/serracloud/gpu-wire/main/worker/gpu-wire-install.sh | bash -s -- \
  --orchestrator-url http://10.10.10.10:11434 \
  --auth-token your-secure-random-token \
  --host 192.168.x.x
```

Installs as a systemd service.

---

## Verify

Check orchestrator status:
```bash
curl http://10.10.10.10:11434/gpu-wire/status
```

Check registered workers:
```bash
curl -H "Authorization: Bearer your-secure-random-token" \
  http://10.10.10.10:11434/gpu-wire/workers
```

Test inference (OpenAI-compatible):
```bash
curl http://10.10.10.10:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gpu-wire","messages":[{"role":"user","content":"Hello"}]}'
```

---

## Remote Workers (WireGuard)

For GPU machines outside your LAN, use the included WireGuard templates in `wireguard/`:

```bash
# On the orchestrator server — generate a peer config
./wireguard/generate_peer.sh my-remote-gpu

# Install the peer config on the remote machine, then run the worker installer
```

---

## Port Reference

| Port  | Host         | Purpose                                      |
|-------|--------------|----------------------------------------------|
| 11434 | Orchestrator | OpenAI-compatible proxy + registration API   |
| 50051 | Orchestrator | Worker registration (legacy, same as 11434)  |
| 50052 | Worker       | llama.cpp RPC server (orchestrator connects) |
| 51820 | Orchestrator | WireGuard (UDP, for remote workers)          |

**Note:** Port 50052 is on the *worker*, not the orchestrator. llama-server connects *outbound* to workers — workers allow inbound 50052 from the orchestrator IP.

---

## Known Limitations

- **Static worker list** — llama.cpp requires a restart to change the worker pool. The orchestrator handles this transparently (~1-2s). See [FEATURE-ROADMAP.md](FEATURE-ROADMAP.md) for the planned blue/green hot-swap solution.
- **No RPC encryption** — llama.cpp RPC traffic is unencrypted. LAN workers are trusted by subnet; remote workers should use WireGuard.
- **Single model at a time** — one llama-server instance per orchestrator. Multi-model support is on the roadmap.
- **NVIDIA only** — worker agent uses `nvidia-smi` for hardware detection. AMD/Apple Silicon workers would need a different detection path.
