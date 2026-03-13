# GPU Wire — Design Document

**Date:** 2026-03-13
**Status:** Approved
**Goal:** Enable distributed GPU inference across LAN and remote machines, starting with a Windows desktop RTX 3090 and the existing AI-01 server.

---

## Problem

The orchestrator server (e.g., `10.10.10.10`) runs Ollama + Open WebUI for local model chat. It has no GPU — inference runs on CPU and is extremely slow. The user has an RTX 3090 on a Windows desktop and wants to contribute its GPU compute to the AI server over the network. The solution should support adding GPU workers from anywhere (LAN or remote).

## Architecture Overview

```
[User Browser]
       |
  Open WebUI (AI-01 :8080)
       |
  GPU Wire Orchestrator (AI-01 :11434) — FastAPI proxy + worker manager
       |
  llama-server (AI-01, managed subprocess) — loads model, distributes layers via RPC
       |
  ┌────┴──────────────────────────────┐
  │         llama.cpp RPC layer        │
  │                                    │
  AI-01 CPU (fallback)     Desktop RTX 3090 (:50052, LAN)
                           Remote GPU Machine A (:50052, WireGuard)
                           Remote GPU Machine B (:50052, WireGuard)
```

## Core Components

### 1. llama-server (Coordinator)

- Runs on AI-01 as a subprocess managed by the orchestrator
- Replaces Ollama as the inference engine
- Loads GGUF model files from `/models/` on AI-01
- Distributes model layers to RPC workers based on available VRAM
- Serves OpenAI-compatible API (used internally by the orchestrator proxy)

### 2. GPU Wire Orchestrator

- FastAPI service running on AI-01 (systemd service, not Docker — avoids RPC networking complexity)
- Responsibilities:
  - **Worker registry** — accepts registration from worker agents, tracks heartbeats
  - **llama-server lifecycle** — starts, stops, and gracefully restarts llama-server when the worker pool changes
  - **Request proxy** — proxies OpenAI-compatible requests from Open WebUI to llama-server, buffering during restarts
  - **Status API** — exposes connected workers and their hardware info
- Listens on port 11434 (same port Ollama used, minimizes Open WebUI config changes)

### 3. Worker Agent (gpu-wire-worker)

- Lightweight Python process running on each GPU machine alongside `llama-rpc-server`
- On startup:
  - Auto-detects GPU hardware via `nvidia-smi` (model, VRAM, CUDA version)
  - Registers with the orchestrator via HTTPS API (auth token required)
  - Launches `llama-rpc-server` as a subprocess on port 50052
  - Sends heartbeats every ~10 seconds with GPU utilization stats
- On shutdown: sends deregister call to orchestrator
- Missed heartbeats (3 consecutive / ~30s): orchestrator removes the worker automatically

### 4. Open WebUI (unchanged)

- Stays on AI-01 in Docker on port 8080
- One config change: swap `OLLAMA_BASE_URL` for `OPENAI_API_BASE_URL` pointing at `http://localhost:11434/v1`
- User accounts, chat history, and settings are unaffected (stored in Docker volume)

### 5. WireGuard (remote workers)

- AI-01 runs a WireGuard interface for remote worker tunneling
- Remote workers appear on a dedicated subnet (e.g., `10.100.0.0/24`)
- Orchestrator accepts registrations from homelab VLANs + WireGuard subnet only

## Security & Networking

### LAN Workers
- Connect directly to AI-01 orchestrator API and RPC port
- Secured by auth token issued during enrollment
- UFW rules restrict access by source VLAN

### Remote Workers
- WireGuard peer config required (generated via `generate_peer.sh`)
- Two layers of auth: WireGuard tunnel + registration auth token
- RPC traffic encrypted at the WireGuard layer (llama.cpp RPC is unencrypted natively)

### Ports on AI-01

**Ports on AI-01:**

| Port  | Purpose                            | Accessible From              |
|-------|------------------------------------|------------------------------|
| 8080  | Open WebUI                         | VLAN 10 (existing)           |
| 11434 | Orchestrator proxy → llama-server  | localhost + VLAN 10 (Docker) |
| 50051 | Orchestrator registration API      | VLAN 10 + LAN + WireGuard    |
| 51820 | WireGuard (UDP)                    | Public                       |

**Ports on Worker Machines (inbound):**

| Port  | Purpose                            | Accessible From        |
|-------|------------------------------------|------------------------|
| 50052 | RPC server (llama-server connects) | Orchestrator (10.10.10.10) |

**Note:** Port 50052 is on the *worker* machines, not AI-01. llama-server connects outbound to workers. Workers must allow inbound 50052 from AI-01 in their local firewall (UFW on Linux, Windows Firewall on Windows).

## Technology Stack

- **Orchestrator:** Python 3.12+, FastAPI, systemd service on AI-01
- **Worker agent:** Python, packaged as script (Linux) or via PyInstaller (Windows)
- **Inference engine:** llama.cpp (`llama-server` + `llama-rpc-server`)
- **Models:** GGUF format, stored on AI-01 in `/models/`
- **Tunneling:** WireGuard
- **Deployment:** Ansible playbooks (consistent with existing homelab patterns)

## File Layout

```
GPU Wire/
├── FEATURE-ROADMAP.md
├── docs/
│   └── plans/
│       └── 2026-03-13-gpu-wire-design.md
├── orchestrator/
│   ├── gpu-wire-orchestrator.service  # systemd unit file
│   ├── requirements.txt
│   ├── main.py                     # FastAPI — registration API + proxy
│   ├── worker_registry.py          # Worker pool state + heartbeat tracking
│   ├── llama_manager.py            # llama-server lifecycle management
│   └── config.py                   # Ports, timeouts, auth, model paths
├── worker/
│   ├── gpu_wire_worker.py          # Agent: detect hardware, register, heartbeat
│   ├── requirements.txt
│   ├── gpu-wire-install.sh         # Linux worker setup
│   └── gpu-wire-install.ps1        # Windows worker setup
├── wireguard/
│   ├── generate_peer.sh            # Generate new WireGuard peer configs
│   └── wg0.conf.template           # AI-01 server config template
└── ansible/
    ├── deploy_orchestrator.yml     # Deploy orchestrator to AI-01
    └── remove_ollama.yml           # Clean up old Ollama install
```

## Deployment Sequence

1. **Build & deploy orchestrator to AI-01** — deploy via Ansible with prebuilt llama.cpp binaries, download small test model (tinyllama-1.1b)
2. **Reconfigure Open WebUI** — swap backend URL, restart container, verify chat works in CPU-only mode
3. **Remove Ollama** — stop service, clean up binaries and model files
4. **Enroll first worker: Windows desktop (RTX 3090)** — run `gpu-wire-install.ps1`, verify GPU-accelerated inference
5. **Load production model** — download a model suited to 24GB VRAM (e.g., llama-3-8b Q4_K_M or qwen2.5-14b Q4_K_M)
6. **WireGuard setup** — configure WireGuard on AI-01, generate peer template for future remote workers

## Known Limitations

- **Static RPC worker list** — llama.cpp requires a restart to change the worker pool. The orchestrator handles this transparently (~1-2 second swap), but this won't scale. Tracked in [FEATURE-ROADMAP.md](../../FEATURE-ROADMAP.md) with a blue/green hot-swap interim solution.
- **No native RPC encryption** — llama.cpp RPC is unencrypted. LAN is trusted; remote workers rely on WireGuard for encryption.
- **Single model at a time** — llama-server serves one model. Multi-model support is tracked in the feature roadmap.

## What Gets Removed

- `ollama` systemd service on AI-01
- Ollama binary and model cache (`~/.ollama/`)
- `OLLAMA_BASE_URL` environment variable from Open WebUI docker-compose.yml
