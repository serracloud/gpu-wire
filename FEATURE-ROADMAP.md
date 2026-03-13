# GPU Wire — Feature Roadmap

## Current Architecture Limitations

### Dynamic RPC Worker Registration (Priority: High)
**Status:** Deferred — blocked by upstream llama.cpp
**Tracking since:** 2026-03-13

**Problem:** llama.cpp's RPC backend accepts a static worker list via the `--rpc` flag at startup. There is no runtime API to add or remove workers. The GPU Wire orchestrator currently works around this by gracefully restarting `llama-server` when the worker pool changes (~1-2 second disruption).

**Why this matters at scale:**
- 1-2 second restarts are acceptable with a handful of workers on a homelab
- At scale (many workers, high request volume), even brief restarts cause request queuing, timeout cascading, and degraded throughput
- Frequent worker churn (spot instances, mobile GPUs) would trigger constant restarts

**Desired behavior:**
- Workers register/deregister at runtime with zero downtime
- llama-server dynamically rebalances model layers across the new worker set
- No in-flight requests are dropped or delayed

**Paths to resolution:**
1. **Upstream contribution** — Propose dynamic RPC to the llama.cpp project (ggerganov/llama.cpp). Monitor issues/PRs tagged with `rpc`.
2. **Custom RPC layer** — Replace llama.cpp's built-in RPC with a custom gRPC layer that supports dynamic registration and layer redistribution. Significant effort.
3. **Hot-swap strategy** — Run two llama-server instances behind the orchestrator proxy. Spin up a new instance with the updated worker list, drain the old one, swap. Zero-downtime blue/green deployment. Medium effort, viable interim solution.

**Upstream tracking:**
- llama.cpp repo: https://github.com/ggerganov/llama.cpp
- Search issues for: `rpc dynamic`, `rpc worker`, `distributed inference`

---

## Future Features (Unprioritized)

### Worker Auto-Discovery (mDNS/Avahi)
LAN workers automatically discover the orchestrator without manual configuration.

### GPU Scheduling Policies
Assign priority to workers (e.g., prefer LAN over WireGuard, prefer high-VRAM workers for large models).

### Multi-Model Support
Run multiple models simultaneously, each with their own worker pool allocation.

### Worker Resource Limits
Allow workers to cap how much VRAM/compute they donate (e.g., "use 18GB of my 24GB").

### Usage Metrics & Dashboard
Track tokens/sec per worker, total inference time, VRAM utilization over time.

### Model Auto-Pull
When a user requests a model in Open WebUI, the orchestrator automatically downloads the GGUF from HuggingFace if not present.
