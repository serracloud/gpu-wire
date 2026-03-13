# GPU Wire Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Deploy a distributed GPU inference fabric that allows remote GPU workers to accelerate local model inference on AI-01, managed by an orchestrator that handles worker registration, heartbeats, and llama-server lifecycle.

**Architecture:** A FastAPI orchestrator on AI-01 manages a pool of GPU workers running llama.cpp's `rpc-server`. The orchestrator proxies OpenAI-compatible requests to a local `llama-server` subprocess, which distributes model layers to registered workers via RPC. Workers self-register with auto-detected hardware info and maintain presence via heartbeats. Open WebUI remains the chat frontend.

**Tech Stack:** Python 3.12+ / FastAPI / httpx / llama.cpp (llama-server + rpc-server) / systemd / Ansible / WireGuard

**Key Reference:**
- Design doc: `docs/plans/2026-03-13-gpu-wire-design.md`
- Feature roadmap: `FEATURE-ROADMAP.md`
- llama.cpp RPC docs: `https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md`

**Deployment target:** AI-01 (192.168.10.22, VLAN 10) — orchestrator + llama-server as systemd services, Open WebUI stays in Docker.

**Working directory:** `GPU Wire/` (all paths relative to this)

---

## Task 1: Project Scaffolding + Config

**Files:**
- Create: `orchestrator/__init__.py`
- Create: `orchestrator/config.py`
- Create: `orchestrator/requirements.txt`
- Create: `tests/__init__.py`
- Create: `tests/test_config.py`

**Step 1: Create project structure**

```bash
cd "GPU Wire"
mkdir -p orchestrator tests worker wireguard ansible
touch orchestrator/__init__.py tests/__init__.py
```

**Step 2: Write orchestrator/requirements.txt**

```
fastapi>=0.115.0
uvicorn[standard]>=0.34.0
httpx>=0.28.0
pydantic>=2.10.0
pydantic-settings>=2.7.0
pytest>=8.0.0
pytest-asyncio>=0.25.0
```

**Step 3: Write the failing test for config**

`tests/test_config.py`:
```python
from orchestrator.config import Settings


def test_default_settings(monkeypatch):
    monkeypatch.setenv("GPU_WIRE_AUTH_TOKEN", "test-token-abc123")
    settings = Settings()
    assert settings.llama_server_port == 8081
    assert settings.proxy_port == 11434
    assert settings.registration_port == 50051
    assert settings.heartbeat_timeout_seconds == 30
    assert settings.heartbeat_interval_seconds == 10
    assert settings.model_directory == "/models"
    assert settings.llama_server_binary == "/usr/local/bin/llama-server"
    assert settings.auth_token == "test-token-abc123"


def test_missing_auth_token_raises(monkeypatch):
    monkeypatch.delenv("GPU_WIRE_AUTH_TOKEN", raising=False)
    try:
        Settings()
        assert False, "Should have raised"
    except Exception:
        pass  # Expected — auth_token is required


def test_empty_auth_token_raises(monkeypatch):
    monkeypatch.setenv("GPU_WIRE_AUTH_TOKEN", "")
    try:
        Settings()
        assert False, "Should have raised"
    except Exception:
        pass  # Expected — empty token rejected


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("GPU_WIRE_AUTH_TOKEN", "test-secret-token")
    monkeypatch.setenv("GPU_WIRE_MODEL_DIRECTORY", "/opt/models")
    settings = Settings()
    assert settings.auth_token == "test-secret-token"
    assert settings.model_directory == "/opt/models"
```

**Step 4: Run test to verify it fails**

Run: `cd "GPU Wire" && python -m pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'orchestrator.config'`

**Step 5: Write orchestrator/config.py**

```python
from pydantic import field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = {"env_prefix": "GPU_WIRE_"}

    # Ports
    llama_server_port: int = 8081        # Internal, localhost only
    proxy_port: int = 11434              # OpenAI-compatible proxy (Open WebUI connects here)
    registration_port: int = 50051       # Worker registration API

    # Heartbeat
    heartbeat_timeout_seconds: int = 30  # 3 missed heartbeats at 10s interval
    heartbeat_interval_seconds: int = 10

    # Paths
    model_directory: str = "/models"
    llama_server_binary: str = "/usr/local/bin/llama-server"

    # Auth — MUST be set via GPU_WIRE_AUTH_TOKEN env var. No default.
    auth_token: str

    # llama-server
    default_model: str = ""              # Filename in model_directory, e.g. "llama-3-8b-q4_k_m.gguf"
    gpu_layers: int = 99                 # -ngl flag, 99 = offload all to GPU workers
    context_size: int = 4096             # -c flag

    @field_validator("auth_token")
    @classmethod
    def auth_token_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError(
                "GPU_WIRE_AUTH_TOKEN must be set to a non-empty value. "
                "Generate one with: python -c \"import secrets; print(secrets.token_urlsafe(32))\""
            )
        return v
```

**Step 6: Run test to verify it passes**

Run: `cd "GPU Wire" && python -m pytest tests/test_config.py -v`
Expected: PASS (4 tests)

**Step 7: Commit**

```bash
git add orchestrator/ tests/
git commit -m "feat(gpu-wire): add project scaffolding and config module"
```

---

## Task 2: Worker Registry

**Files:**
- Create: `orchestrator/worker_registry.py`
- Create: `tests/test_worker_registry.py`

**Step 1: Write the failing tests**

`tests/test_worker_registry.py`:
```python
import time
from orchestrator.worker_registry import WorkerRegistry, WorkerInfo


def test_register_worker():
    registry = WorkerRegistry(heartbeat_timeout=30)
    info = WorkerInfo(
        worker_id="w1",
        host="192.168.10.50",
        rpc_port=50052,
        gpu_name="NVIDIA GeForce RTX 3090",
        gpu_vram_mb=24576,
        cuda_version="12.8",
        compute_capability="8.6",
    )
    registry.register(info)
    assert "w1" in registry.workers
    assert registry.workers["w1"].gpu_name == "NVIDIA GeForce RTX 3090"


def test_deregister_worker():
    registry = WorkerRegistry(heartbeat_timeout=30)
    info = WorkerInfo(
        worker_id="w1",
        host="192.168.10.50",
        rpc_port=50052,
        gpu_name="RTX 3090",
        gpu_vram_mb=24576,
        cuda_version="12.8",
        compute_capability="8.6",
    )
    registry.register(info)
    registry.deregister("w1")
    assert "w1" not in registry.workers


def test_heartbeat_updates_timestamp():
    registry = WorkerRegistry(heartbeat_timeout=30)
    info = WorkerInfo(
        worker_id="w1",
        host="192.168.10.50",
        rpc_port=50052,
        gpu_name="RTX 3090",
        gpu_vram_mb=24576,
        cuda_version="12.8",
        compute_capability="8.6",
    )
    registry.register(info)
    old_ts = registry.workers["w1"].last_heartbeat
    time.sleep(0.05)
    registry.heartbeat("w1")
    assert registry.workers["w1"].last_heartbeat > old_ts


def test_heartbeat_unknown_worker_returns_false():
    registry = WorkerRegistry(heartbeat_timeout=30)
    assert registry.heartbeat("nonexistent") is False


def test_expired_workers_detected():
    registry = WorkerRegistry(heartbeat_timeout=0.1)
    info = WorkerInfo(
        worker_id="w1",
        host="192.168.10.50",
        rpc_port=50052,
        gpu_name="RTX 3090",
        gpu_vram_mb=24576,
        cuda_version="12.8",
        compute_capability="8.6",
    )
    registry.register(info)
    time.sleep(0.15)
    expired = registry.reap_expired()
    assert expired == ["w1"]
    assert "w1" not in registry.workers


def test_rpc_address_list():
    registry = WorkerRegistry(heartbeat_timeout=30)
    for i, host in enumerate(["192.168.10.50", "10.100.0.2"]):
        registry.register(WorkerInfo(
            worker_id=f"w{i}",
            host=host,
            rpc_port=50052,
            gpu_name="RTX 3090",
            gpu_vram_mb=24576,
            cuda_version="12.8",
            compute_capability="8.6",
        ))
    addrs = registry.rpc_address_list()
    assert "192.168.10.50:50052" in addrs
    assert "10.100.0.2:50052" in addrs


def test_pool_changed_flag():
    registry = WorkerRegistry(heartbeat_timeout=30)
    assert registry.pool_changed is False
    info = WorkerInfo(
        worker_id="w1",
        host="192.168.10.50",
        rpc_port=50052,
        gpu_name="RTX 3090",
        gpu_vram_mb=24576,
        cuda_version="12.8",
        compute_capability="8.6",
    )
    registry.register(info)
    assert registry.pool_changed is True
    registry.acknowledge_change()
    assert registry.pool_changed is False
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_worker_registry.py -v`
Expected: FAIL with `ModuleNotFoundError`

**Step 3: Write orchestrator/worker_registry.py**

```python
import time
from dataclasses import dataclass, field


@dataclass
class WorkerInfo:
    worker_id: str
    host: str
    rpc_port: int
    gpu_name: str
    gpu_vram_mb: int
    cuda_version: str
    compute_capability: str
    last_heartbeat: float = field(default_factory=time.time)


class WorkerRegistry:
    def __init__(self, heartbeat_timeout: float = 30.0):
        self.heartbeat_timeout = heartbeat_timeout
        self.workers: dict[str, WorkerInfo] = {}
        self.pool_changed: bool = False

    def register(self, info: WorkerInfo) -> None:
        info.last_heartbeat = time.time()
        self.workers[info.worker_id] = info
        self.pool_changed = True

    def deregister(self, worker_id: str) -> bool:
        if worker_id in self.workers:
            del self.workers[worker_id]
            self.pool_changed = True
            return True
        return False

    def heartbeat(self, worker_id: str) -> bool:
        if worker_id not in self.workers:
            return False
        self.workers[worker_id].last_heartbeat = time.time()
        return True

    def reap_expired(self) -> list[str]:
        now = time.time()
        expired = [
            wid for wid, w in self.workers.items()
            if now - w.last_heartbeat > self.heartbeat_timeout
        ]
        for wid in expired:
            del self.workers[wid]
        if expired:
            self.pool_changed = True
        return expired

    def rpc_address_list(self) -> list[str]:
        return [f"{w.host}:{w.rpc_port}" for w in self.workers.values()]

    def acknowledge_change(self) -> None:
        self.pool_changed = False
```

**Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_worker_registry.py -v`
Expected: PASS (7 tests)

**Step 5: Commit**

```bash
git add orchestrator/worker_registry.py tests/test_worker_registry.py
git commit -m "feat(gpu-wire): add worker registry with heartbeat tracking"
```

---

## Task 3: llama-server Manager

**Files:**
- Create: `orchestrator/llama_manager.py`
- Create: `tests/test_llama_manager.py`

**Step 1: Write the failing tests**

`tests/test_llama_manager.py`:
```python
from orchestrator.llama_manager import LlamaManager
from orchestrator.config import Settings


def test_build_command_no_workers():
    settings = Settings(
        auth_token="test-token",
        llama_server_binary="/usr/local/bin/llama-server",
        model_directory="/models",
        default_model="test-model.gguf",
        llama_server_port=8081,
        gpu_layers=99,
        context_size=4096,
    )
    mgr = LlamaManager(settings)
    cmd = mgr.build_command(rpc_workers=[])
    assert "/usr/local/bin/llama-server" in cmd
    assert "--model" in cmd
    assert "/models/test-model.gguf" in cmd
    assert "--port" in cmd
    assert "8081" in cmd
    assert "--host" in cmd
    assert "127.0.0.1" in cmd
    assert "-ngl" in cmd
    assert "99" in cmd
    assert "-c" in cmd
    assert "4096" in cmd
    assert "--rpc" not in cmd


def test_build_command_with_workers():
    settings = Settings(
        auth_token="test-token",
        llama_server_binary="/usr/local/bin/llama-server",
        model_directory="/models",
        default_model="test-model.gguf",
        llama_server_port=8081,
        gpu_layers=99,
        context_size=4096,
    )
    mgr = LlamaManager(settings)
    cmd = mgr.build_command(rpc_workers=["192.168.10.50:50052", "10.100.0.2:50052"])
    assert "--rpc" in cmd
    rpc_idx = cmd.index("--rpc")
    assert cmd[rpc_idx + 1] == "192.168.10.50:50052,10.100.0.2:50052"


def test_build_command_no_model_raises():
    settings = Settings(
        auth_token="test-token",
        llama_server_binary="/usr/local/bin/llama-server",
        default_model="",
    )
    mgr = LlamaManager(settings)
    try:
        mgr.build_command(rpc_workers=[])
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "No model configured" in str(e)


def test_is_running_initially_false():
    settings = Settings(auth_token="test-token", default_model="test.gguf")
    mgr = LlamaManager(settings)
    assert mgr.is_running() is False
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_llama_manager.py -v`
Expected: FAIL with `ModuleNotFoundError`

**Step 3: Write orchestrator/llama_manager.py**

```python
import asyncio
import logging
import os
import subprocess
from orchestrator.config import Settings

logger = logging.getLogger("gpu-wire.llama-manager")


class LlamaManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._process: subprocess.Popen | None = None
        self._lock = asyncio.Lock()  # Prevents concurrent start/stop/restart

    def build_command(self, rpc_workers: list[str]) -> list[str]:
        if not self.settings.default_model:
            raise ValueError("No model configured. Set GPU_WIRE_DEFAULT_MODEL.")

        model_path = os.path.join(
            self.settings.model_directory,
            self.settings.default_model,
        )

        cmd = [
            self.settings.llama_server_binary,
            "--model", model_path,
            "--host", "127.0.0.1",
            "--port", str(self.settings.llama_server_port),
            "-ngl", str(self.settings.gpu_layers),
            "-c", str(self.settings.context_size),
        ]

        if rpc_workers:
            cmd.extend(["--rpc", ",".join(rpc_workers)])

        return cmd

    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    async def start(self, rpc_workers: list[str]) -> None:
        async with self._lock:
            await self._start_unlocked(rpc_workers)

    async def _start_unlocked(self, rpc_workers: list[str]) -> None:
        if self.is_running():
            logger.warning("llama-server already running (pid=%d)", self._process.pid)
            return

        cmd = self.build_command(rpc_workers)
        logger.info("Starting llama-server: %s", " ".join(cmd))
        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        logger.info("llama-server started (pid=%d)", self._process.pid)

        # Wait briefly for it to either crash or start listening
        await asyncio.sleep(1)
        if not self.is_running():
            stderr = self._process.stderr.read().decode() if self._process.stderr else ""
            raise RuntimeError(f"llama-server exited immediately: {stderr[:500]}")

    async def stop(self) -> None:
        async with self._lock:
            await self._stop_unlocked()

    async def _stop_unlocked(self) -> None:
        if not self.is_running():
            return

        logger.info("Stopping llama-server (pid=%d)", self._process.pid)
        self._process.terminate()

        # Wait up to 10 seconds for graceful shutdown (non-blocking)
        loop = asyncio.get_event_loop()
        for _ in range(100):
            if self._process.poll() is not None:
                break
            await asyncio.sleep(0.1)
        else:
            logger.warning("llama-server did not exit gracefully, killing")
            self._process.kill()
            await loop.run_in_executor(None, self._process.wait)

        self._process = None
        logger.info("llama-server stopped")

    async def restart(self, rpc_workers: list[str]) -> None:
        """Restart with lock held for the entire stop+start sequence."""
        async with self._lock:
            logger.info("Restarting llama-server with %d workers", len(rpc_workers))
            await self._stop_unlocked()
            await self._start_unlocked(rpc_workers)
```

**Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_llama_manager.py -v`
Expected: PASS (4 tests)

**Step 5: Commit**

```bash
git add orchestrator/llama_manager.py tests/test_llama_manager.py
git commit -m "feat(gpu-wire): add llama-server lifecycle manager"
```

---

## Task 4: FastAPI Orchestrator

**Files:**
- Create: `orchestrator/main.py`
- Create: `tests/test_main.py`

**Step 1: Write the failing tests**

`tests/test_main.py`:
```python
import pytest
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, patch, MagicMock
from orchestrator.main import create_app
from orchestrator.config import Settings


@pytest.fixture
def settings():
    return Settings(
        auth_token="test-token",
        default_model="test.gguf",
        llama_server_port=8081,
    )


@pytest.fixture
def client(settings):
    app = create_app(settings)
    return TestClient(app)


def test_register_worker(client):
    response = client.post(
        "/gpu-wire/workers/register",
        json={
            "worker_id": "w1",
            "host": "192.168.10.50",
            "rpc_port": 50052,
            "gpu_name": "NVIDIA GeForce RTX 3090",
            "gpu_vram_mb": 24576,
            "cuda_version": "12.8",
            "compute_capability": "8.6",
        },
        headers={"Authorization": "Bearer test-token"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "registered"


def test_register_worker_bad_auth(client):
    response = client.post(
        "/gpu-wire/workers/register",
        json={
            "worker_id": "w1",
            "host": "192.168.10.50",
            "rpc_port": 50052,
            "gpu_name": "RTX 3090",
            "gpu_vram_mb": 24576,
            "cuda_version": "12.8",
            "compute_capability": "8.6",
        },
        headers={"Authorization": "Bearer wrong-token"},
    )
    assert response.status_code == 403


def test_heartbeat(client):
    # Register first
    client.post(
        "/gpu-wire/workers/register",
        json={
            "worker_id": "w1",
            "host": "192.168.10.50",
            "rpc_port": 50052,
            "gpu_name": "RTX 3090",
            "gpu_vram_mb": 24576,
            "cuda_version": "12.8",
            "compute_capability": "8.6",
        },
        headers={"Authorization": "Bearer test-token"},
    )
    response = client.post(
        "/gpu-wire/workers/heartbeat",
        json={"worker_id": "w1"},
        headers={"Authorization": "Bearer test-token"},
    )
    assert response.status_code == 200


def test_heartbeat_unknown_worker(client):
    response = client.post(
        "/gpu-wire/workers/heartbeat",
        json={"worker_id": "nonexistent"},
        headers={"Authorization": "Bearer test-token"},
    )
    assert response.status_code == 404


def test_deregister_worker(client):
    client.post(
        "/gpu-wire/workers/register",
        json={
            "worker_id": "w1",
            "host": "192.168.10.50",
            "rpc_port": 50052,
            "gpu_name": "RTX 3090",
            "gpu_vram_mb": 24576,
            "cuda_version": "12.8",
            "compute_capability": "8.6",
        },
        headers={"Authorization": "Bearer test-token"},
    )
    response = client.post(
        "/gpu-wire/workers/deregister",
        json={"worker_id": "w1"},
        headers={"Authorization": "Bearer test-token"},
    )
    assert response.status_code == 200


def test_status_endpoint(client):
    response = client.get("/gpu-wire/status")
    assert response.status_code == 200
    data = response.json()
    assert "workers" in data
    assert "llama_server_running" in data


def test_no_auth_header_rejected(client):
    response = client.post(
        "/gpu-wire/workers/register",
        json={
            "worker_id": "w1",
            "host": "192.168.10.50",
            "rpc_port": 50052,
            "gpu_name": "RTX 3090",
            "gpu_vram_mb": 24576,
            "cuda_version": "12.8",
            "compute_capability": "8.6",
        },
    )
    assert response.status_code == 403
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_main.py -v`
Expected: FAIL with `ModuleNotFoundError`

**Step 3: Write orchestrator/main.py**

```python
import asyncio
import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, Response
from pydantic import BaseModel

from orchestrator.config import Settings
from orchestrator.worker_registry import WorkerRegistry, WorkerInfo
from orchestrator.llama_manager import LlamaManager

logger = logging.getLogger("gpu-wire.orchestrator")


# --- Request/Response Models ---

class RegisterRequest(BaseModel):
    worker_id: str
    host: str
    rpc_port: int = 50052
    gpu_name: str
    gpu_vram_mb: int
    cuda_version: str
    compute_capability: str


class HeartbeatRequest(BaseModel):
    worker_id: str


class DeregisterRequest(BaseModel):
    worker_id: str


# --- Auth ---

def verify_auth(request: Request, settings: Settings) -> None:
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer ") or auth[7:] != settings.auth_token:
        raise HTTPException(status_code=403, detail="Invalid auth token")


# --- App Factory ---

def create_app(settings: Settings | None = None) -> FastAPI:
    if settings is None:
        settings = Settings()

    registry = WorkerRegistry(heartbeat_timeout=settings.heartbeat_timeout_seconds)
    manager = LlamaManager(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Start heartbeat reaper task
        reaper_task = asyncio.create_task(_reap_loop(registry, manager, settings))

        # Start llama-server if a model is configured
        if settings.default_model:
            try:
                await manager.start(registry.rpc_address_list())
            except Exception as e:
                logger.error("Failed to start llama-server: %s", e)

        yield

        # Shutdown
        reaper_task.cancel()
        await manager.stop()

    app = FastAPI(title="GPU Wire Orchestrator", lifespan=lifespan)

    # --- Worker Management Endpoints ---

    @app.post("/gpu-wire/workers/register")
    async def register_worker(req: RegisterRequest, request: Request):
        verify_auth(request, settings)
        info = WorkerInfo(
            worker_id=req.worker_id,
            host=req.host,
            rpc_port=req.rpc_port,
            gpu_name=req.gpu_name,
            gpu_vram_mb=req.gpu_vram_mb,
            cuda_version=req.cuda_version,
            compute_capability=req.compute_capability,
        )
        registry.register(info)
        logger.info("Worker registered: %s (%s, %dMB VRAM)", req.worker_id, req.gpu_name, req.gpu_vram_mb)
        # manager.restart() holds its own lock — safe to fire-and-forget
        asyncio.create_task(_maybe_restart(registry, manager))
        return {"status": "registered", "worker_id": req.worker_id}

    @app.post("/gpu-wire/workers/heartbeat")
    async def heartbeat(req: HeartbeatRequest, request: Request):
        verify_auth(request, settings)
        if not registry.heartbeat(req.worker_id):
            raise HTTPException(status_code=404, detail="Unknown worker")
        return {"status": "ok"}

    @app.post("/gpu-wire/workers/deregister")
    async def deregister_worker(req: DeregisterRequest, request: Request):
        verify_auth(request, settings)
        registry.deregister(req.worker_id)
        logger.info("Worker deregistered: %s", req.worker_id)
        asyncio.create_task(_maybe_restart(registry, manager))
        return {"status": "deregistered"}

    @app.get("/gpu-wire/status")
    async def status():
        return {
            "llama_server_running": manager.is_running(),
            "model": settings.default_model,
            "workers": [
                {
                    "worker_id": w.worker_id,
                    "host": w.host,
                    "rpc_port": w.rpc_port,
                    "gpu_name": w.gpu_name,
                    "gpu_vram_mb": w.gpu_vram_mb,
                    "cuda_version": w.cuda_version,
                }
                for w in registry.workers.values()
            ],
        }

    # --- OpenAI-Compatible Streaming Proxy ---

    @app.api_route("/v1/{path:path}", methods=["GET", "POST"])
    async def proxy_to_llama(path: str, request: Request):
        if not manager.is_running():
            raise HTTPException(status_code=503, detail="llama-server is not running")

        target_url = f"http://127.0.0.1:{settings.llama_server_port}/v1/{path}"
        fwd_headers = {k: v for k, v in request.headers.items()
                       if k.lower() not in ("host", "transfer-encoding")}
        body = await request.body()

        client = httpx.AsyncClient(timeout=300.0)
        req = client.build_request(
            method=request.method,
            url=target_url,
            headers=fwd_headers,
            content=body,
        )
        upstream = await client.send(req, stream=True)

        # Stream the response back to the caller (token-by-token for SSE)
        async def stream_body():
            try:
                async for chunk in upstream.aiter_bytes():
                    yield chunk
            finally:
                await upstream.aclose()
                await client.aclose()

        # Filter hop-by-hop headers from upstream
        resp_headers = {k: v for k, v in upstream.headers.items()
                        if k.lower() not in ("transfer-encoding", "content-length")}

        return StreamingResponse(
            content=stream_body(),
            status_code=upstream.status_code,
            headers=resp_headers,
        )

    return app


async def _maybe_restart(registry: WorkerRegistry, manager: LlamaManager) -> None:
    """Restart llama-server if the worker pool has changed.
    Safe to call concurrently — manager.restart() holds its own asyncio.Lock.
    """
    if not registry.pool_changed:
        return
    registry.acknowledge_change()
    if not manager.settings.default_model:
        logger.warning("Worker pool changed but no model configured — skipping restart")
        return
    try:
        await manager.restart(registry.rpc_address_list())
    except Exception as e:
        logger.error("Failed to restart llama-server: %s", e)


async def _reap_loop(registry: WorkerRegistry, manager: LlamaManager, settings: Settings) -> None:
    """Periodically check for expired workers."""
    while True:
        await asyncio.sleep(settings.heartbeat_interval_seconds)
        expired = registry.reap_expired()
        if expired:
            logger.warning("Reaped expired workers: %s", expired)
            await _maybe_restart(registry, manager)
```

**Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_main.py -v`
Expected: PASS (7 tests)

**Step 5: Commit**

```bash
git add orchestrator/main.py tests/test_main.py
git commit -m "feat(gpu-wire): add FastAPI orchestrator with proxy and worker management"
```

---

## Task 5: Worker Agent

**Files:**
- Create: `worker/gpu_wire_worker.py`
- Create: `worker/requirements.txt`
- Create: `tests/test_worker.py`

**Step 1: Write worker/requirements.txt**

```
requests>=2.32.0
```

**Step 2: Write the failing tests**

`tests/test_worker.py`:
```python
from worker.gpu_wire_worker import parse_gpu_info, build_registration_payload


def test_parse_gpu_info_single_gpu():
    # nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader,nounits
    csv_output = "NVIDIA GeForce RTX 3090, 24576, 572.83, 8.6"
    gpu = parse_gpu_info(csv_output)
    assert gpu["gpu_name"] == "NVIDIA GeForce RTX 3090"
    assert gpu["gpu_vram_mb"] == 24576
    assert gpu["driver_version"] == "572.83"
    assert gpu["compute_capability"] == "8.6"


def test_parse_gpu_info_multi_gpu_takes_first():
    csv_output = "NVIDIA GeForce RTX 3090, 24576, 572.83, 8.6\nNVIDIA GeForce RTX 3060, 12288, 572.83, 8.6"
    gpu = parse_gpu_info(csv_output)
    assert gpu["gpu_name"] == "NVIDIA GeForce RTX 3090"


def test_parse_cuda_version():
    from worker.gpu_wire_worker import parse_cuda_version
    header = """
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 572.83                Driver Version: 572.83         CUDA Version: 12.8      |
|--------------------------------------------+------------------------+-------------------+
"""
    version = parse_cuda_version(header)
    assert version == "12.8"


def test_build_registration_payload():
    gpu = {
        "gpu_name": "NVIDIA GeForce RTX 3090",
        "gpu_vram_mb": 24576,
        "driver_version": "572.83",
        "compute_capability": "8.6",
    }
    payload = build_registration_payload(
        gpu_info=gpu,
        cuda_version="12.8",
        host="192.168.10.50",
        rpc_port=50052,
    )
    assert payload["worker_id"] is not None
    assert payload["host"] == "192.168.10.50"
    assert payload["rpc_port"] == 50052
    assert payload["gpu_name"] == "NVIDIA GeForce RTX 3090"
    assert payload["gpu_vram_mb"] == 24576
    assert payload["cuda_version"] == "12.8"
    assert payload["compute_capability"] == "8.6"
```

**Step 3: Run test to verify it fails**

Run: `python -m pytest tests/test_worker.py -v`
Expected: FAIL with `ModuleNotFoundError`

**Step 4: Create worker/__init__.py and write worker/gpu_wire_worker.py**

```bash
touch worker/__init__.py
```

`worker/gpu_wire_worker.py`:
```python
"""
GPU Wire Worker Agent

Detects local GPU hardware, registers with the GPU Wire orchestrator,
runs llama.cpp rpc-server, and maintains heartbeat.

Usage:
    python gpu_wire_worker.py \
        --orchestrator-url http://192.168.10.22:50051 \
        --auth-token <token> \
        --host <this-machine-ip> \
        [--rpc-port 50052] \
        [--rpc-server-binary ./rpc-server]
"""

import argparse
import logging
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import time
import uuid

import requests

logger = logging.getLogger("gpu-wire.worker")


def parse_gpu_info(csv_output: str) -> dict:
    """Parse nvidia-smi CSV output (noheader, nounits) for the first GPU."""
    line = csv_output.strip().split("\n")[0]
    parts = [p.strip() for p in line.split(",")]
    return {
        "gpu_name": parts[0],
        "gpu_vram_mb": int(parts[1]),
        "driver_version": parts[2],
        "compute_capability": parts[3],
    }


def parse_cuda_version(smi_output: str) -> str:
    """Parse CUDA version from nvidia-smi standard output header."""
    match = re.search(r"CUDA Version:\s+([\d.]+)", smi_output)
    return match.group(1) if match else "unknown"


def _wait_for_port(host: str, port: int, timeout: float = 15, process=None) -> bool:
    """Poll until a TCP port is accepting connections, or timeout."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process and process.poll() is not None:
            return False  # Process exited
        try:
            sock = socket.create_connection((host, port), timeout=1)
            sock.close()
            return True
        except (ConnectionRefusedError, OSError):
            time.sleep(0.5)
    return False


def detect_gpu() -> tuple[dict, str]:
    """Run nvidia-smi and return (gpu_info_dict, cuda_version)."""
    csv_result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    gpu_info = parse_gpu_info(csv_result.stdout)

    header_result = subprocess.run(
        ["nvidia-smi"],
        capture_output=True, text=True, check=True,
    )
    cuda_version = parse_cuda_version(header_result.stdout)

    return gpu_info, cuda_version


def build_registration_payload(
    gpu_info: dict,
    cuda_version: str,
    host: str,
    rpc_port: int,
) -> dict:
    """Build the JSON payload for orchestrator registration."""
    worker_id = f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}"
    return {
        "worker_id": worker_id,
        "host": host,
        "rpc_port": rpc_port,
        "gpu_name": gpu_info["gpu_name"],
        "gpu_vram_mb": gpu_info["gpu_vram_mb"],
        "cuda_version": cuda_version,
        "compute_capability": gpu_info["compute_capability"],
    }


def register(orchestrator_url: str, auth_token: str, payload: dict) -> bool:
    """Register this worker with the orchestrator."""
    try:
        resp = requests.post(
            f"{orchestrator_url}/gpu-wire/workers/register",
            json=payload,
            headers={"Authorization": f"Bearer {auth_token}"},
            timeout=10,
        )
        resp.raise_for_status()
        logger.info("Registered as %s", payload["worker_id"])
        return True
    except Exception as e:
        logger.error("Registration failed: %s", e)
        return False


def deregister(orchestrator_url: str, auth_token: str, worker_id: str) -> None:
    """Deregister this worker from the orchestrator."""
    try:
        requests.post(
            f"{orchestrator_url}/gpu-wire/workers/deregister",
            json={"worker_id": worker_id},
            headers={"Authorization": f"Bearer {auth_token}"},
            timeout=10,
        )
        logger.info("Deregistered %s", worker_id)
    except Exception as e:
        logger.warning("Deregister failed (orchestrator may be down): %s", e)


def heartbeat_loop(
    orchestrator_url: str,
    auth_token: str,
    worker_id: str,
    interval: int = 10,
) -> None:
    """Send heartbeats until interrupted."""
    while True:
        try:
            resp = requests.post(
                f"{orchestrator_url}/gpu-wire/workers/heartbeat",
                json={"worker_id": worker_id},
                headers={"Authorization": f"Bearer {auth_token}"},
                timeout=10,
            )
            if resp.status_code == 404:
                logger.warning("Orchestrator lost our registration, re-registering not implemented yet")
        except requests.ConnectionError:
            logger.warning("Heartbeat failed — orchestrator unreachable")
        except Exception as e:
            logger.warning("Heartbeat error: %s", e)
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description="GPU Wire Worker Agent")
    parser.add_argument("--orchestrator-url", required=True, help="URL of GPU Wire orchestrator (e.g., http://192.168.10.22:50051)")
    parser.add_argument("--auth-token", required=True, help="Auth token for orchestrator")
    parser.add_argument("--host", required=True, help="IP address of this machine reachable by orchestrator")
    parser.add_argument("--rpc-port", type=int, default=50052, help="Port for rpc-server (default: 50052)")
    parser.add_argument("--rpc-server-binary", default="rpc-server", help="Path to rpc-server binary")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")

    # Detect GPU
    logger.info("Detecting GPU hardware...")
    gpu_info, cuda_version = detect_gpu()
    logger.info("Found: %s (%d MB VRAM, CUDA %s)", gpu_info["gpu_name"], gpu_info["gpu_vram_mb"], cuda_version)

    # Build payload
    payload = build_registration_payload(gpu_info, cuda_version, args.host, args.rpc_port)

    # Start rpc-server
    logger.info("Starting rpc-server on 0.0.0.0:%d", args.rpc_port)
    rpc_proc = subprocess.Popen(
        [args.rpc_server_binary, "-H", "0.0.0.0", "-p", str(args.rpc_port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    # Wait for rpc-server to bind its port (TCP readiness check)
    if not _wait_for_port("127.0.0.1", args.rpc_port, timeout=15, process=rpc_proc):
        logger.error("rpc-server failed to start or bind port %d within 15s", args.rpc_port)
        rpc_proc.terminate()
        sys.exit(1)
    logger.info("rpc-server is ready on port %d", args.rpc_port)

    # Register with orchestrator
    if not register(args.orchestrator_url, args.auth_token, payload):
        rpc_proc.terminate()
        sys.exit(1)

    # Handle shutdown gracefully
    def shutdown(signum, frame):
        logger.info("Shutting down...")
        deregister(args.orchestrator_url, args.auth_token, payload["worker_id"])
        rpc_proc.terminate()
        rpc_proc.wait(timeout=10)
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    if platform.system() != "Windows":
        signal.signal(signal.SIGHUP, shutdown)

    # Heartbeat loop (blocks until interrupted)
    heartbeat_loop(args.orchestrator_url, args.auth_token, payload["worker_id"])


if __name__ == "__main__":
    main()
```

**Step 5: Run test to verify it passes**

Run: `python -m pytest tests/test_worker.py -v`
Expected: PASS (4 tests)

**Step 6: Commit**

```bash
git add worker/ tests/test_worker.py
git commit -m "feat(gpu-wire): add worker agent with GPU detection and registration"
```

---

## Task 6: Worker Install Scripts

**Files:**
- Create: `worker/gpu-wire-install.sh` (Linux)
- Create: `worker/gpu-wire-install.ps1` (Windows)

**Step 1: Write worker/gpu-wire-install.sh**

```bash
#!/usr/bin/env bash
# GPU Wire Worker — Linux Installer
# Downloads rpc-server binary (CUDA) and sets up the worker agent.
#
# Usage:
#   curl -sSL <url>/gpu-wire-install.sh | bash -s -- \
#     --orchestrator-url http://192.168.10.22:50051 \
#     --auth-token <token> \
#     --host <this-machine-ip>

set -euo pipefail

INSTALL_DIR="/opt/gpu-wire"
LLAMA_CPP_VERSION="b8322"  # Update as needed
CUDA_VERSION="12.4"

echo "=== GPU Wire Worker Installer ==="

# Parse args (pass through to worker agent)
ORCH_URL=""
AUTH_TOKEN=""
HOST_IP=""
RPC_PORT="50052"

while [[ $# -gt 0 ]]; do
    case $1 in
        --orchestrator-url) ORCH_URL="$2"; shift 2 ;;
        --auth-token) AUTH_TOKEN="$2"; shift 2 ;;
        --host) HOST_IP="$2"; shift 2 ;;
        --rpc-port) RPC_PORT="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if [[ -z "$ORCH_URL" || -z "$AUTH_TOKEN" || -z "$HOST_IP" ]]; then
    echo "Required: --orchestrator-url, --auth-token, --host"
    exit 1
fi

# Check for NVIDIA GPU
if ! command -v nvidia-smi &>/dev/null; then
    echo "ERROR: nvidia-smi not found. Install NVIDIA drivers first."
    exit 1
fi
echo "GPU detected: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

# Create install directory
sudo mkdir -p "$INSTALL_DIR"
sudo chown "$(whoami)" "$INSTALL_DIR"

# Download llama.cpp CUDA release
ARCHIVE="llama-${LLAMA_CPP_VERSION}-bin-ubuntu-x64-cuda-${CUDA_VERSION}.tar.gz"
DOWNLOAD_URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_CPP_VERSION}/${ARCHIVE}"

echo "Downloading rpc-server from llama.cpp ${LLAMA_CPP_VERSION}..."
cd /tmp
if [[ ! -f "$ARCHIVE" ]]; then
    curl -sSL -o "$ARCHIVE" "$DOWNLOAD_URL"
fi
tar xzf "$ARCHIVE" -C "$INSTALL_DIR"
# Find the rpc-server binary wherever it extracted
RPC_BIN=$(find "$INSTALL_DIR" -name "rpc-server" -type f 2>/dev/null | head -1)
if [[ -z "$RPC_BIN" ]]; then
    echo "ERROR: rpc-server binary not found after extraction. Check tarball structure."
    echo "Contents: $(ls -la "$INSTALL_DIR")"
    exit 1
fi
chmod +x "$RPC_BIN"
# Normalize to a known path
mkdir -p "${INSTALL_DIR}/bin"
cp "$RPC_BIN" "${INSTALL_DIR}/bin/rpc-server"
echo "rpc-server installed to ${INSTALL_DIR}/bin/rpc-server"

# Install Python dependencies for worker agent
echo "Installing Python dependencies..."
sudo apt-get install -y -qq python3 python3-pip python3-venv 2>/dev/null || true
python3 -m venv "${INSTALL_DIR}/venv"
"${INSTALL_DIR}/venv/bin/pip" install -q requests

# Copy worker agent
cp "$(dirname "$0")/gpu_wire_worker.py" "${INSTALL_DIR}/gpu_wire_worker.py" 2>/dev/null || {
    echo "NOTE: gpu_wire_worker.py not found locally."
    echo "Copy it manually to ${INSTALL_DIR}/gpu_wire_worker.py"
}

# Open firewall for RPC port (AI-01 connects inbound to this worker)
if command -v ufw &>/dev/null; then
    sudo ufw allow from 192.168.10.22 to any port "$RPC_PORT" proto tcp comment "GPU Wire RPC from AI-01"
    echo "UFW rule added: allow 192.168.10.22 -> port $RPC_PORT"
fi

# Create systemd service
sudo tee /etc/systemd/system/gpu-wire-worker.service > /dev/null <<EOF
[Unit]
Description=GPU Wire Worker Agent
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$(whoami)
WorkingDirectory=${INSTALL_DIR}
ExecStart=${INSTALL_DIR}/venv/bin/python ${INSTALL_DIR}/gpu_wire_worker.py \
    --orchestrator-url ${ORCH_URL} \
    --auth-token ${AUTH_TOKEN} \
    --host ${HOST_IP} \
    --rpc-port ${RPC_PORT} \
    --rpc-server-binary ${INSTALL_DIR}/bin/rpc-server
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable gpu-wire-worker
sudo systemctl start gpu-wire-worker

echo ""
echo "=== GPU Wire Worker installed ==="
echo "  Status: sudo systemctl status gpu-wire-worker"
echo "  Logs:   sudo journalctl -u gpu-wire-worker -f"
echo "  Stop:   sudo systemctl stop gpu-wire-worker"
```

**Step 2: Write worker/gpu-wire-install.ps1**

```powershell
# GPU Wire Worker — Windows Installer
# Downloads rpc-server.exe (CUDA) and sets up the worker agent.
#
# Usage (Admin PowerShell):
#   .\gpu-wire-install.ps1 `
#     -OrchestratorUrl "http://192.168.10.22:50051" `
#     -AuthToken "<token>" `
#     -HostIP "<this-machine-ip>"

param(
    [Parameter(Mandatory)][string]$OrchestratorUrl,
    [Parameter(Mandatory)][string]$AuthToken,
    [Parameter(Mandatory)][string]$HostIP,
    [int]$RpcPort = 50052
)

$ErrorActionPreference = "Stop"
$InstallDir = "C:\gpu-wire"
$LlamaCppVersion = "b8322"
$CudaVersion = "12.4"

Write-Host "=== GPU Wire Worker Installer ===" -ForegroundColor Cyan

# Check for NVIDIA GPU
try {
    $gpuName = & nvidia-smi --query-gpu=name --format=csv,noheader | Select-Object -First 1
    Write-Host "GPU detected: $gpuName"
} catch {
    Write-Host "ERROR: nvidia-smi not found. Install NVIDIA drivers first." -ForegroundColor Red
    exit 1
}

# Create install directory
if (-not (Test-Path $InstallDir)) { New-Item -ItemType Directory -Path $InstallDir | Out-Null }

# Download llama.cpp CUDA release
$binArchive = "llama-$LlamaCppVersion-bin-win-cuda-$CudaVersion-x64.zip"
$cudartArchive = "cudart-llama-bin-win-cuda-$CudaVersion-x64.zip"
$baseUrl = "https://github.com/ggml-org/llama.cpp/releases/download/$LlamaCppVersion"

foreach ($archive in @($binArchive, $cudartArchive)) {
    $dest = "$InstallDir\$archive"
    if (-not (Test-Path $dest)) {
        Write-Host "Downloading $archive..."
        Invoke-WebRequest -Uri "$baseUrl/$archive" -OutFile $dest
    }
    Expand-Archive -Path $dest -DestinationPath $InstallDir -Force
}

# Find rpc-server.exe wherever it extracted
$rpcBin = Get-ChildItem -Path $InstallDir -Recurse -Filter "rpc-server.exe" | Select-Object -First 1
if (-not $rpcBin) {
    Write-Host "ERROR: rpc-server.exe not found after extraction. Check zip structure." -ForegroundColor Red
    exit 1
}
# Normalize to a known path
$binDir = "$InstallDir\bin"
if (-not (Test-Path $binDir)) { New-Item -ItemType Directory -Path $binDir | Out-Null }
Copy-Item $rpcBin.FullName "$binDir\rpc-server.exe" -Force
Write-Host "rpc-server.exe installed to $binDir\rpc-server.exe"

# Open Windows Firewall for RPC port (AI-01 connects inbound to this worker)
$fwRuleName = "GPU Wire RPC (port $RpcPort)"
$existingRule = Get-NetFirewallRule -DisplayName $fwRuleName -ErrorAction SilentlyContinue
if (-not $existingRule) {
    New-NetFirewallRule -DisplayName $fwRuleName `
        -Direction Inbound -Protocol TCP -LocalPort $RpcPort `
        -RemoteAddress 192.168.10.22 -Action Allow
    Write-Host "Firewall rule added: allow 192.168.10.22 -> port $RpcPort"
} else {
    Write-Host "Firewall rule already exists: $fwRuleName"
}

# Check for Python
try {
    $pyVersion = & python --version 2>&1
    Write-Host "Python: $pyVersion"
} catch {
    Write-Host "ERROR: Python not found. Install Python 3.12+ first." -ForegroundColor Red
    exit 1
}

# Install Python dependencies
& python -m pip install -q requests

# Copy worker agent
$workerSrc = Join-Path $PSScriptRoot "gpu_wire_worker.py"
if (Test-Path $workerSrc) {
    Copy-Item $workerSrc "$InstallDir\gpu_wire_worker.py"
}

# Create startup script
$startScript = @"
@echo off
cd /d $InstallDir
python gpu_wire_worker.py ^
    --orchestrator-url $OrchestratorUrl ^
    --auth-token $AuthToken ^
    --host $HostIP ^
    --rpc-port $RpcPort ^
    --rpc-server-binary "$InstallDir\bin\rpc-server.exe"
"@
[IO.File]::WriteAllText("$InstallDir\start-worker.bat", $startScript)

# Register as Windows service via NSSM (if available) or create scheduled task
$nssmPath = Get-Command nssm -ErrorAction SilentlyContinue
if ($nssmPath) {
    & nssm install "GPUWireWorker" python "$InstallDir\gpu_wire_worker.py" `
        "--orchestrator-url" $OrchestratorUrl `
        "--auth-token" $AuthToken `
        "--host" $HostIP `
        "--rpc-port" $RpcPort `
        "--rpc-server-binary" "$InstallDir\bin\rpc-server.exe"
    & nssm set "GPUWireWorker" AppDirectory $InstallDir
    & nssm start "GPUWireWorker"
    Write-Host "Installed as Windows service (GPUWireWorker) via NSSM"
} else {
    # Fallback: scheduled task that runs at logon
    $action = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c `"$InstallDir\start-worker.bat`"" -WorkingDirectory $InstallDir
    $trigger = New-ScheduledTaskTrigger -AtLogon
    Register-ScheduledTask -TaskName "GPUWireWorker" -Action $action -Trigger $trigger -RunLevel Highest -Force
    Write-Host "Registered as scheduled task (GPUWireWorker)"
    # Start immediately
    Start-Process -FilePath "cmd.exe" -ArgumentList "/c `"$InstallDir\start-worker.bat`"" -WorkingDirectory $InstallDir
    Write-Host "Worker started"
}

Write-Host ""
Write-Host "=== GPU Wire Worker installed ===" -ForegroundColor Green
Write-Host "  Install dir: $InstallDir"
Write-Host "  Manual start: $InstallDir\start-worker.bat"
```

**Step 3: Commit**

```bash
git add worker/gpu-wire-install.sh worker/gpu-wire-install.ps1
git commit -m "feat(gpu-wire): add Linux and Windows worker install scripts"
```

---

## Task 7: Ansible — Deploy Orchestrator to AI-01

**Files:**
- Create: `ansible/deploy_orchestrator.yml`
- Create: `orchestrator/gpu-wire-orchestrator.service`

**Step 1: Write the systemd service file**

`orchestrator/gpu-wire-orchestrator.service`:
```ini
[Unit]
Description=GPU Wire Orchestrator
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=ansible_service
WorkingDirectory=/opt/gpu-wire/orchestrator
ExecStart=/opt/gpu-wire/orchestrator/venv/bin/uvicorn orchestrator.main:create_app --factory --host 0.0.0.0 --port 11434
Restart=on-failure
RestartSec=3
# Auth token and model MUST be set via drop-in override (see deploy_orchestrator.yml)
# Do NOT set empty defaults here — Settings validator rejects empty auth_token

[Install]
WantedBy=multi-user.target
```

**Step 2: Write ansible/deploy_orchestrator.yml**

```yaml
---
# Deploy GPU Wire Orchestrator to AI-01
# Builds llama.cpp from source (CPU+RPC), installs orchestrator, starts service.
#
# Prerequisites: AI-01 bootstrapped with SSH (ansible_service user)
#
# Run:
#   scp -i ~/.ssh/id_ed25519_ansible ansible/deploy_orchestrator.yml ansible_service@192.168.20.11:/tmp/
#   ssh_ansible.ps1 "cd /etc/ansible && ansible-playbook /tmp/deploy_orchestrator.yml --vault-password-file .vault_pass.txt -e '@inventory/group_vars/vault.yml'"

- name: Deploy GPU Wire Orchestrator
  hosts: ai-01
  become: yes
  vars:
    gpu_wire_dir: /opt/gpu-wire
    llama_cpp_version: "b8322"
    gpu_wire_auth_token: "{{ vault_gpu_wire_auth_token | default('CHANGE_ME') }}"
    gpu_wire_model: ""  # Set after downloading a model
    desktop_subnet: "192.168.0.0/24"  # Desktop LAN — adjust if desktop is on a different VLAN

  tasks:
    # --- System Dependencies ---
    - name: Install build dependencies
      ansible.builtin.apt:
        name:
          - build-essential
          - cmake
          - git
          - python3
          - python3-pip
          - python3-venv
        state: present
        update_cache: yes

    # --- Directory Structure ---
    - name: Create GPU Wire directories
      ansible.builtin.file:
        path: "{{ item }}"
        state: directory
        owner: ansible_service
        group: ansible_service
        mode: "0755"
      loop:
        - "{{ gpu_wire_dir }}"
        - "{{ gpu_wire_dir }}/models"
        - "{{ gpu_wire_dir }}/orchestrator"

    # --- Download prebuilt llama.cpp (CPU + RPC) ---
    # Using prebuilt release avoids OOM during compilation on small VMs
    - name: Download llama.cpp release tarball
      ansible.builtin.get_url:
        url: "https://github.com/ggml-org/llama.cpp/releases/download/{{ llama_cpp_version }}/llama-{{ llama_cpp_version }}-bin-ubuntu-x64.tar.gz"
        dest: "/tmp/llama-{{ llama_cpp_version }}.tar.gz"
        mode: "0644"

    - name: Extract llama.cpp binaries
      ansible.builtin.unarchive:
        src: "/tmp/llama-{{ llama_cpp_version }}.tar.gz"
        dest: "{{ gpu_wire_dir }}/llama-cpp"
        remote_src: yes
        creates: "{{ gpu_wire_dir }}/llama-cpp"

    - name: Find llama-server binary
      ansible.builtin.shell: "find {{ gpu_wire_dir }}/llama-cpp -name 'llama-server' -type f | head -1"
      register: llama_server_path
      changed_when: false

    - name: Verify llama-server binary found
      ansible.builtin.assert:
        that: llama_server_path.stdout | length > 0
        fail_msg: "llama-server binary not found in release tarball"

    - name: Make llama-server executable
      ansible.builtin.file:
        path: "{{ llama_server_path.stdout }}"
        mode: "0755"

    # --- Deploy Orchestrator Code ---
    - name: Copy orchestrator files
      ansible.builtin.copy:
        src: "{{ item.src }}"
        dest: "{{ gpu_wire_dir }}/orchestrator/{{ item.dest }}"
        owner: ansible_service
        group: ansible_service
        mode: "0644"
      loop:
        - { src: "orchestrator/main.py", dest: "orchestrator/main.py" }
        - { src: "orchestrator/config.py", dest: "orchestrator/config.py" }
        - { src: "orchestrator/worker_registry.py", dest: "orchestrator/worker_registry.py" }
        - { src: "orchestrator/llama_manager.py", dest: "orchestrator/llama_manager.py" }
        - { src: "orchestrator/__init__.py", dest: "orchestrator/__init__.py" }
        - { src: "orchestrator/requirements.txt", dest: "requirements.txt" }

    - name: Create Python virtualenv and install dependencies
      ansible.builtin.pip:
        requirements: "{{ gpu_wire_dir }}/orchestrator/requirements.txt"
        virtualenv: "{{ gpu_wire_dir }}/orchestrator/venv"
        virtualenv_command: python3 -m venv

    # --- Systemd Service ---
    - name: Install systemd service
      ansible.builtin.template:
        src: orchestrator/gpu-wire-orchestrator.service
        dest: /etc/systemd/system/gpu-wire-orchestrator.service
        mode: "0644"
      notify: Restart GPU Wire Orchestrator

    - name: Create systemd drop-in directory
      ansible.builtin.file:
        path: /etc/systemd/system/gpu-wire-orchestrator.service.d
        state: directory
        mode: "0755"

    - name: Override service environment with auth token
      ansible.builtin.copy:
        dest: /etc/systemd/system/gpu-wire-orchestrator.service.d/override.conf
        content: |
          [Service]
          Environment="GPU_WIRE_AUTH_TOKEN={{ gpu_wire_auth_token }}"
          Environment="GPU_WIRE_DEFAULT_MODEL={{ gpu_wire_model }}"
          Environment="GPU_WIRE_MODEL_DIRECTORY={{ gpu_wire_dir }}/models"
          Environment="GPU_WIRE_LLAMA_SERVER_BINARY={{ llama_server_path.stdout }}"
        mode: "0600"
      notify: Restart GPU Wire Orchestrator

    - name: Enable and start GPU Wire Orchestrator service
      ansible.builtin.systemd:
        name: gpu-wire-orchestrator
        enabled: yes
        state: started
        daemon_reload: yes

    # --- UFW Rules ---
    - name: Allow orchestrator proxy port from VLAN 10
      community.general.ufw:
        rule: allow
        port: "11434"
        proto: tcp
        from_ip: 192.168.10.0/24
        comment: "GPU Wire - OpenAI proxy (VLAN 10)"

    - name: Allow worker registration from VLAN 10
      community.general.ufw:
        rule: allow
        port: "50051"
        proto: tcp
        from_ip: 192.168.10.0/24
        comment: "GPU Wire - Worker registration (VLAN 10)"

    - name: Allow worker registration from VLAN 20
      community.general.ufw:
        rule: allow
        port: "50051"
        proto: tcp
        from_ip: 192.168.20.0/24
        comment: "GPU Wire - Worker registration (VLAN 20)"

    - name: Allow worker registration from desktop LAN
      community.general.ufw:
        rule: allow
        port: "50051"
        proto: tcp
        from_ip: "{{ desktop_subnet }}"
        comment: "GPU Wire - Worker registration (Desktop LAN)"

    - name: Allow orchestrator proxy from desktop LAN (for Open WebUI Docker)
      community.general.ufw:
        rule: allow
        port: "11434"
        proto: tcp
        from_ip: "{{ desktop_subnet }}"
        comment: "GPU Wire - Proxy (Desktop LAN)"

  handlers:
    - name: Restart GPU Wire Orchestrator
      ansible.builtin.systemd:
        name: gpu-wire-orchestrator
        state: restarted
        daemon_reload: yes
```

**Step 3: Commit**

```bash
git add ansible/deploy_orchestrator.yml orchestrator/gpu-wire-orchestrator.service
git commit -m "feat(gpu-wire): add Ansible playbook to deploy orchestrator to AI-01"
```

---

## Task 8: Ansible — Reconfigure Open WebUI + Remove Ollama

**Files:**
- Create: `ansible/remove_ollama.yml`

**Step 1: Write ansible/remove_ollama.yml**

```yaml
---
# Reconfigure Open WebUI to use GPU Wire orchestrator and remove Ollama.
#
# Run:
#   scp -i ~/.ssh/id_ed25519_ansible ansible/remove_ollama.yml ansible_service@192.168.20.11:/tmp/
#   ssh_ansible.ps1 "cd /etc/ansible && ansible-playbook /tmp/remove_ollama.yml --vault-password-file .vault_pass.txt -e '@inventory/group_vars/vault.yml'"

- name: Switch Open WebUI to GPU Wire + Remove Ollama
  hosts: ai-01
  become: yes
  vars:
    open_webui_dir: /opt/open-webui

  tasks:
    # --- Reconfigure Open WebUI ---
    # Pre-flight: verify GPU Wire orchestrator is reachable before switching
    - name: Verify GPU Wire orchestrator is running
      ansible.builtin.uri:
        url: http://localhost:11434/gpu-wire/status
        return_content: yes
      register: orchestrator_check
      failed_when: orchestrator_check.status != 200

    - name: Display orchestrator status
      ansible.builtin.debug:
        msg: "Orchestrator status: {{ orchestrator_check.json }}"

    # Step 1: Deploy with RESET_CONFIG_ON_START to force backend switch
    - name: Write migration docker-compose.yml (one-time config reset)
      ansible.builtin.copy:
        dest: "{{ open_webui_dir }}/docker-compose.yml"
        content: |
          services:
            open-webui:
              image: ghcr.io/open-webui/open-webui:main
              container_name: open-webui
              restart: unless-stopped
              ports:
                - '8080:8080'
              environment:
                OLLAMA_BASE_URL: ''
                OPENAI_API_BASE_URL: 'http://host.docker.internal:11434/v1'
                OPENAI_API_KEY: 'gpu-wire-local'
                RESET_CONFIG_ON_START: 'true'
              extra_hosts:
                - 'host.docker.internal:host-gateway'
              volumes:
                - open-webui-data:/app/backend/data
              logging:
                driver: json-file
                options:
                  max-size: '10m'
                  max-file: '3'
          volumes:
            open-webui-data:
        mode: "0644"

    - name: Restart Open WebUI to apply config reset
      ansible.builtin.shell: |
        cd {{ open_webui_dir }} && docker compose up -d --force-recreate

    - name: Wait for Open WebUI to respond
      ansible.builtin.uri:
        url: http://localhost:8080
        status_code: 200
      register: webui_health
      retries: 6
      delay: 10
      until: webui_health.status == 200

    # Step 2: Remove RESET_CONFIG_ON_START so user settings persist on future restarts
    - name: Write final docker-compose.yml (without config reset)
      ansible.builtin.copy:
        dest: "{{ open_webui_dir }}/docker-compose.yml"
        content: |
          services:
            open-webui:
              image: ghcr.io/open-webui/open-webui:main
              container_name: open-webui
              restart: unless-stopped
              ports:
                - '8080:8080'
              environment:
                OLLAMA_BASE_URL: ''
                OPENAI_API_BASE_URL: 'http://host.docker.internal:11434/v1'
                OPENAI_API_KEY: 'gpu-wire-local'
              extra_hosts:
                - 'host.docker.internal:host-gateway'
              volumes:
                - open-webui-data:/app/backend/data
              logging:
                driver: json-file
                options:
                  max-size: '10m'
                  max-file: '3'
          volumes:
            open-webui-data:
        mode: "0644"

    - name: Restart Open WebUI with final config
      ansible.builtin.shell: |
        cd {{ open_webui_dir }} && docker compose up -d --force-recreate

    # --- Remove Ollama ---
    - name: Stop Ollama service
      ansible.builtin.systemd:
        name: ollama
        state: stopped
        enabled: no
      ignore_errors: yes

    - name: Remove Ollama binary
      ansible.builtin.file:
        path: /usr/local/bin/ollama
        state: absent

    - name: Remove Ollama systemd files
      ansible.builtin.file:
        path: "{{ item }}"
        state: absent
      loop:
        - /etc/systemd/system/ollama.service
        - /etc/systemd/system/ollama.service.d

    - name: Remove Ollama model cache
      ansible.builtin.file:
        path: /usr/share/ollama/.ollama
        state: absent

    - name: Remove Ollama user
      ansible.builtin.user:
        name: ollama
        state: absent
        remove: yes
      ignore_errors: yes

    - name: Reload systemd
      ansible.builtin.systemd:
        daemon_reload: yes

    - name: Display status
      ansible.builtin.debug:
        msg: |
          Open WebUI reconfigured to use GPU Wire orchestrator.
          Ollama removed.
          Verify: http://chat.rowdybear.xyz:8080
```

**Step 2: Commit**

```bash
git add ansible/remove_ollama.yml
git commit -m "feat(gpu-wire): add playbook to switch Open WebUI backend and remove Ollama"
```

---

## Task 9: Enroll First Worker — Windows Desktop (RTX 3090)

**This task is manual execution, not code.**

**Step 1: Download a test model on AI-01**

```bash
# From Windows (via Ansible SSH hop):
powershell.exe -File ssh_ansible.ps1 "ssh ansible_service@192.168.10.22 'mkdir -p /opt/gpu-wire/models && cd /opt/gpu-wire/models && curl -L -o tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf'"
```

**Step 2: Set the model in the orchestrator config**

```bash
# Update the systemd override on AI-01:
powershell.exe -File ssh_ansible.ps1 "ssh ansible_service@192.168.10.22 'sudo sed -i \"s/GPU_WIRE_DEFAULT_MODEL=.*/GPU_WIRE_DEFAULT_MODEL=tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf/\" /etc/systemd/system/gpu-wire-orchestrator.service.d/override.conf && sudo systemctl daemon-reload && sudo systemctl restart gpu-wire-orchestrator'"
```

**Step 3: Verify orchestrator is running**

```bash
powershell.exe -File ssh_ansible.ps1 "ssh ansible_service@192.168.10.22 'curl -s http://localhost:11434/gpu-wire/status'"
```

Expected: `{"llama_server_running": true, "model": "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf", "workers": []}`

**Step 4: Verify Open WebUI can reach the orchestrator (CPU-only, slow but works)**

Open http://chat.rowdybear.xyz:8080 and send a test message. Should get a response (slowly, CPU-only).

**Step 5: Run the Windows installer on the desktop**

```powershell
# In Admin PowerShell on the desktop:
cd "C:\Users\Barrett\Documents\House\homelab\GPU Wire\worker"
.\gpu-wire-install.ps1 `
    -OrchestratorUrl "http://192.168.10.22:50051" `
    -AuthToken "<token-from-AI-01-config>" `
    -HostIP "<desktop-VLAN-IP>"
```

Note: The desktop IP must be routable from AI-01. If the desktop is on a different VLAN, use the IP that AI-01 can reach. If on the same VLAN 10, use the 192.168.10.x IP.

**Step 6: Verify worker is connected**

```bash
powershell.exe -File ssh_ansible.ps1 "ssh ansible_service@192.168.10.22 'curl -s http://localhost:11434/gpu-wire/status'"
```

Expected: Workers array should contain the desktop with RTX 3090 info.

**Step 7: Test GPU-accelerated inference**

Open http://chat.rowdybear.xyz:8080 and send a test message. Response should be dramatically faster.

**Step 8: Load a production model**

```bash
# Download a larger model (llama-3-8b Q4_K_M, ~4.7GB, fits easily in 24GB VRAM):
powershell.exe -File ssh_ansible.ps1 "ssh ansible_service@192.168.10.22 'cd /opt/gpu-wire/models && curl -L -o Meta-Llama-3-8B-Instruct-Q4_K_M.gguf https://huggingface.co/bartowski/Meta-Llama-3-8B-Instruct-GGUF/resolve/main/Meta-Llama-3-8B-Instruct-Q4_K_M.gguf'"

# Update the model config and restart:
powershell.exe -File ssh_ansible.ps1 "ssh ansible_service@192.168.10.22 'sudo sed -i \"s/GPU_WIRE_DEFAULT_MODEL=.*/GPU_WIRE_DEFAULT_MODEL=Meta-Llama-3-8B-Instruct-Q4_K_M.gguf/\" /etc/systemd/system/gpu-wire-orchestrator.service.d/override.conf && sudo systemctl daemon-reload && sudo systemctl restart gpu-wire-orchestrator'"
```

---

## Task 10: WireGuard Setup for Remote Workers

**Files:**
- Create: `wireguard/generate_peer.sh`
- Create: `wireguard/wg0.conf.template`

**Step 1: Write wireguard/wg0.conf.template**

```ini
# GPU Wire WireGuard Server Config (AI-01)
# Install: sudo apt install wireguard
# Place at: /etc/wireguard/wg-gpu-wire.conf
# Start: sudo wg-quick up wg-gpu-wire

[Interface]
Address = 10.100.0.1/24
ListenPort = 51820
PrivateKey = <SERVER_PRIVATE_KEY>

# Add peers below (one block per remote worker)
# Generated by: ./generate_peer.sh <worker-name>
```

**Step 2: Write wireguard/generate_peer.sh**

```bash
#!/usr/bin/env bash
# Generate a WireGuard peer config for a remote GPU Wire worker.
#
# Usage: ./generate_peer.sh <worker-name>
# Output: Prints the peer block to add to wg-gpu-wire.conf and a client config file.

set -euo pipefail

WORKER_NAME="${1:?Usage: $0 <worker-name>}"
SERVER_PUBLIC_KEY="${2:?Provide server public key as second arg}"
SERVER_ENDPOINT="${3:?Provide server public IP:port as third arg (e.g., 1.2.3.4:51820)}"

# IP allocation — simple incrementing from 10.100.0.2
NEXT_IP="10.100.0.$(( $(ls wireguard/peers/ 2>/dev/null | wc -l) + 2 ))"

# Generate keys
PRIV_KEY=$(wg genkey)
PUB_KEY=$(echo "$PRIV_KEY" | wg pubkey)
PSK=$(wg genpsk)

# Save peer info
mkdir -p wireguard/peers
cat > "wireguard/peers/${WORKER_NAME}.conf" <<EOF
# Client config for ${WORKER_NAME}
# Copy to remote worker: /etc/wireguard/wg-gpu-wire.conf
# Start: sudo wg-quick up wg-gpu-wire

[Interface]
Address = ${NEXT_IP}/24
PrivateKey = ${PRIV_KEY}

[Peer]
PublicKey = ${SERVER_PUBLIC_KEY}
PresharedKey = ${PSK}
Endpoint = ${SERVER_ENDPOINT}
AllowedIPs = 10.100.0.0/24
PersistentKeepalive = 25
EOF

# Print the server-side peer block
echo ""
echo "=== Add this to /etc/wireguard/wg-gpu-wire.conf on AI-01 ==="
echo ""
echo "# ${WORKER_NAME}"
echo "[Peer]"
echo "PublicKey = ${PUB_KEY}"
echo "PresharedKey = ${PSK}"
echo "AllowedIPs = ${NEXT_IP}/32"
echo ""
echo "=== Client config saved to: wireguard/peers/${WORKER_NAME}.conf ==="
echo "=== Send it securely to the remote worker ==="
```

**Step 3: Commit**

```bash
git add wireguard/
git commit -m "feat(gpu-wire): add WireGuard config template and peer generation script"
```

---

## Deployment Order Summary

| # | Task | Depends On | Environment |
|---|------|-----------|-------------|
| 1 | Project scaffolding + config | — | Local |
| 2 | Worker registry | Task 1 | Local |
| 3 | llama-server manager | Task 1 | Local |
| 4 | FastAPI orchestrator | Tasks 2, 3 | Local |
| 5 | Worker agent | Task 1 | Local |
| 6 | Install scripts | Task 5 | Local |
| 7 | Ansible: deploy orchestrator | Tasks 1-4 | AI-01 |
| 8 | Ansible: reconfigure Open WebUI + remove Ollama | Task 7 | AI-01 |
| 9 | Enroll desktop worker | Tasks 6, 7, 8 | Desktop + AI-01 |
| 10 | WireGuard setup | Task 7 | AI-01 |

Tasks 1-6 can be developed and tested locally before any infrastructure changes. Tasks 7-8 are the cutover. Task 9 is the payoff. Task 10 enables future remote workers.
