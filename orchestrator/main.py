import asyncio
import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse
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
