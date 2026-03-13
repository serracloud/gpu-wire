import asyncio
import logging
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

        model_path = f"{self.settings.model_directory}/{self.settings.default_model}"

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
