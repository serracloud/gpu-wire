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
