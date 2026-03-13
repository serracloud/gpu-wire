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
