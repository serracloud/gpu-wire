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
    payload: dict,
    interval: int = 10,
) -> None:
    """Send heartbeats until interrupted. Re-registers if orchestrator loses track of us."""
    while True:
        try:
            resp = requests.post(
                f"{orchestrator_url}/gpu-wire/workers/heartbeat",
                json={"worker_id": worker_id},
                headers={"Authorization": f"Bearer {auth_token}"},
                timeout=10,
            )
            if resp.status_code == 404:
                logger.warning("Orchestrator lost our registration, re-registering...")
                register(orchestrator_url, auth_token, payload)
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
    heartbeat_loop(args.orchestrator_url, args.auth_token, payload["worker_id"], payload)


if __name__ == "__main__":
    main()
