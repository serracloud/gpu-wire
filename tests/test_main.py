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
