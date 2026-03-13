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
