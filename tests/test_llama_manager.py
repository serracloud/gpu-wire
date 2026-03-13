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
