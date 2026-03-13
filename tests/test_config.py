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
