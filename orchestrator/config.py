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
