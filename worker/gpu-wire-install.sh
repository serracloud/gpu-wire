#!/usr/bin/env bash
# GPU Wire Worker — Linux Installer
# Downloads rpc-server binary (CUDA) and sets up the worker agent.
#
# Usage:
#   curl -sSL <url>/gpu-wire-install.sh | bash -s -- \
#     --orchestrator-url http://10.10.10.10:11434 \
#     --auth-token <token> \
#     --host <this-machine-ip>

set -euo pipefail

INSTALL_DIR="/opt/gpu-wire"
LLAMA_CPP_VERSION="b8322"  # Update as needed
CUDA_VERSION="12.4"

echo "=== GPU Wire Worker Installer ==="

# Parse args (pass through to worker agent)
ORCH_URL=""
AUTH_TOKEN=""
HOST_IP=""
RPC_PORT="50052"

while [[ $# -gt 0 ]]; do
    case $1 in
        --orchestrator-url) ORCH_URL="$2"; shift 2 ;;
        --auth-token) AUTH_TOKEN="$2"; shift 2 ;;
        --host) HOST_IP="$2"; shift 2 ;;
        --rpc-port) RPC_PORT="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if [[ -z "$ORCH_URL" || -z "$AUTH_TOKEN" || -z "$HOST_IP" ]]; then
    echo "Required: --orchestrator-url, --auth-token, --host"
    exit 1
fi

# Check for NVIDIA GPU
if ! command -v nvidia-smi &>/dev/null; then
    echo "ERROR: nvidia-smi not found. Install NVIDIA drivers first."
    exit 1
fi
echo "GPU detected: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

# Create install directory
sudo mkdir -p "$INSTALL_DIR"
sudo chown "$(whoami)" "$INSTALL_DIR"

# Download llama.cpp CUDA release
ARCHIVE="llama-${LLAMA_CPP_VERSION}-bin-ubuntu-x64-cuda-${CUDA_VERSION}.tar.gz"
DOWNLOAD_URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_CPP_VERSION}/${ARCHIVE}"

echo "Downloading rpc-server from llama.cpp ${LLAMA_CPP_VERSION}..."
cd /tmp
if [[ ! -f "$ARCHIVE" ]]; then
    curl -sSL -o "$ARCHIVE" "$DOWNLOAD_URL"
fi
tar xzf "$ARCHIVE" -C "$INSTALL_DIR"
# Find the rpc-server binary wherever it extracted
RPC_BIN=$(find "$INSTALL_DIR" -name "rpc-server" -type f 2>/dev/null | head -1)
if [[ -z "$RPC_BIN" ]]; then
    echo "ERROR: rpc-server binary not found after extraction. Check tarball structure."
    echo "Contents: $(ls -la "$INSTALL_DIR")"
    exit 1
fi
chmod +x "$RPC_BIN"
# Normalize to a known path
mkdir -p "${INSTALL_DIR}/bin"
cp "$RPC_BIN" "${INSTALL_DIR}/bin/rpc-server"
echo "rpc-server installed to ${INSTALL_DIR}/bin/rpc-server"

# Install Python dependencies for worker agent
echo "Installing Python dependencies..."
sudo apt-get install -y -qq python3 python3-pip python3-venv 2>/dev/null || true
python3 -m venv "${INSTALL_DIR}/venv"
"${INSTALL_DIR}/venv/bin/pip" install -q requests

# Copy worker agent
cp "$(dirname "$0")/gpu_wire_worker.py" "${INSTALL_DIR}/gpu_wire_worker.py" 2>/dev/null || {
    echo "NOTE: gpu_wire_worker.py not found locally."
    echo "Copy it manually to ${INSTALL_DIR}/gpu_wire_worker.py"
}

# Open firewall for RPC port (AI-01 connects inbound to this worker)
if command -v ufw &>/dev/null; then
    sudo ufw allow from 10.10.10.10 to any port "$RPC_PORT" proto tcp comment "GPU Wire RPC from orchestrator"
    echo "UFW rule added: allow 192.168.10.22 -> port $RPC_PORT"
fi

# Create systemd service
sudo tee /etc/systemd/system/gpu-wire-worker.service > /dev/null <<EOF
[Unit]
Description=GPU Wire Worker Agent
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$(whoami)
WorkingDirectory=${INSTALL_DIR}
ExecStart=${INSTALL_DIR}/venv/bin/python ${INSTALL_DIR}/gpu_wire_worker.py \
    --orchestrator-url ${ORCH_URL} \
    --auth-token ${AUTH_TOKEN} \
    --host ${HOST_IP} \
    --rpc-port ${RPC_PORT} \
    --rpc-server-binary ${INSTALL_DIR}/bin/rpc-server
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable gpu-wire-worker
sudo systemctl start gpu-wire-worker

echo ""
echo "=== GPU Wire Worker installed ==="
echo "  Status: sudo systemctl status gpu-wire-worker"
echo "  Logs:   sudo journalctl -u gpu-wire-worker -f"
echo "  Stop:   sudo systemctl stop gpu-wire-worker"
