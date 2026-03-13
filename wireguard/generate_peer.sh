#!/usr/bin/env bash
# Generate a WireGuard peer config for a remote GPU Wire worker.
#
# Usage: ./generate_peer.sh <worker-name> <server-public-key> <server-endpoint>
# Example: ./generate_peer.sh home-gaming-rig AbCdEf...= 1.2.3.4:51820
# Output: Prints the peer block to add to wg-gpu-wire.conf and saves a client config file.

set -euo pipefail

WORKER_NAME="${1:?Usage: $0 <worker-name> <server-public-key> <server-endpoint>}"
SERVER_PUBLIC_KEY="${2:?Provide server public key as second arg}"
SERVER_ENDPOINT="${3:?Provide server public IP:port as third arg (e.g., 1.2.3.4:51820)}"

# IP allocation — simple incrementing from 10.100.0.2
NEXT_IP="10.100.0.$(( $(ls wireguard/peers/ 2>/dev/null | wc -l) + 2 ))"

# Generate keys
PRIV_KEY=$(wg genkey)
PUB_KEY=$(echo "$PRIV_KEY" | wg pubkey)
PSK=$(wg genpsk)

# Save peer info
mkdir -p wireguard/peers
cat > "wireguard/peers/${WORKER_NAME}.conf" <<EOF
# Client config for ${WORKER_NAME}
# Copy to remote worker: /etc/wireguard/wg-gpu-wire.conf
# Start: sudo wg-quick up wg-gpu-wire

[Interface]
Address = ${NEXT_IP}/24
PrivateKey = ${PRIV_KEY}

[Peer]
PublicKey = ${SERVER_PUBLIC_KEY}
PresharedKey = ${PSK}
Endpoint = ${SERVER_ENDPOINT}
AllowedIPs = 10.100.0.0/24
PersistentKeepalive = 25
EOF

# Print the server-side peer block
echo ""
echo "=== Add this to /etc/wireguard/wg-gpu-wire.conf on AI-01 ==="
echo ""
echo "# ${WORKER_NAME}"
echo "[Peer]"
echo "PublicKey = ${PUB_KEY}"
echo "PresharedKey = ${PSK}"
echo "AllowedIPs = ${NEXT_IP}/32"
echo ""
echo "=== Client config saved to: wireguard/peers/${WORKER_NAME}.conf ==="
echo "=== Send it securely to the remote worker ==="
