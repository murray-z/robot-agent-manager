#!/usr/bin/env bash
# 生成自签证书（仅用于本地/内网 WSS 调试）
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)/certs"
mkdir -p "$DIR"

openssl req -x509 -newkey rsa:2048 -nodes -days 3650 \
  -keyout "$DIR/key.pem" \
  -out "$DIR/cert.pem" \
  -subj "/CN=localhost" \
  -addext "subjectAltName=DNS:localhost,DNS:robot-brain,IP:127.0.0.1"

echo "已生成证书："
echo "  $DIR/cert.pem"
echo "  $DIR/key.pem"
echo
echo "uvicorn 直连 TLS 示例："
echo "  uvicorn app.main:app --host 0.0.0.0 --port 8443 \\"
echo "    --ssl-keyfile $DIR/key.pem --ssl-certfile $DIR/cert.pem"
