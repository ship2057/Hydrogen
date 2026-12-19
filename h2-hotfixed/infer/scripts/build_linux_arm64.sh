#!/usr/bin/env bash
# Build static Linux arm64 (aarch64) h2cli for Orange Pi AIPro (CGO_ENABLED=0).
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
RT="$(cd "$HERE/.." && pwd)"
cd "$RT"
mkdir -p bin
CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -trimpath -ldflags="-s -w" -o bin/h2cli-linux-arm64 ./cmd/h2cli
file bin/h2cli-linux-arm64
sha256sum bin/h2cli-linux-arm64; stat -c '%s bytes' bin/h2cli-linux-arm64
