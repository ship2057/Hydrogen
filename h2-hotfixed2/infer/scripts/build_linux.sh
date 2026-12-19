#!/usr/bin/env bash
# Build static Linux x86_64 h2cli (pure Go stdlib; CGO_ENABLED=0).
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
RT="$(cd "$HERE/.." && pwd)"
cd "$RT"
mkdir -p bin
CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o bin/h2cli-linux-amd64 ./cmd/h2cli
CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -trimpath -ldflags="-s -w" -o bin/h2cli-linux-arm64 ./cmd/h2cli
for f in bin/h2cli-linux-amd64 bin/h2cli-linux-arm64; do sha256sum "$f"; stat -c '%s bytes' "$f"; done
