#!/usr/bin/env bash
# Build H1 inference binaries: Linux amd64 (static), Android arm64 (CGO=0 PIE), Android x86_64 (NDK cgo PIE).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"
mkdir -p bin
echo "[build] linux amd64"
CGO_ENABLED=0 go build -trimpath -ldflags='-s -w' -o bin/h1cli-linux-amd64 ./cmd/h1cli
echo "[build] android arm64 (CGO_ENABLED=0 PIE)"
CGO_ENABLED=0 GOOS=android GOARCH=arm64 go build -buildmode=pie -trimpath -ldflags='-s -w' -o bin/h1cli-android-arm64 ./cmd/h1cli
NDK="${ANDROID_NDK_HOME:-/home/ship-2057/android-toolchain/ndk/android-ndk-r26d}"
CC="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/x86_64-linux-android26-clang"
if [ -x "$CC" ]; then
  echo "[build] android x86_64 (NDK cgo PIE)"
  CGO_ENABLED=1 GOOS=android GOARCH=amd64 CC="$CC" go build -buildmode=pie -trimpath -ldflags='-s -w' -o bin/h1cli-android-x86_64 ./cmd/h1cli
else
  echo "[build] WARN: NDK clang not found at $CC; skipping android x86_64" >&2
fi
echo "[build] dependency audit (net/* should be empty):"
if go list -deps ./cmd/h1cli | grep -E '^net(/|$)' ; then echo "ERROR: net import found" >&2; exit 1; else echo "  no net/* imports"; fi
ls -l bin/
