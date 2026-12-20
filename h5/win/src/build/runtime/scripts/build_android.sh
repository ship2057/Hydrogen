#!/usr/bin/env bash
# Build Android PIE binaries for h2cli.
#   arm64-v8a:  CGO_ENABLED=0 GOOS=android GOARCH=arm64 -buildmode=pie (pure Go)
#   x86_64:     CGO_ENABLED=1 GOOS=android GOARCH=amd64 -buildmode=pie (Go android/amd64 needs external cgo linking)
# Run locally with NDK r26d; outputs to bin/.
#   ANDROID_NDK_HOME=/path/to/ndk ./scripts/build_android.sh
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
RT="$(cd "$HERE/.." && pwd)"
if [ -z "$ANDROID_NDK_HOME" ]; then ANDROID_NDK_HOME=/home/ship-2057/android-toolchain/ndk/android-ndk-r26d; fi
NDK="$ANDROID_NDK_HOME"
X86_CC="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/x86_64-linux-android26-clang"
[ -x "$X86_CC" ] || { echo "missing NDK clang: $X86_CC" >&2; exit 1; }
cd "$RT"
mkdir -p bin
echo "[1/2] arm64-v8a (CGO_ENABLED=0 GOOS=android GOARCH=arm64 -buildmode=pie)"
CGO_ENABLED=0 GOOS=android GOARCH=arm64 go build -buildmode=pie -trimpath -ldflags="-s -w" -o bin/h2cli-android-arm64 ./cmd/h2cli
echo "[2/2] x86_64 (CGO_ENABLED=1 GOOS=android GOARCH=amd64 -buildmode=pie, NDK clang)"
CGO_ENABLED=1 GOOS=android GOARCH=amd64 CC="$X86_CC" go build -buildmode=pie -trimpath -ldflags="-s -w" -o bin/h2cli-android-x86_64 ./cmd/h2cli
for f in bin/h2cli-android-arm64 bin/h2cli-android-x86_64; do
  file "$f"
  readelf -l "$f" | grep -A1 INTERP | head -2
  sha256sum "$f"; stat -c '%s bytes' "$f"
done
