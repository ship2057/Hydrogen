#!/usr/bin/env bash
# Offline evidence for H1 Go inference: dependency audit + strace network syscalls.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
OUT="$ROOT/results/offline"; mkdir -p "$OUT"
CLI="$ROOT/infer_go/bin/h1cli-linux-amd64"
MODEL="${1:-$ROOT/infer_go/models/h1_128.h1m}"
cd "$ROOT/infer_go"
echo "[offline] go list -deps ./cmd/h1cli | net/* matches:" | tee "$OUT/go_deps_net.txt"
if go list -deps ./cmd/h1cli | grep -E '^net(/|$)' ; then echo "FAIL: net import"; exit 1; else echo "NONE" | tee -a "$OUT/go_deps_net.txt"; fi
echo "[offline] go list -deps count: $(go list -deps ./cmd/h1cli | wc -l)" | tee -a "$OUT/go_deps_net.txt"
echo "[offline] file/ldd:" | tee "$OUT/binary_info.txt"
file "$CLI" | tee -a "$OUT/binary_info.txt"
ldd "$CLI" 2>&1 | tee -a "$OUT/binary_info.txt" || true
echo "[offline] strace generate (network syscalls):"
strace -f -e trace=network -o "$OUT/strace_generate.log" "$CLI" -model "$MODEL" -prompt "红色圆形在蓝色背景上" -out "$OUT/strace_gen.png" -json > "$OUT/strace_gen.json" 2> "$OUT/strace_gen.stderr" || true
echo "network syscall lines:" | tee "$OUT/strace_summary.txt"
if grep -E 'socket\(|connect\(|bind\(|listen\(|sendto\(|recvfrom\(' "$OUT/strace_generate.log" | grep -v 'AF_UNIX' ; then echo "FAIL: network syscall"; exit 1; else echo "NONE (no AF_INET/AF_INET6 socket/connect/bind/listen)" | tee -a "$OUT/strace_summary.txt"; fi
echo "lines=$(wc -l < "$OUT/strace_generate.log")" | tee -a "$OUT/strace_summary.txt"
echo "[offline] model path sha: $(sha256sum "$MODEL")" | tee -a "$OUT/strace_summary.txt"
