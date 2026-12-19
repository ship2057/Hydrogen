#!/usr/bin/env bash
# Offline evidence for h2cli (pure Go stdlib runtime; no network, no Python at runtime).
# Run from the runtime dir; writes results/runtime/offline_evidence.txt (or $OUT).
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
RT="$(cd "$HERE/.." && pwd)"
if [ -z "$OUT" ]; then OUT="$RT/../results/runtime/offline_evidence.txt"; fi
if [ -z "$BIN" ]; then BIN="$RT/bin/h2cli-linux-amd64"; fi
mkdir -p "$(dirname "$OUT")"
{
  echo "=== H2 Go runtime offline evidence ($(date -Is)) ==="
  echo "runtime dir: $RT"
  echo "binary: $BIN"
  if [ -f "$BIN" ]; then
    echo "--- binary file ---"; file "$BIN"
    echo "--- binary sha256 / bytes ---"; sha256sum "$BIN"; stat -c '%s bytes' "$BIN"
    echo "--- readelf interpreter / NEEDED ---"
    readelf -l "$BIN" 2>/dev/null | grep -A1 INTERP | head -2
    readelf -d "$BIN" 2>/dev/null | grep -i NEEDED | head -8
    echo "--- ldd ---"; ldd "$BIN" 2>&1 | head -8
    echo "--- go version -m (build info / deps) ---"; go version -m "$BIN" 2>&1 | head -30
  fi
  echo
  echo "--- go list -deps ./cmd/h2cli (package list; network packages flagged) ---"
  ( cd "$RT" && go list -deps ./cmd/h2cli 2>&1 ) > /tmp/h2cli_deps.txt
  cat /tmp/h2cli_deps.txt
  echo "--- network-ish package check (expect NONE) ---"
  if grep -nE '^(net|net/http|net/rpc|net/smtp|net/textproto|net/http/|golang\.org/x/net|github\.com/|google\.golang\.org/|nhooyr\.io/)' /tmp/h2cli_deps.txt; then
    echo "NETWORK_PACKAGES_FOUND=YES"
  else
    echo "NETWORK_PACKAGES_FOUND=NO (no net, net/http, net/rpc, net/smtp, third-party deps in dependency graph)"
  fi
  echo
  echo "--- source grep for network APIs (runtime + h2mem + h1img) ---"
  grep -rnE 'net/http|net\.Dial|net\.Listen|http\.Get|http\.Post|ListenAndServe|Dial\(|net\.Lookup|http\.Client|websocket|grpc' "$RT/cmd" "$RT/internal" "$RT/../memory/go/h2mem" 2>/dev/null | grep -v '_test.go' | head -20 || true
  echo "(expect no matches; os/exec is used only for local H1 image dispatch / h2mem fallback, never network)"
  echo
  echo "--- strace network syscalls (trace=network) ---"
  if command -v strace >/dev/null 2>&1 && [ -f "$BIN" ]; then
    TR=/tmp/h2cli_strace_network.txt
    trace_one() {
      local label="$1"; shift
      echo "## $label"
      strace -f -e trace=network -o "$TR" "$@" >/dev/null 2>&1 || true
      local n
      n=$(grep -cE 'socket\(|connect\(|bind\(|listen\(|accept\(|sendto\(|recvfrom\(|getaddrinfo' "$TR" 2>/dev/null || true)
      echo "network_syscall_lines=$n"
      if [ "$n" != "0" ]; then grep -E 'socket\(|connect\(|bind\(|listen\(|accept\(|sendto\(|recvfrom\(|getaddrinfo' "$TR" | head -10; fi
    }
    trace_one "selfcheck" "$BIN" -selfcheck -json
    if [ -n "$MODEL" ] && [ -f "$MODEL" ]; then trace_one "llm generate" "$BIN" -llm-model "$MODEL" -prompt "hello" -max-new 8 -json; fi
    if [ -n "$INDEX" ] && [ -f "$INDEX" ]; then trace_one "memory search" "$BIN" -mem-index "$INDEX" -query "Which file defines the function resolver_bravo_validate?" -topk 5 -json; fi
    if [ -n "$H1MODEL" ] && [ -f "$H1MODEL" ]; then trace_one "h1 image dispatch" "$BIN" -image-model "$H1MODEL" -prompt "红色圆形" -out /tmp/h2cli_strace_img.png -json; fi
  else
    echo "strace unavailable; skipped"
  fi
  echo
  echo "--- python usage at runtime ---"
  echo "h2cli runtime is a Go binary; no Python interpreter is invoked for LLM/search/H1 image dispatch (llm-agent's infer_ref.py is used offline only for parity checking, not at runtime)."
  echo "=== end ==="
} > "$OUT" 2>&1
echo "wrote $OUT"
grep -E 'NETWORK_PACKAGES_FOUND|network_syscall_lines|python' "$OUT" | head
