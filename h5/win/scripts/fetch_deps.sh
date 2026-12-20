#!/usr/bin/env bash
# Fetch the two pinned external toolchains for the H5Win build.
#   - Go 1.20.14 (last Go release supporting Windows 7 SP1)
#   - BellSoft Liberica JRE 8u502+9 for Windows amd64 (vendor lists Windows 7 SP1+)
# Sources are snapshotted in src/upstream (h2 runtime + h2mem from 192.168.2.204).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p dl tools work

GO_TGZ=dl/go1.20.14.linux-amd64.tar.gz
GO_URL=https://go.dev/dl/go1.20.14.linux-amd64.tar.gz
GO_SHA256=ff445e48af27f93f66bd949ae060d97991c83e11289009d311f25426258f9c44
JRE_ZIP=dl/bellsoft-jre8u502+9-windows-amd64.zip
JRE_URL='https://download.bell-sw.com/java/8u502+9/bellsoft-jre8u502+9-windows-amd64.zip'
JRE_SHA256=a45a7c614cc5ad8f173c8f0a373c070385161ebc99708fc550d94bdd5583d48b
JRE_SHA1=07e6bb32864c1559062396c9a1d0227422ff8a24

fetch() { # url dest sha256
  local url="$1" dest="$2" want="$3"
  if [ ! -f "$dest" ] || ! echo "$want  $dest" | sha256sum -c - >/dev/null 2>&1; then
    echo "[fetch] $url -> $dest"
    curl -fSL --retry 3 -o "$dest.part" "$url"
    mv "$dest.part" "$dest"
  fi
  echo "$want  $dest" | sha256sum -c -
}

fetch "$GO_URL" "$GO_TGZ" "$GO_SHA256"
fetch "$JRE_URL" "$JRE_ZIP" "$JRE_SHA256"
echo "$JRE_SHA1  $JRE_ZIP" | sha1sum -c -

if [ ! -x tools/go/bin/go ]; then
  rm -rf tools/go && tar -C tools -xzf "$GO_TGZ"
fi
tools/go/bin/go version

if [ ! -x work/jre-liberica/jre8u502/bin/java.exe ]; then
  rm -rf work/jre-liberica && mkdir -p work/jre-liberica
  unzip -q -o "$JRE_ZIP" -d work/jre-liberica
fi
work/jre-liberica/jre8u502/bin/java.exe -version 2>/dev/null || true

if [ ! -f src/upstream/runtime/cmd/h2cli/main.go ] && [ -r /tmp/kh204 ]; then
  echo "[fetch] runtime source snapshot from ship@192.168.2.204 (optional; src/upstream is normally committed)"
  mkdir -p src/upstream
  rsync -a ship@192.168.2.204:/ship-ai/Hydrogen/h2/runtime/ src/upstream/runtime/
  rsync -a ship@192.168.2.204:/ship-ai/Hydrogen/h2/memory/go/h2mem/ src/upstream/h2mem/
fi
echo '[fetch] done'
