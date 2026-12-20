#!/usr/bin/env bash
# Reproducible build of the H5Win narrow-task Windows package.
# Requirements: Linux x86_64, bash, curl/wget (fetch_deps.sh), unzip, zip, JDK 17+ (for javac --release 8).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

H5_ROOT="${H5_ROOT:-$(cd "$ROOT/.." && pwd)}"
JAVAC="${JAVAC:-/home/ship-2057/android-toolchain/jdk17/bin/javac}"
JAR="${JAR:-$(dirname "$JAVAC")/jar}"
GO="$ROOT/tools/go/bin/go"
JRE_DIR="$ROOT/work/jre-liberica/jre8u502"
VERSION=1.0.0-win7
ZIP="dist/H5Win-${VERSION}-x64.zip"

[ -x "$GO" ] || { echo "missing Go 1.20.14; run scripts/fetch_deps.sh"; exit 1; }
[ -x "$JAVAC" ] || { echo "missing javac: $JAVAC (override JAVAC=...)"; exit 1; }
[ -x "$JRE_DIR/bin/java.exe" ] || { echo "missing Liberica JRE; run scripts/fetch_deps.sh"; exit 1; }
mkdir -p logs work src/build

echo "== tool versions =="
"$GO" version | tee logs/build_tool_versions.txt
"$JAVAC" -version 2>&1 | tee -a logs/build_tool_versions.txt
sha256sum dl/go1.20.14.linux-amd64.tar.gz dl/bellsoft-jre8u502+9-windows-amd64.zip | tee -a logs/build_tool_versions.txt

echo "== 1) h2cli.exe (Go 1.20.14, windows/amd64, CGO=0) =="
rm -rf src/build/runtime src/build/memory
mkdir -p src/build/memory/go
cp -a src/upstream/runtime src/build/runtime
cp -a src/upstream/h2mem src/build/memory/go/h2mem
# Only source change: lower go.mod from go 1.22 to go 1.20 (no 1.21+ APIs are used).
sed -i 's/^go 1\.22$/go 1.20/' src/build/runtime/go.mod src/build/memory/go/h2mem/go.mod
diff -ru src/upstream/runtime src/build/runtime > logs/source_diff_runtime.txt || true
diff -ru src/upstream/h2mem src/build/memory/go/h2mem > logs/source_diff_h2mem.txt || true
( cd src/build/runtime && GOTOOLCHAIN=local CGO_ENABLED=0 GOOS=windows GOARCH=amd64 GOAMD64=v1 "$GO" build -trimpath -ldflags='-s -w' -o "$ROOT/work/h2cli.exe" ./cmd/h2cli ) 2>&1 | tee logs/build_h2cli.log

echo "== 2) H5Win.exe launcher (Go 1.20.14, windows/amd64, CGO=0) =="
( cd src/launcher && GOTOOLCHAIN=local CGO_ENABLED=0 GOOS=windows GOARCH=amd64 GOAMD64=v1 "$GO" build -trimpath -ldflags='-s -w' -o "$ROOT/work/H5Win.exe" . ) 2>&1 | tee logs/build_launcher.log

echo "== 3) h5win.jar (Java 8 bytecode, --release 8) =="
rm -rf src/build/classes && mkdir -p src/build/classes
"$JAVAC" --release 8 -encoding UTF-8 -d src/build/classes src/h5win/org/hydrogen/h5/*.java 2>&1 | tee logs/build_java.log
printf 'Main-Class: org.hydrogen.h5.H5Win\r\n' > work/manifest.mf
"$JAR" cfm work/app/h5win.jar work/manifest.mf -C src/build/classes .

echo "== 4) assemble dist/H5Win =="
rm -rf dist/H5Win && mkdir -p dist/H5Win/app/models dist/H5Win/runtime/jre dist/H5Win/licenses
cp work/H5Win.exe dist/H5Win/
cp work/app/h5win.jar dist/H5Win/app/
cp "$H5_ROOT/android_v2/app/assets/models/h5_s_v2.bin" dist/H5Win/app/models/
cp "$H5_ROOT/android_v2/app/assets/models/h5_r_v2.bin" dist/H5Win/app/models/
cp "$H5_ROOT/android_v2/app/assets/models/h5_r_itos.txt" dist/H5Win/app/models/
cp "$H5_ROOT/o3/h5_o_v3_chat.h2m" dist/H5Win/app/models/h5_o.h2m
cp work/h2cli.exe dist/H5Win/runtime/h2cli.exe
cp -a "$JRE_DIR"/. dist/H5Win/runtime/jre/
cp "$JRE_DIR/LICENSE" "$JRE_DIR/ASSEMBLY_EXCEPTION" "$JRE_DIR/THIRD_PARTY_README" dist/H5Win/licenses/
cp "$JRE_DIR/release" dist/H5Win/licenses/liberica-release.txt
cp "$JRE_DIR/readme.txt" dist/H5Win/licenses/liberica-readme.txt
cp "$ROOT/licenses/Hydrogen-H2-AGPL-3.0.txt" dist/H5Win/licenses/ 2>/dev/null || cp "$ROOT/src/upstream/runtime/../LICENSE" dist/H5Win/licenses/Hydrogen-H2-AGPL-3.0.txt 2>/dev/null || true
cp run-h5win.bat dist/H5Win/
cp README.md dist/H5Win/README.md

echo "== 5) hashes =="
( cd dist/H5Win && find . -type f ! -name hashes.sha256 -print0 | sort -z | xargs -0 sha256sum > hashes.sha256 )
( cd dist && rm -f "$ZIP" && zip -qr "$(basename "$ZIP")" H5Win )
sha256sum "$ZIP" > "$ZIP.sha256"

echo "== 6) top-level hash manifest =="
{
  sha256sum README.md run-h5win.bat scripts/fetch_deps.sh scripts/build.sh scripts/test_wine.sh test/run_cases.py test/cases_narrow.json
  sha256sum dist/H5Win/H5Win.exe dist/H5Win/app/h5win.jar dist/H5Win/app/models/* dist/H5Win/runtime/h2cli.exe dist/H5Win/hashes.sha256
  sha256sum "$ZIP"
  sha256sum dl/go1.20.14.linux-amd64.tar.gz dl/bellsoft-jre8u502+9-windows-amd64.zip
  sha256sum work/H5Win.exe work/h2cli.exe work/app/h5win.jar
} > hashes.sha256

echo "== done =="
ls -la dist/H5Win dist
cat "dist/H5Win-${VERSION}-x64.zip.sha256"
