#!/usr/bin/env bash
# Build Hydrogen H5 Chat (Preview) APK WITHOUT Gradle: aapt2 -> javac -> d8 -> zip -> zipalign -> apksigner.
# App: org.hydrogen.h5, label "Hydrogen H5 Chat", minSdk 26 / targetSdk 34, ZERO permissions (no INTERNET).
# Runtime: bundled Go PIE libh2cli.so (H3 end-side runtime, unmodified) executes the NEW H5-O model h5_o.h2m.
# Retrieval: H3 RAG/BM25 index bundled as "H5-M baseline = H3 RAG/BM25 index (not new H5-M)".
# No H3-Lite / H4 weights are bundled. Usage: ./scripts/build_h5_apk.sh [--model=PATH] [--index=PATH] [--dist-dir=DIR]
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ANDROID_DIR="$(cd "$HERE/.." && pwd)"
H5_DIR="$(cd "$ANDROID_DIR/.." && pwd)"
TOOLCHAIN=/home/ship-2057/android-toolchain
if [ -n "$ANDROID_TOOLCHAIN" ]; then TOOLCHAIN="$ANDROID_TOOLCHAIN"; fi
if [ -n "$ANDROID_SDK_ROOT" ]; then SDK="$ANDROID_SDK_ROOT"; elif [ -n "$ANDROID_HOME" ]; then SDK="$ANDROID_HOME"; else SDK="$TOOLCHAIN/sdk"; fi
if [ -n "$JAVA_HOME" ]; then JDK="$JAVA_HOME"; else JDK="$TOOLCHAIN/jdk17"; fi
BT="$SDK/build-tools/34.0.0"
PLATFORM="$SDK/platforms/android-34/android.jar"
APP="$ANDROID_DIR/app"
KS="$ANDROID_DIR/keys/h5debug.keystore"
APK_NAME="hydrogen-h5-chat-preview.apk"
MODEL=""; INDEX=""; DIST="$H5_DIR/apk"
LOGS="$ANDROID_DIR/logs"
BUILD="$ANDROID_DIR/build/apk"
HOST_H2CLI="${HOST_H2CLI:-/home/ship-2057/项目-未知/Hydrogen/h3/infer/bin/h2cli-linux-amd64}"
for arg in "$@"; do
  case "$arg" in
    --model=*) MODEL="$(printf '%s' "$arg" | cut -d= -f2-)" ;;
    --index=*) INDEX="$(printf '%s' "$arg" | cut -d= -f2-)" ;;
    --dist-dir=*) DIST="$(printf '%s' "$arg" | cut -d= -f2-)" ;;
    --apk-name=*) APK_NAME="$(printf '%s' "$arg" | cut -d= -f2-)" ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    *) echo "unknown arg: $arg" >&2; exit 2 ;;
  esac
done
if [ -z "$MODEL" ]; then MODEL="$H5_DIR/o/h5_o.h2m"; fi
if [ -z "$INDEX" ]; then INDEX="$ANDROID_DIR/inputs/h5m_baseline_h3_rag.h2mi"; fi
export JAVA_HOME="$JDK"
export PATH="$JDK/bin:$BT:$SDK/platform-tools:$PATH"
log() { printf '[build_h5_apk] %s\n' "$*"; }
die() { printf '[build_h5_apk] ERROR: %s\n' "$*" >&2; exit 1; }
for f in "$JDK/bin/javac" "$JDK/bin/keytool" "$BT/aapt2" "$BT/aapt" "$BT/d8" "$BT/zipalign" "$BT/apksigner" "$PLATFORM"; do
  [ -e "$f" ] || die "missing toolchain file: $f"
done
mkdir -p "$BUILD" "$LOGS" "$DIST" "$APP/jniLibs/x86_64" "$APP/jniLibs/arm64-v8a" "$APP/assets/models" "$APP/assets/memory" "$ANDROID_DIR/keys"

# --- inputs & model guards (never ship H3-Lite / H4 weights as H5)
[ -s "$MODEL" ] || die "H5-O model not found: $MODEL (waiting for h5-output h5_o.h2m)"
[ -s "$INDEX" ] || die "index not found: $INDEX"
MODEL_SHA="$(sha256sum "$MODEL" | awk '{print $1}')"
INDEX_SHA="$(sha256sum "$INDEX" | awk '{print $1}')"
case "$MODEL_SHA" in
  d6ac18cffab1b085c58d64c019fabba2dcc0a3fb22fdc8a97cad467d3dd57a6a) die "refusing to package H3-Lite model as H5-O" ;;
esac
[ "$(head -c 4 "$MODEL")" = "H2M1" ] || die "H5-O model is not H2M1: $MODEL"
case "$(basename "$MODEL")" in *h3*|*hotfix*|*tinyllm*) die "refusing model with H3/H4-ish filename: $MODEL" ;; esac
log "H5-O model: $MODEL ($(stat -c %s "$MODEL") bytes, sha256 $MODEL_SHA)"
log "H5-M baseline index: $INDEX ($(stat -c %s "$INDEX") bytes, sha256 $INDEX_SHA)"

# host pre-flight: runtime must load the H5-O model + baseline index
if [ -x "$HOST_H2CLI" ]; then
  log "host pre-flight selfcheck (H3 h2cli runtime + H5-O model + baseline index)"
  "$HOST_H2CLI" -selfcheck -llm-model "$MODEL" -mem-index "$INDEX" -json > "$LOGS/host_preflight_selfcheck.json" 2>&1 || die "host pre-flight failed; see $LOGS/host_preflight_selfcheck.json"
  python3 - "$LOGS/host_preflight_selfcheck.json" <<'PY'
import json, sys
p = sys.argv[1]
raw = open(p, encoding="utf-8").read()
j = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
print("[build_h5_apk] preflight ok=%s checks=%s/%s model=%s params=%s" % (j.get("ok"), j.get("checks_passed"), j.get("checks_total"), (j.get("model") or {}).get("model_name"), (j.get("model") or {}).get("params")))
sys.exit(0 if j.get("ok") else 1)
PY
fi

# debug key (new H5 key; not for release)
if [ ! -f "$KS" ]; then
  log "generating H5 debug keystore"
  "$JDK/bin/keytool" -genkeypair -keystore "$KS" -storepass android -keypass android -alias h5debugkey \
    -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Hydrogen H5 Debug, OU=Hydrogen, O=Hydrogen, C=CN" >/dev/null 2>&1
fi

# native libs: H3 end-side Go runtime (unmodified), both ABIs
for f in "$APP/jniLibs/x86_64/libh2cli.so" "$APP/jniLibs/arm64-v8a/libh2cli.so"; do
  [ -s "$f" ] || die "missing runtime $f"
  chmod +x "$f"
  readelf -l "$f" 2>/dev/null | grep -q '/system/bin/linker64' || die "$f is not an Android PIE"
  if readelf -d "$f" 2>/dev/null | grep -qE 'ld-linux|libc\.so\.6'; then die "$f links glibc"; fi
done

# assets: ONLY the H5-O model + H5-M baseline index (no H3-Lite, no H1, no H4)
rm -f "$APP/assets/models"/* "$APP/assets/memory"/*
cp -f "$MODEL" "$APP/assets/models/h5_o.h2m"
cp -f "$INDEX" "$APP/assets/memory/h5m_baseline_h3_rag.h2mi"
log "assets:"; ls -l "$APP/assets/models" "$APP/assets/memory" | grep -E 'h2m|h2mi' || true

# resources + assets
rm -rf "$BUILD/gen" "$BUILD/classes" "$BUILD/dex" "$BUILD/apkroot"
mkdir -p "$BUILD/gen" "$BUILD/classes" "$BUILD/dex" "$BUILD/apkroot/lib/x86_64" "$BUILD/apkroot/lib/arm64-v8a"
log "aapt2 compile res"
"$BT/aapt2" compile --dir "$APP/res" -o "$BUILD/res.zip"
log "aapt2 link"
"$BT/aapt2" link -o "$BUILD/base.apk" -I "$PLATFORM" --manifest "$APP/AndroidManifest.xml" -A "$APP/assets" \
  --java "$BUILD/gen" --min-sdk-version 26 --target-sdk-version 34 "$BUILD/res.zip"
log "javac"
"$JDK/bin/javac" -encoding UTF-8 -source 8 -target 8 -Xlint:-options -nowarn -bootclasspath "$PLATFORM" -classpath "$PLATFORM" \
  -d "$BUILD/classes" "$BUILD/gen/org/hydrogen/h5/R.java" $(find "$APP/src" -name '*.java' | sort)
log "d8"
"$BT/d8" --release --lib "$PLATFORM" --min-api 26 --output "$BUILD/dex" $(find "$BUILD/classes" -name '*.class' | sort)
[ -f "$BUILD/dex/classes.dex" ] || die "d8 produced no classes.dex"
log "package"
cp -f "$BUILD/base.apk" "$BUILD/unsigned.apk"
cp -f "$APP/jniLibs/x86_64/libh2cli.so" "$BUILD/apkroot/lib/x86_64/libh2cli.so"
cp -f "$APP/jniLibs/arm64-v8a/libh2cli.so" "$BUILD/apkroot/lib/arm64-v8a/libh2cli.so"
( cd "$BUILD/apkroot" && zip -q -0 -r "$BUILD/unsigned.apk" lib )
( cd "$BUILD/dex" && zip -q -j "$BUILD/unsigned.apk" classes.dex )
log "zipalign"
"$BT/zipalign" -p -f 4 "$BUILD/unsigned.apk" "$BUILD/aligned.apk"
"$BT/zipalign" -c -v 4 "$BUILD/aligned.apk" > "$LOGS/zipalign_verify.txt" 2>&1
APK_OUT="$DIST/$APK_NAME"
log "apksigner"
"$BT/apksigner" sign --ks "$KS" --ks-pass pass:android --key-pass pass:android --ks-key-alias h5debugkey --min-sdk-version 26 --out "$APK_OUT" "$BUILD/aligned.apk"
"$BT/apksigner" verify --verbose --print-certs "$APK_OUT" > "$LOGS/apksigner_verify.txt" 2>&1
"$BT/aapt" dump badging "$APK_OUT" > "$LOGS/aapt_badging.txt" 2>&1
"$BT/aapt" dump permissions "$APK_OUT" > "$LOGS/aapt_permissions.txt" 2>&1
"$BT/aapt" dump xmltree "$APK_OUT" AndroidManifest.xml > "$LOGS/manifest_xmltree.txt" 2>&1
unzip -l "$APK_OUT" > "$LOGS/apk_contents.txt"
{
  echo "=== host $(date -Is) ==="
  echo "h5_o model:"; sha256sum "$MODEL"; stat -c '%s bytes' "$MODEL"
  echo "h5m baseline index:"; sha256sum "$INDEX"; stat -c '%s bytes' "$INDEX"
  echo "runtime libs:"; sha256sum "$APP/jniLibs/x86_64/libh2cli.so" "$APP/jniLibs/arm64-v8a/libh2cli.so"
  echo "app sources:"; sha256sum "$APP/AndroidManifest.xml" "$APP/res/values/strings.xml" "$APP/src/org/hydrogen/h5/MainActivity.java" "$0"
  echo "apk:"; sha256sum "$APK_OUT"; stat -c '%s bytes' "$APK_OUT"
} > "$LOGS/source_hashes.txt"
FAIL=0
chk() { if eval "$2"; then printf 'PASS  %s\n' "$1"; else printf 'FAIL  %s\n' "$1"; FAIL=1; fi; }
chk "package org.hydrogen.h5" "grep -q 'package: name=.org.hydrogen.h5.' '$LOGS/aapt_badging.txt'"
chk "versionName 0.3-preview-h5o" "grep -q 'versionName=.0.3-preview-h5o.' '$LOGS/aapt_badging.txt'"
chk "minSdk 26 / targetSdk 34" "grep -q 'sdkVersion:.26' '$LOGS/aapt_badging.txt' && grep -q 'targetSdkVersion:.34' '$LOGS/aapt_badging.txt'"
chk "label Hydrogen H5 Chat" "grep -q 'application-label:.Hydrogen H5 Chat' '$LOGS/aapt_badging.txt'"
chk "zero permissions" "! grep -q 'uses-permission' '$LOGS/aapt_permissions.txt'"
chk "no INTERNET in manifest" "! grep -q 'android.permission.INTERNET' '$LOGS/manifest_xmltree.txt'"
chk "no uses-permission in manifest" "! grep -q 'uses-permission' '$LOGS/manifest_xmltree.txt'"
chk "extractNativeLibs=true" "grep -q 'extractNativeLibs' '$LOGS/manifest_xmltree.txt'"
for x in lib/x86_64/libh2cli.so lib/arm64-v8a/libh2cli.so assets/models/h5_o.h2m assets/memory/h5m_baseline_h3_rag.h2mi classes.dex; do
  chk "APK contains $x" "grep -q '$x' '$LOGS/apk_contents.txt'"
done
chk "no H3-Lite model in APK" "! grep -qi 'tinyllm\|h3_lite\|h3-lite\|hotfix\|h1_128' '$LOGS/apk_contents.txt'"
chk "no image engine in APK" "! grep -q 'libh1cli' '$LOGS/apk_contents.txt'"
chk "apksigner verify" "grep -q 'Verifies' '$LOGS/apksigner_verify.txt'"
chk "zipalign ok" "grep -q 'Verification succesful' '$LOGS/zipalign_verify.txt'"
chk "UI source has no network APIs" "! grep -nE '^import (java\.net|javax\.net|okhttp)|HttpURLConnection|new Socket|openConnection' '$APP/src/org/hydrogen/h5/MainActivity.java'"
python3 - "$APK_OUT" "$MODEL" "$INDEX" "$APP" <<'PY'
import hashlib, sys, zipfile
apk, model, index, app = sys.argv[1:5]
z = zipfile.ZipFile(apk)
pairs = [("assets/models/h5_o.h2m", model), ("assets/memory/h5m_baseline_h3_rag.h2mi", index),
         ("lib/x86_64/libh2cli.so", app + "/jniLibs/x86_64/libh2cli.so"), ("lib/arm64-v8a/libh2cli.so", app + "/jniLibs/arm64-v8a/libh2cli.so")]
ok = True
for arc, fn in pairs:
    a = hashlib.sha256(z.read(arc)).hexdigest()
    b = hashlib.sha256(open(fn, "rb").read()).hexdigest()
    good = a == b
    ok = ok and good
    print("%s %s %s" % ("PASS" if good else "FAIL", arc, a[:16]))
print("ALL_APK_ENTRIES_MATCH_INPUTS=%s" % ok)
sys.exit(0 if ok else 1)
PY
[ $? -eq 0 ] || FAIL=1
echo "APK: $APK_OUT ($(stat -c %s "$APK_OUT") bytes, sha256 $(sha256sum "$APK_OUT" | awk '{print $1}'))"
if [ "$FAIL" != "0" ]; then echo "BUILD_CHECKS_FAILED"; exit 1; fi
echo "BUILD_CHECKS_PASSED"
