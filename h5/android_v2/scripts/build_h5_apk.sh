#!/usr/bin/env bash
# Build H5-Chat v2 Preview APK WITHOUT Gradle: aapt2 -> javac -> d8 -> zip -> zipalign -> apksigner.
# App: org.hydrogen.h5, label "H5-Chat narrow-preview", minSdk 26 / targetSdk 34, ZERO permissions (no INTERNET).
# Narrow on-device loop: H5-R v2 (pure Java) -> route gate -> H5-S v2 (pure Java) -> H5-O v3.2 (Go PIE libh2cli.so, [STATE] formatter only).
# Gate rejects / out-of-domain: state=abstain, H5-S and H5-O NOT run, local "don't know" text; no chat path, no code model.
# H5-M is host-side only: NO retrieval index is bundled; H3 RAG is NOT used as H5-M.
# Usage: ./scripts/build_h5_apk.sh [--model=PATH] [--s-bin=PATH] [--r-bin=PATH] [--itos=PATH] [--dist-dir=DIR]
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
APK_NAME="hydrogen-h5-chat-narrow-preview.apk"
MODEL=""; SBIN=""; RBIN=""; ITOS=""; DIST="$H5_DIR/apk_v2"
LOGS="$ANDROID_DIR/logs"
BUILD="$ANDROID_DIR/build/apk"
HOST_H2CLI="${HOST_H2CLI:-/home/ship-2057/项目-未知/Hydrogen/h3/infer/bin/h2cli-linux-amd64}"
for arg in "$@"; do
  case "$arg" in
    --model=*) MODEL="$(printf '%s' "$arg" | cut -d= -f2-)" ;;
    --s-bin=*) SBIN="$(printf '%s' "$arg" | cut -d= -f2-)" ;;
    --r-bin=*) RBIN="$(printf '%s' "$arg" | cut -d= -f2-)" ;;
    --itos=*) ITOS="$(printf '%s' "$arg" | cut -d= -f2-)" ;;
    --dist-dir=*) DIST="$(printf '%s' "$arg" | cut -d= -f2-)" ;;
    --apk-name=*) APK_NAME="$(printf '%s' "$arg" | cut -d= -f2-)" ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "unknown arg: $arg" >&2; exit 2 ;;
  esac
done
[ -n "$MODEL" ] || MODEL="$ANDROID_DIR/inputs/h5_o_v3.h2m"
[ -n "$SBIN" ] || SBIN="$ANDROID_DIR/inputs/h5_s_v2.bin"
[ -n "$RBIN" ] || RBIN="$ANDROID_DIR/inputs/h5_r_v2.bin"
[ -n "$ITOS" ] || ITOS="$ANDROID_DIR/inputs/h5_r_itos.txt"
export JAVA_HOME="$JDK"
export PATH="$JDK/bin:$BT:$SDK/platform-tools:$PATH"
log() { printf '[build_h5_apk_v2] %s\n' "$*"; }
die() { printf '[build_h5_apk_v2] ERROR: %s\n' "$*" >&2; exit 1; }
for f in "$JDK/bin/javac" "$JDK/bin/keytool" "$BT/aapt2" "$BT/aapt" "$BT/d8" "$BT/zipalign" "$BT/apksigner" "$PLATFORM"; do
  [ -e "$f" ] || die "missing toolchain file: $f"
done
mkdir -p "$BUILD" "$LOGS" "$DIST" "$APP/jniLibs/x86_64" "$APP/jniLibs/arm64-v8a" "$APP/assets/models" "$ANDROID_DIR/keys"

# --- inputs & guards (never ship H3-Lite / H4 weights or H3 RAG index as H5 components)
for f in "$MODEL" "$SBIN" "$RBIN" "$ITOS"; do [ -s "$f" ] || die "input missing: $f"; done
MODEL_SHA="$(sha256sum "$MODEL" | awk '{print $1}')"
SBIN_SHA="$(sha256sum "$SBIN" | awk '{print $1}')"
RBIN_SHA="$(sha256sum "$RBIN" | awk '{print $1}')"
ITOS_SHA="$(sha256sum "$ITOS" | awk '{print $1}')"
case "$MODEL_SHA" in
  d6ac18cffab1b085c58d64c019fabba2dcc0a3fb22fdc8a97cad467d3dd57a6a) die "refusing to package H3-Lite model as H5-O" ;;
esac
[ "$(head -c 4 "$MODEL")" = "H2M1" ] || die "H5-O model is not H2M1: $MODEL"
[ "$(head -c 4 "$SBIN")" = "H5S2" ] || die "H5-S bundle is not H5S2: $SBIN"
[ "$(head -c 4 "$RBIN")" = "H5R2" ] || die "H5-R bundle is not H5R2: $RBIN"
log "H5-O model: $MODEL ($(stat -c %s "$MODEL") B, sha256 $MODEL_SHA)"
log "H5-S bundle: $SBIN ($(stat -c %s "$SBIN") B, sha256 $SBIN_SHA)"
log "H5-R bundle: $RBIN ($(stat -c %s "$RBIN") B, sha256 $RBIN_SHA)"
log "H5-R itos: $ITOS ($(stat -c %s "$ITOS") B, sha256 $ITOS_SHA)"

# host pre-flight: runtime must load H5-O WITHOUT any memory index; H5-O is a pure [STATE] formatter
if [ -x "$HOST_H2CLI" ]; then
  log "host pre-flight selfcheck (h2cli runtime + H5-O model only, no memory index)"
  "$HOST_H2CLI" -selfcheck -llm-model "$MODEL" -json > "$LOGS/host_preflight_selfcheck.json" 2>&1 || die "host pre-flight failed; see $LOGS/host_preflight_selfcheck.json"
  python3 - "$LOGS/host_preflight_selfcheck.json" <<'PY'
import json, sys
p = sys.argv[1]
raw = open(p, encoding="utf-8").read()
j = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
print("[build_h5_apk_v2] preflight ok=%s checks=%s/%s model=%s params=%s" % (j.get("ok"), j.get("checks_passed"), j.get("checks_total"), (j.get("model") or {}).get("model_name"), (j.get("model") or {}).get("params")))
sys.exit(0 if j.get("ok") else 1)
PY
  log "host pre-flight H5-O [STATE] formatting sample"
  python3 - "$HOST_H2CLI" "$MODEL" <<'PY'
import json, subprocess, sys
h2, model = sys.argv[1], sys.argv[2]
st = '{"task":"count_char","text":"strawberry","target":"r","answer":3,"verified":true}'
prompt = "[STATE]" + st + "[/STATE]\n草莓里有几个字母 r？"
r = subprocess.run([h2, "-llm-model", model, "-no-mem-context", "-prompt", prompt, "-max-new", "128", "-threads", "4", "-json"], capture_output=True, text=True)
s = r.stdout; a = s.find("{"); b = s.rfind("}")
j = json.loads(s[a:b+1])
print("[build_h5_apk_v2] preflight H5-O text=%r finish=%s n=%s" % (j.get("text"), j.get("finish_reason"), j.get("n_generated")))
sys.exit(0 if (j.get("ok") and "3" in (j.get("text") or "")) else 1)
PY
fi

# debug key
if [ ! -f "$KS" ]; then
  log "generating H5 debug keystore"
  "$JDK/bin/keytool" -genkeypair -keystore "$KS" -storepass android -keypass android -alias h5debugkey \
    -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Hydrogen H5 Debug, OU=Hydrogen, O=Hydrogen, C=CN" >/dev/null 2>&1
fi

# native libs: H3 end-side Go runtime (unmodified), both ABIs; executes only H5-O
for f in "$APP/jniLibs/x86_64/libh2cli.so" "$APP/jniLibs/arm64-v8a/libh2cli.so"; do
  [ -s "$f" ] || die "missing runtime $f"
  chmod +x "$f"
  readelf -l "$f" 2>/dev/null | grep -q '/system/bin/linker64' || die "$f is not an Android PIE"
  if readelf -d "$f" 2>/dev/null | grep -qE 'ld-linux|libc\.so\.6'; then die "$f links glibc"; fi
done

# assets: H5-O + H5-R + H5-S + H5-R itos only (no H5-M/RAG index, no H3-Lite, no H1, no H4)
rm -rf "$APP/assets"
mkdir -p "$APP/assets/models"
cp -f "$MODEL" "$APP/assets/models/h5_o.h2m"
cp -f "$SBIN" "$APP/assets/models/h5_s_v2.bin"
cp -f "$RBIN" "$APP/assets/models/h5_r_v2.bin"
cp -f "$ITOS" "$APP/assets/models/h5_r_itos.txt"
log "assets:"; ls -l "$APP/assets/models"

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
  echo "h5_s bundle:"; sha256sum "$SBIN"; stat -c '%s bytes' "$SBIN"
  echo "h5_r bundle:"; sha256sum "$RBIN"; stat -c '%s bytes' "$RBIN"
  echo "h5_r itos:"; sha256sum "$ITOS"; stat -c '%s bytes' "$ITOS"
  echo "runtime libs:"; sha256sum "$APP/jniLibs/x86_64/libh2cli.so" "$APP/jniLibs/arm64-v8a/libh2cli.so"
  echo "app sources:"; sha256sum "$APP/AndroidManifest.xml" "$APP/res/values/strings.xml" "$APP/src/org/hydrogen/h5/"*.java "$0"
  echo "apk:"; sha256sum "$APK_OUT"; stat -c '%s bytes' "$APK_OUT"
} > "$LOGS/source_hashes.txt"
FAIL=0
chk() { if eval "$2"; then printf 'PASS  %s\n' "$1"; else printf 'FAIL  %s\n' "$1"; FAIL=1; fi; }
chk "package org.hydrogen.h5" "grep -q 'package: name=.org.hydrogen.h5.' '$LOGS/aapt_badging.txt'"
chk "versionName 0.5-narrow-preview" "grep -q 'versionName=.0.5-narrow-preview.' '$LOGS/aapt_badging.txt'"
chk "minSdk 26 / targetSdk 34" "grep -q 'sdkVersion:.26' '$LOGS/aapt_badging.txt' && grep -q 'targetSdkVersion:.34' '$LOGS/aapt_badging.txt'"
chk "label H5-Chat narrow-preview" "grep -q 'application-label:.H5-Chat narrow-preview' '$LOGS/aapt_badging.txt'"
chk "zero permissions" "! grep -q 'uses-permission' '$LOGS/aapt_permissions.txt'"
chk "no INTERNET in manifest" "! grep -q 'android.permission.INTERNET' '$LOGS/manifest_xmltree.txt'"
chk "no uses-permission in manifest" "! grep -q 'uses-permission' '$LOGS/manifest_xmltree.txt'"
chk "extractNativeLibs=true" "grep -q 'extractNativeLibs' '$LOGS/manifest_xmltree.txt'"
for x in lib/x86_64/libh2cli.so lib/arm64-v8a/libh2cli.so assets/models/h5_o.h2m assets/models/h5_s_v2.bin assets/models/h5_r_v2.bin assets/models/h5_r_itos.txt classes.dex; do
  chk "APK contains $x" "grep -q '$x' '$LOGS/apk_contents.txt'"
done
chk "no H3 RAG/H5-M index in APK" "! grep -qi 'h2mi\|rag_raw\|h5m_baseline' '$LOGS/apk_contents.txt'"
chk "no H3-Lite model in APK" "! grep -qi 'tinyllm\|h3_lite\|h3-lite\|hotfix\|h1_128' '$LOGS/apk_contents.txt'"
chk "no image engine in APK" "! grep -q 'libh1cli' '$LOGS/apk_contents.txt'"
chk 'UI source has no chat state' "! grep -q 'task.*chat' '$APP/src/org/hydrogen/h5/MainActivity.java'"
chk 'UI source has no state_drop ablation / adapter' "! grep -q 'state_drop' '$APP/src/org/hydrogen/h5/MainActivity.java' && ! grep -q 'H5O_QUESTION_ADAPTER' '$APP/src/org/hydrogen/h5/MainActivity.java'"
chk 'UI source has local unknown safe text' "grep -q 'LOCAL_UNKNOWN' '$APP/src/org/hydrogen/h5/MainActivity.java' && grep -q '我不知道' '$APP/src/org/hydrogen/h5/MainActivity.java'"
chk "apksigner verify" "grep -q 'Verifies' '$LOGS/apksigner_verify.txt'"
chk "zipalign ok" "grep -q 'Verification succesful' '$LOGS/zipalign_verify.txt'"
chk "UI source has no network APIs" "! grep -nE '^import (java\.net|javax\.net|okhttp)|HttpURLConnection|new Socket|openConnection' '$APP/src/org/hydrogen/h5/MainActivity.java'"
python3 - "$APK_OUT" "$MODEL" "$SBIN" "$RBIN" "$ITOS" "$APP" <<'PY'
import hashlib, sys, zipfile
apk, model, sbin, rbin, itos, app = sys.argv[1:7]
z = zipfile.ZipFile(apk)
pairs = [("assets/models/h5_o.h2m", model), ("assets/models/h5_s_v2.bin", sbin), ("assets/models/h5_r_v2.bin", rbin), ("assets/models/h5_r_itos.txt", itos),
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
