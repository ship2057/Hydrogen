#!/usr/bin/env bash
# Build Hydrogen H2 Hotfix3 APK WITHOUT Gradle: aapt2 -> javac -> d8 -> zip -> zipalign -> apksigner.
# App: org.hydrogen.h2.hotfix3, label "Hydrogen H2 Hotfix3", minSdk 26 / targetSdk 34, ZERO permissions (no INTERNET),
# debug signing (fresh H2 debug key). Native libs are Go PIE executables named libh2cli.so / libh1cli.so
# (extracted to nativeLibraryDir and executed by MainActivity); assets embed tinyllm_hotfix3_balanced.h2m,
# h1_128.h1m and memory index h2_hotfixed3_rag_raw.h2mi.
# Usage: ./scripts/build_h2_apk.sh [--inputs=DIR] [--dist-dir=DIR] [--logs-dir=DIR]
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ANDROID_DIR="$(cd "$HERE/.." && pwd)"
TOOLCHAIN=/home/ship-2057/android-toolchain
if [ -n "$ANDROID_TOOLCHAIN" ]; then TOOLCHAIN="$ANDROID_TOOLCHAIN"; fi
if [ -n "$ANDROID_SDK_ROOT" ]; then SDK="$ANDROID_SDK_ROOT"; elif [ -n "$ANDROID_HOME" ]; then SDK="$ANDROID_HOME"; else SDK="$TOOLCHAIN/sdk"; fi
if [ -n "$JAVA_HOME" ]; then JDK="$JAVA_HOME"; else JDK="$TOOLCHAIN/jdk17"; fi
BT="$SDK/build-tools/34.0.0"
PLATFORM="$SDK/platforms/android-34/android.jar"
APP="$ANDROID_DIR/app"
KS="$ANDROID_DIR/keys/h2hotfix3debug.keystore"
APK_NAME="hydrogen-h2-hotfix3-debug.apk"
INPUTS=""
DIST="$ANDROID_DIR/dist"
LOGS="$ANDROID_DIR/logs"
BUILD="$ANDROID_DIR/build/apk"
for arg in "$@"; do
  case "$arg" in
    --inputs=*) INPUTS="$(printf '%s' "$arg" | cut -d= -f2-)" ;;
    --dist-dir=*) DIST="$(printf '%s' "$arg" | cut -d= -f2-)" ;;
    --logs-dir=*) LOGS="$(printf '%s' "$arg" | cut -d= -f2-)" ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown arg: $arg" >&2; exit 2 ;;
  esac
done
if [ -z "$INPUTS" ]; then INPUTS="$ANDROID_DIR/inputs"; fi
export JAVA_HOME="$JDK"
export PATH="$JDK/bin:$BT:$SDK/platform-tools:$PATH"
log() { printf '[build_h2_apk] %s\n' "$*"; }
die() { printf '[build_h2_apk] ERROR: %s\n' "$*" >&2; exit 1; }
for f in "$JDK/bin/javac" "$JDK/bin/keytool" "$BT/aapt2" "$BT/aapt" "$BT/d8" "$BT/zipalign" "$BT/apksigner" "$PLATFORM"; do
  [ -e "$f" ] || die "missing toolchain file: $f"
done
mkdir -p "$BUILD" "$LOGS" "$DIST" "$APP/jniLibs/x86_64" "$APP/jniLibs/arm64-v8a" "$APP/assets/models" "$APP/assets/memory" "$ANDROID_DIR/keys"

# debug key (fresh H2 key; not for release)
if [ ! -f "$KS" ]; then
  log "generating H2 debug keystore"
  "$JDK/bin/keytool" -genkeypair -keystore "$KS" -storepass android -keypass android -alias h2hotfix3debugkey \
    -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Hydrogen H2 Hotfix3 Hotfix Debug, OU=Hydrogen, O=Hydrogen, C=CN" >/dev/null 2>&1
fi

# inputs
for f in h2cli-android-x86_64 h2cli-android-arm64 h1cli-android-x86_64 h1cli-android-arm64 tinyllm_hotfix3_balanced.h2m h1_128.h1m h2_hotfixed3_rag_raw.h2mi; do
  [ -s "$INPUTS/$f" ] || die "missing input $INPUTS/$f"
done
cp -f "$INPUTS/h2cli-android-x86_64" "$APP/jniLibs/x86_64/libh2cli.so"
cp -f "$INPUTS/h2cli-android-arm64" "$APP/jniLibs/arm64-v8a/libh2cli.so"
cp -f "$INPUTS/h1cli-android-x86_64" "$APP/jniLibs/x86_64/libh1cli.so"
cp -f "$INPUTS/h1cli-android-arm64" "$APP/jniLibs/arm64-v8a/libh1cli.so"
rm -f "$APP/assets/models"/* "$APP/assets/memory"/*
cp -f "$INPUTS/tinyllm_hotfix3_balanced.h2m" "$APP/assets/models/tinyllm_hotfix3_balanced.h2m"
cp -f "$INPUTS/h1_128.h1m" "$APP/assets/models/h1_128.h1m"
cp -f "$INPUTS/h2_hotfixed3_rag_raw.h2mi" "$APP/assets/memory/h2_hotfixed3_rag_raw.h2mi"
for f in "$APP/jniLibs/x86_64/libh2cli.so" "$APP/jniLibs/x86_64/libh1cli.so" "$APP/jniLibs/arm64-v8a/libh2cli.so" "$APP/jniLibs/arm64-v8a/libh1cli.so"; do
  readelf -l "$f" 2>/dev/null | grep -q '/system/bin/linker64' || die "$f is not an Android PIE"
  if readelf -d "$f" 2>/dev/null | grep -qE 'ld-linux|libc\.so\.6'; then die "$f links glibc"; fi
done
log "native libs:"; ls -l "$APP/jniLibs/x86_64" "$APP/jniLibs/arm64-v8a" | grep -E 'lib|总计|total' || true
log "assets:"; ls -l "$APP/assets/models" "$APP/assets/memory" | grep -E 'h2m|h1m|h2mi|总计|total' || true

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
  -d "$BUILD/classes" "$BUILD/gen/org/hydrogen/h2/hotfix3/R.java" $(find "$APP/src" -name '*.java' | sort)
log "d8"
"$BT/d8" --release --lib "$PLATFORM" --min-api 26 --output "$BUILD/dex" $(find "$BUILD/classes" -name '*.class' | sort)
[ -f "$BUILD/dex/classes.dex" ] || die "d8 produced no classes.dex"
log "package"
cp -f "$BUILD/base.apk" "$BUILD/unsigned.apk"
cp -f "$APP/jniLibs/x86_64/libh2cli.so" "$BUILD/apkroot/lib/x86_64/libh2cli.so"
cp -f "$APP/jniLibs/x86_64/libh1cli.so" "$BUILD/apkroot/lib/x86_64/libh1cli.so"
cp -f "$APP/jniLibs/arm64-v8a/libh2cli.so" "$BUILD/apkroot/lib/arm64-v8a/libh2cli.so"
cp -f "$APP/jniLibs/arm64-v8a/libh1cli.so" "$BUILD/apkroot/lib/arm64-v8a/libh1cli.so"
( cd "$BUILD/apkroot" && zip -q -0 -r "$BUILD/unsigned.apk" lib )
( cd "$BUILD/dex" && zip -q -j "$BUILD/unsigned.apk" classes.dex )
log "zipalign"
"$BT/zipalign" -p -f 4 "$BUILD/unsigned.apk" "$BUILD/aligned.apk"
"$BT/zipalign" -c -v 4 "$BUILD/aligned.apk" > "$LOGS/zipalign_verify.txt" 2>&1
APK_OUT="$DIST/$APK_NAME"
log "apksigner"
"$BT/apksigner" sign --ks "$KS" --ks-pass pass:android --key-pass pass:android --ks-key-alias h2hotfix3debugkey --min-sdk-version 26 --out "$APK_OUT" "$BUILD/aligned.apk"
"$BT/apksigner" verify --verbose --print-certs "$APK_OUT" > "$LOGS/apksigner_verify.txt" 2>&1
"$BT/aapt" dump badging "$APK_OUT" > "$LOGS/aapt_badging.txt" 2>&1
"$BT/aapt" dump permissions "$APK_OUT" > "$LOGS/aapt_permissions.txt" 2>&1
"$BT/aapt" dump xmltree "$APK_OUT" AndroidManifest.xml > "$LOGS/manifest_xmltree.txt" 2>&1
unzip -l "$APK_OUT" > "$LOGS/apk_contents.txt"
{
  echo "=== host $(date -Is) ==="
  echo "inputs:"; sha256sum "$INPUTS"/h2cli-android-x86_64 "$INPUTS"/h2cli-android-arm64 "$INPUTS"/h1cli-android-x86_64 "$INPUTS"/h1cli-android-arm64 "$INPUTS"/tinyllm_hotfix3_balanced.h2m "$INPUTS"/h1_128.h1m "$INPUTS"/h2_hotfixed3_rag_raw.h2mi
  echo "apk:"; sha256sum "$APK_OUT"; stat -c '%s bytes' "$APK_OUT"
} > "$LOGS/source_hashes.txt"
FAIL=0
chk() { if eval "$2"; then printf 'PASS  %s\n' "$1"; else printf 'FAIL  %s\n' "$1"; FAIL=1; fi; }
chk "package org.hydrogen.h2.hotfix3" "grep -q 'package: name=.org.hydrogen.h2.hotfix3.' '$LOGS/aapt_badging.txt'"
chk "versionName 1.0-h2-hotfix3" "grep -q 'versionName=.1.0-h2-hotfix3.' '$LOGS/aapt_badging.txt'"
chk "minSdk 26 / targetSdk 34" "grep -q 'sdkVersion:.26' '$LOGS/aapt_badging.txt' && grep -q 'targetSdkVersion:.34' '$LOGS/aapt_badging.txt'"
chk "label Hydrogen H2 Hotfix3" "grep -q 'application-label:.Hydrogen H2 Hotfix3' '$LOGS/aapt_badging.txt'"
chk "zero permissions" "! grep -q 'uses-permission' '$LOGS/aapt_permissions.txt'"
chk "no INTERNET in manifest" "! grep -q 'android.permission.INTERNET' '$LOGS/manifest_xmltree.txt'"
chk "extractNativeLibs=true" "grep -q 'extractNativeLibs' '$LOGS/manifest_xmltree.txt'"
for x in lib/x86_64/libh2cli.so lib/x86_64/libh1cli.so lib/arm64-v8a/libh2cli.so lib/arm64-v8a/libh1cli.so assets/models/tinyllm_hotfix3_balanced.h2m assets/models/h1_128.h1m assets/memory/h2_hotfixed3_rag_raw.h2mi classes.dex; do
  chk "APK contains $x" "grep -q '$x' '$LOGS/apk_contents.txt'"
done
chk "apksigner verify" "grep -q 'Verifies' '$LOGS/apksigner_verify.txt'"
chk "zipalign ok" "grep -q 'Verification succesful' '$LOGS/zipalign_verify.txt'"
# verify APK entry sha matches inputs (assets/libs)
python3 - "$APK_OUT" "$INPUTS" <<'PY'
import hashlib, sys, zipfile
apk, inp = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(apk)
pairs = [("lib/x86_64/libh2cli.so","h2cli-android-x86_64"), ("lib/arm64-v8a/libh2cli.so","h2cli-android-arm64"),
         ("lib/x86_64/libh1cli.so","h1cli-android-x86_64"), ("lib/arm64-v8a/libh1cli.so","h1cli-android-arm64"),
         ("assets/models/tinyllm_hotfix3_balanced.h2m","tinyllm_hotfix3_balanced.h2m"), ("assets/models/h1_128.h1m","h1_128.h1m"),
         ("assets/memory/h2_hotfixed3_rag_raw.h2mi","h2_hotfixed3_rag_raw.h2mi")]
ok = True
for arc, fn in pairs:
    a = hashlib.sha256(z.read(arc)).hexdigest()
    b = hashlib.sha256(open(inp + "/" + fn, "rb").read()).hexdigest()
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
