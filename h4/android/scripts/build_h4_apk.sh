#!/usr/bin/env bash
# Build Hydrogen H4 APK WITHOUT Gradle: aapt2 -> javac -> d8 -> zip -> zipalign -> apksigner.
# Pure Java inference; no native libs; no permissions; no INTERNET.
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ANDROID_DIR="$(cd "$HERE/.." && pwd)"
TOOLCHAIN=/home/ship-2057/android-toolchain
[ -n "$ANDROID_TOOLCHAIN" ] && TOOLCHAIN="$ANDROID_TOOLCHAIN"
if [ -n "$ANDROID_SDK_ROOT" ]; then SDK="$ANDROID_SDK_ROOT"; elif [ -n "$ANDROID_HOME" ]; then SDK="$ANDROID_HOME"; else SDK="$TOOLCHAIN/sdk"; fi
[ -n "$JAVA_HOME" ] && JDK="$JAVA_HOME" || JDK="$TOOLCHAIN/jdk17"
BT="$SDK/build-tools/34.0.0"; PLATFORM="$SDK/platforms/android-34/android.jar"
APP="$ANDROID_DIR/app"; KS="$ANDROID_DIR/keys/h4debug.keystore"; APK_NAME="hydrogen-h4-debug.apk"
BUILD="$ANDROID_DIR/build/apk"; DIST="$ANDROID_DIR/dist"; LOGS="$ANDROID_DIR/logs"
mkdir -p "$BUILD" "$DIST" "$LOGS" "$ANDROID_DIR/keys"
export JAVA_HOME="$JDK"; export PATH="$JDK/bin:$BT:$SDK/platform-tools:$PATH"
log(){ printf '[build_h4_apk] %s\n' "$*"; }
for f in "$JDK/bin/javac" "$JDK/bin/keytool" "$BT/aapt2" "$BT/aapt" "$BT/d8" "$BT/zipalign" "$BT/apksigner" "$PLATFORM"; do [ -e "$f" ] || { echo "missing $f" >&2; exit 1; }; done
if [ ! -f "$KS" ]; then "$JDK/bin/keytool" -genkeypair -keystore "$KS" -storepass android -keypass android -alias h4debugkey -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Hydrogen H4 Debug, OU=Hydrogen, O=Hydrogen, C=CN" >/dev/null 2>&1; fi
rm -rf "$BUILD"; mkdir -p "$BUILD/gen" "$BUILD/classes" "$BUILD/dex" "$BUILD/apkroot"
cp -f "$APP/assets/h4_pairmap.bin" "$APP/assets/h4_kv.bin" "$BUILD/apkroot/" 2>/dev/null || true
log "aapt2 compile"; "$BT/aapt2" compile --dir "$APP/res" -o "$BUILD/res.zip"
log "aapt2 link"; "$BT/aapt2" link -o "$BUILD/base.apk" -I "$PLATFORM" --manifest "$APP/AndroidManifest.xml" -A "$APP/assets" --java "$BUILD/gen" --min-sdk-version 26 --target-sdk-version 34 "$BUILD/res.zip"
log "javac"; "$JDK/bin/javac" -encoding UTF-8 -source 8 -target 8 -Xlint:-options -nowarn -bootclasspath "$PLATFORM" -classpath "$PLATFORM" -d "$BUILD/classes" "$BUILD/gen/org/hydrogen/h4/R.java" $(find "$APP/src" -name '*.java' | sort)
log "d8"; "$BT/d8" --release --lib "$PLATFORM" --min-api 26 --output "$BUILD/dex" $(find "$BUILD/classes" -name '*.class' | sort)
[ -f "$BUILD/dex/classes.dex" ] || { echo "no classes.dex" >&2; exit 1; }
cp -f "$BUILD/base.apk" "$BUILD/unsigned.apk"; ( cd "$BUILD/dex" && zip -q -j "$BUILD/unsigned.apk" classes.dex )
log "zipalign"; "$BT/zipalign" -p -f 4 "$BUILD/unsigned.apk" "$BUILD/aligned.apk"
"$BT/zipalign" -c -v 4 "$BUILD/aligned.apk" > "$LOGS/zipalign_verify.txt" 2>&1
log "sign"; "$BT/apksigner" sign --ks "$KS" --ks-pass pass:android --key-pass pass:android --ks-key-alias h4debugkey --min-sdk-version 26 --out "$DIST/$APK_NAME" "$BUILD/aligned.apk"
"$BT/apksigner" verify --verbose --print-certs "$DIST/$APK_NAME" > "$LOGS/apksigner_verify.txt" 2>&1
"$BT/aapt" dump badging "$DIST/$APK_NAME" > "$LOGS/aapt_badging.txt" 2>&1
"$BT/aapt" dump permissions "$DIST/$APK_NAME" > "$LOGS/aapt_permissions.txt" 2>&1
"$BT/aapt" dump xmltree "$DIST/$APK_NAME" AndroidManifest.xml > "$LOGS/manifest_xmltree.txt" 2>&1
unzip -l "$DIST/$APK_NAME" > "$LOGS/apk_contents.txt"
{ echo "=== $(date -Is) ==="; sha256sum "$DIST/$APK_NAME"; stat -c '%s bytes' "$DIST/$APK_NAME"; echo "assets:"; sha256sum "$APP/assets"/*.bin; } > "$LOGS/source_hashes.txt"
FAIL=0; chk(){ if eval "$2"; then printf 'PASS  %s\n' "$1"; else printf 'FAIL  %s\n' "$1"; FAIL=1; fi; }
chk "package org.hydrogen.h4" "grep -q 'package: name=.org.hydrogen.h4.' '$LOGS/aapt_badging.txt'"
chk "versionName 1.0-h4" "grep -q 'versionName=.1.0-h4.' '$LOGS/aapt_badging.txt'"
chk "label Hydrogen H4" "grep -q 'application-label:.Hydrogen H4' '$LOGS/aapt_badging.txt'"
chk "zero permissions" "! grep -q 'uses-permission' '$LOGS/aapt_permissions.txt'"
chk "no INTERNET" "! grep -q 'android.permission.INTERNET' '$LOGS/manifest_xmltree.txt'"
for x in assets/h4_pairmap.bin assets/h4_kv.bin classes.dex; do chk "APK contains $x" "grep -q '$x' '$LOGS/apk_contents.txt'"; done
chk "apksigner verify" "grep -q 'Verifies' '$LOGS/apksigner_verify.txt'"
chk "zipalign ok" "grep -q 'Verification succesful' '$LOGS/zipalign_verify.txt'"
[ "$FAIL" = 0 ] || { echo BUILD_CHECKS_FAILED; exit 1; }
echo "BUILT $DIST/$APK_NAME"
sha256sum "$DIST/$APK_NAME"
