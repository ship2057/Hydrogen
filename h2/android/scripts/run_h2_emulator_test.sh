#!/usr/bin/env bash
# H2 APK offline emulator test (x86_64 AVD tesseract_api34, Android 14/API 34).
# Usage: ./scripts/run_h2_emulator_test.sh [--skip-boot] [--skip-install] [--apk=PATH] [--model=PATH] [--index=PATH]
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ANDROID_DIR="$(cd "$HERE/.." && pwd)"
H2="$(cd "$ANDROID_DIR/.." && pwd)"
TOOLCHAIN=/home/ship-2057/android-toolchain
if [ -n "$ANDROID_TOOLCHAIN" ]; then TOOLCHAIN="$ANDROID_TOOLCHAIN"; fi
if [ -n "$ANDROID_SDK_ROOT" ]; then SDK="$ANDROID_SDK_ROOT"; else SDK="$TOOLCHAIN/sdk"; fi
ADB="$SDK/platform-tools/adb"
EMU="$SDK/emulator/emulator"
export ANDROID_SDK_ROOT="$SDK" ANDROID_HOME="$SDK"
export ANDROID_AVD_HOME="$HOME/.android/avd"
export PATH="$SDK/platform-tools:$SDK/emulator:$PATH"
if [ -z "$AVD_NAME" ]; then AVD_NAME=tesseract_api34; fi
APK="$ANDROID_DIR/dist/hydrogen-h2-debug.apk"
PKG=org.hydrogen.h2
EXT=/sdcard/Android/data/org.hydrogen.h2/files
TR="$ANDROID_DIR/test_results"
EMU_DIR="$TR/emulator"
HOST_DIR="$TR/host"
PULLED="$TR/pulled"
if [ -z "$SUMMARY" ]; then SUMMARY="$H2/results/runtime/emulator_summary.json"; fi
SKIP_BOOT=0
SKIP_INSTALL=0
for arg in "$@"; do
  case "$arg" in
    --skip-boot) SKIP_BOOT=1 ;;
    --skip-install) SKIP_INSTALL=1 ;;
    --apk=*) APK="$(printf '%s' "$arg" | cut -d= -f2-)" ;;
    --model=*) MODEL="$(printf '%s' "$arg" | cut -d= -f2-)" ;;
    --index=*) INDEX="$(printf '%s' "$arg" | cut -d= -f2-)" ;;
    -h|--help) sed -n '2,4p' "$0"; exit 0 ;;
    *) echo "unknown arg: $arg" >&2; exit 2 ;;
  esac
done
mkdir -p "$EMU_DIR" "$HOST_DIR" "$PULLED" "$TR/screenshots"
# 1. emulator
BOOTED=$("$ADB" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r' || true)
if [ "$BOOTED" != "1" ] && [ "$SKIP_BOOT" = "0" ]; then
  nohup "$EMU" -avd "$AVD_NAME" -no-window -no-audio -no-boot-anim -gpu swiftshader_indirect -no-snapshot -no-metrics -memory 3072 -cores 2 -accel on > "$TR/emulator_launch.log" 2>&1 &
  "$ADB" wait-for-device
  for i in $(seq 1 120); do
    [ "$("$ADB" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = "1" ] && break
    sleep 3
  done
fi
[ "$("$ADB" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = "1" ] || { echo "emulator not booted"; exit 3; }
# 2. offline
"$ADB" shell 'cmd connectivity airplane-mode enable; svc wifi disable; svc data disable' >/dev/null 2>&1 || true
sleep 2
{
  echo "airplane_mode_on=$("$ADB" shell settings get global airplane_mode_on | tr -d '\r')"
  "$ADB" shell dumpsys connectivity 2>/dev/null | grep -i 'Active default network' | head -2
  "$ADB" shell 'ping -c 1 -W 2 8.8.8.8 2>&1 | tail -2' || true
} > "$EMU_DIR/offline_check.txt"
{
  echo "avd=$AVD_NAME"
  "$ADB" shell 'getprop ro.product.model; getprop ro.build.version.release; getprop ro.build.version.sdk; getprop ro.product.cpu.abi; getprop ro.kernel.qemu; getprop ro.build.fingerprint' | tr -d '\r'
} > "$EMU_DIR/device_info.txt"
# 3. install + verify
if [ "$SKIP_INSTALL" = "0" ]; then "$ADB" install -r "$APK" 2>&1 | tail -2; fi
{
  echo "pkg_path=$("$ADB" shell pm path "$PKG" | tr -d '\r')"
  "$ADB" shell dumpsys package "$PKG" | grep -E 'versionName|versionCode|requested permissions|uses-permission' | head -6 || true
  d=$("$ADB" shell 'dirname $(pm path '"$PKG"' | cut -d: -f2)' | tr -d '\r')
  echo "native_dir=$d/lib/x86_64"
  "$ADB" shell "ls -la $d/lib/x86_64/ 2>/dev/null; sha256sum $d/lib/x86_64/*.so 2>/dev/null"
} > "$EMU_DIR/dumpsys_package.txt"
# 4. autorun cases
run_case() {
  local tag="$1" mode="$2" prompt="$3" maxnew="$4" ctx="$5" timeout="$6"
  "$ADB" shell "am force-stop $PKG; rm -f $EXT/result_$tag.done"
  "$ADB" shell "am start -n $PKG/.MainActivity --es prompt '$prompt' --ez autorun true --es mode $mode --es tag $tag --ei max_new $maxnew --ez context $ctx" >/dev/null 2>&1
  for i in $(seq 1 "$timeout"); do
    if "$ADB" shell "ls $EXT/result_$tag.done" >/dev/null 2>&1; then echo "[case $tag] done ~$((i*2))s"; return 0; fi
    sleep 2
  done
  echo "[case $tag] TIMEOUT"; return 1
}
run_case selfcheck selfcheck "你是谁" 16 true 90
run_case llm_nocxt llm "你是谁" 32 false 90
run_case llm llm "你是谁" 32 true 150
run_case image image "红色圆形" 16 true 60
run_case auto auto "请画一个红色圆形在蓝色背景上" 32 true 180
run_case mem llm "In package queue, where is QueueEncodeLease defined?" 16 true 150
# 5. pull
"$ADB" logcat -d -s HydrogenH2:* > "$EMU_DIR/logcat.txt" 2>&1 || true
for f in result_selfcheck.json result_llm.json result_llm_nocxt.json result_image.json result_auto.json result_mem.json image_image.png image_auto.png raw_selfcheck.txt raw_llm.txt raw_llm_nocxt.txt raw_image.txt raw_auto.txt raw_mem.txt; do
  "$ADB" pull "$EXT/$f" "$PULLED/$f" >/dev/null 2>&1 || true
done
# 6. host references + evidence summary
"$HERE/host_reference.sh"
python3 "$HERE/emulator_evidence.py" --apk "$APK" --pulled "$PULLED" --host "$HOST_DIR" \
  --out "$EMU_DIR" --summary "$SUMMARY" --offline "$EMU_DIR/offline_check.txt" --device-info "$EMU_DIR/device_info.txt" \
  --logcat "$EMU_DIR/logcat.txt" --dumpsys "$EMU_DIR/dumpsys_package.txt"
