#!/usr/bin/env bash
# H2-hotfix APK offline emulator test (x86_64 AVD tesseract_api34, Android 14/API 34).
# Usage: ./scripts/run_h2_emulator_test.sh [--skip-boot] [--skip-install] [--apk=PATH] [--model=PATH] [--index=PATH]
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ANDROID_DIR="$(cd "$HERE/.." && pwd)"
HF="$(cd "$ANDROID_DIR/.." && pwd)"
TOOLCHAIN=/home/ship-2057/android-toolchain
if [ -n "$ANDROID_TOOLCHAIN" ]; then TOOLCHAIN="$ANDROID_TOOLCHAIN"; fi
if [ -n "$ANDROID_SDK_ROOT" ]; then SDK="$ANDROID_SDK_ROOT"; else SDK="$TOOLCHAIN/sdk"; fi
ADB="$SDK/platform-tools/adb"
EMU="$SDK/emulator/emulator"
export ANDROID_SDK_ROOT="$SDK" ANDROID_HOME="$SDK"
export ANDROID_AVD_HOME="$HOME/.android/avd"
export PATH="$SDK/platform-tools:$SDK/emulator:$PATH"
if [ -z "$AVD_NAME" ]; then AVD_NAME=tesseract_api34; fi
APK="$ANDROID_DIR/dist/hydrogen-h2-hotfix3-debug.apk"
PKG=org.hydrogen.h2.hotfix3
EXT=/sdcard/Android/data/org.hydrogen.h2.hotfix3/files
TR="$ANDROID_DIR/test_results"
EMU_DIR="$TR/emulator"
HOST_DIR="$TR/host"
PULLED="$TR/pulled"
if [ -z "$SUMMARY" ]; then SUMMARY="$HF/results/runtime/emulator_summary.json"; fi
if [ -n "$OUT" ]; then HOST_DIR="$OUT"; fi
SKIP_BOOT=0
SKIP_INSTALL=0
for arg in "$@"; do
  case "$arg" in
    --skip-boot) SKIP_BOOT=1 ;;
    --skip-install) SKIP_INSTALL=1 ;;
    --apk=*) APK="$(printf '%s' "$arg" | cut -d= -f2-)" ;;
    --model=*) MODEL="$(printf '%s' "$arg" | cut -d= -f2-)" ;;
    --index=*) INDEX="$(printf '%s' "$arg" | cut -d= -f2-)" ;;
    -h|--help) sed -n '2,3p' "$0"; exit 0 ;;
    *) echo "unknown arg: $arg" >&2; exit 2 ;;
  esac
done
mkdir -p "$EMU_DIR" "$HOST_DIR" "$PULLED" "$TR/screenshots"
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
if [ "$SKIP_INSTALL" = "0" ]; then "$ADB" shell "pm clear $PKG" >/dev/null 2>&1 || true; "$ADB" install -r "$APK" 2>&1 | tail -2; fi
{
  echo "pkg_path=$("$ADB" shell pm path "$PKG" | tr -d '\r')"
  "$ADB" shell dumpsys package "$PKG" | grep -E 'versionName|versionCode|requested permissions|uses-permission' | head -6 || true
  d=$("$ADB" shell 'dirname $(pm path '"$PKG"' | cut -d: -f2)' | tr -d '\r')
  echo "native_dir=$d/lib/x86_64"
  "$ADB" shell "ls -la $d/lib/x86_64/ 2>/dev/null; sha256sum $d/lib/x86_64/*.so 2>/dev/null"
} > "$EMU_DIR/dumpsys_package.txt"
run_case() {
  local tag="$1" mode="$2" prompt="$3" maxnew="$4" ctx="$5" timeout="$6" cren="$7"
  "$ADB" shell "am force-stop $PKG; rm -f $EXT/result_$tag.done"
  local extra=""
  if [ "$cren" = "true" ]; then extra="--ez code_rename true"; fi
  "$ADB" shell "am start -n $PKG/.MainActivity --es prompt '$prompt' --ez autorun true --es mode $mode --es tag $tag --ei max_new $maxnew --ez context $ctx $extra" >/dev/null 2>&1
  for i in $(seq 1 "$timeout"); do
    if "$ADB" shell "ls $EXT/result_$tag.done" >/dev/null 2>&1; then echo "[case $tag] done ~$((i*2))s"; return 0; fi
    sleep 2
  done
  echo "[case $tag] TIMEOUT"; return 1
}
run_case selfcheck selfcheck "你是谁" 16 true 120
run_case identity_rag llm "你是谁" 96 true 240
run_case identity_norag llm "你是谁" 96 false 180
run_case ir llm "任务: 将意图转换为 Hypercube IR JSON
输入: 嗨，在吗
IR:
" 256 true 300
run_case code llm "请实现函数 concat：返回两个字符串 s1 与 s2 拼接后的结果。仅输出 Python 代码，不要解释。
函数签名: def concat(s1, s2):
" 320 true 360 true
run_case image image "红色圆形" 16 true 90
run_case auto auto "请画一个红色圆形在蓝色背景上" 64 true 300
"$ADB" logcat -d -s HydrogenH2:* > "$EMU_DIR/logcat.txt" 2>&1 || true
for f in result_selfcheck.json result_identity_rag.json result_identity_norag.json result_ir.json result_code.json result_image.json result_auto.json image_image.png image_auto.png raw_selfcheck.txt raw_identity_rag.txt raw_identity_norag.txt raw_ir.txt raw_code.txt raw_image.txt raw_auto.txt; do
  "$ADB" pull "$EXT/$f" "$PULLED/$f" >/dev/null 2>&1 || true
done
OUT="$HOST_DIR" "$HERE/host_reference.sh"
python3 "$HERE/emulator_evidence.py" --apk "$APK" --pulled "$PULLED" --host "$HOST_DIR" \
  --out "$EMU_DIR" --summary "$SUMMARY" --offline "$EMU_DIR/offline_check.txt" --device-info "$EMU_DIR/device_info.txt" \
  --logcat "$EMU_DIR/logcat.txt" --dumpsys "$EMU_DIR/dumpsys_package.txt"
