#!/usr/bin/env python3
"""H5-Chat narrow-preview APK offline emulator test (AVD tesseract_api34, Android 14 / API 34, x86_64, headless).
Covers: clean install, offline, zero-permission package dump, autorun cases (domain count/arith/register, 5 screenshot traps,
6 old chat prompts now asserted abstain, ablations h5s_off/route_off, selfcheck), REAL UI typing/prefill + tap 发送,
selfcheck button, screenshots, logcat, host reference parity (same Java H5-R/H5-S + host h2cli ONLY for [STATE] domain calls)."""
import argparse, json, os, re, shlex, subprocess, sys, time, xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ANDROID_DIR = os.path.dirname(HERE)
H5_DIR = os.path.dirname(ANDROID_DIR)
TOOLCHAIN = os.environ.get("ANDROID_TOOLCHAIN", "/home/ship-2057/android-toolchain")
SDK = os.environ.get("ANDROID_SDK_ROOT") or os.environ.get("ANDROID_HOME") or os.path.join(TOOLCHAIN, "sdk")
ADB = os.path.join(SDK, "platform-tools", "adb")
PKG = "org.hydrogen.h5"
EXT = "/sdcard/Android/data/%s/files" % PKG

def q(s): return shlex.quote(s)
def run(cmd, timeout=600, check=False):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError("cmd failed (%s): %s\n%s\n%s" % (p.returncode, " ".join(cmd), p.stdout[-2000:], p.stderr[-2000:]))
    return p
def adb(*args, timeout=120, check=False): return run([ADB] + list(args), timeout=timeout, check=check)
def sh(cmd, timeout=120, check=False): return run([ADB, "shell", cmd], timeout=timeout, check=check)
def sh_out(cmd, timeout=120): return sh(cmd, timeout=timeout).stdout.strip()

def ui_dump():
    for _ in range(8):
        p = sh("uiautomator dump /sdcard/ui.xml")
        if "dumped" in (p.stdout + p.stderr):
            xml = sh("cat /sdcard/ui.xml").stdout
            try: return ET.fromstring(xml)
            except Exception: pass
        time.sleep(1)
    return None

def node_center(root, text=None, cls=None, contains=None):
    if root is None: return None
    for n in root.iter("node"):
        t = n.get("text", ""); c = n.get("content-desc", ""); cl = n.get("class", "")
        if text is not None and not (t == text or c == text): continue
        if contains is not None and (contains not in t and contains not in c): continue
        if cls is not None and cl != cls: continue
        m = re.match(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", n.get("bounds", ""))
        if m:
            x1, y1, x2, y2 = map(int, m.groups())
            return ((x1 + x2) // 2, (y1 + y2) // 2)
    return None

def tap(point): sh("input tap %d %d" % point)
def screencap(path):
    p = subprocess.run([ADB, "exec-out", "screencap", "-p"], capture_output=True, timeout=60)
    if p.returncode == 0 and p.stdout[:8] == b"\x89PNG\r\n\x1a\n":
        open(path, "wb").write(p.stdout); return True
    return False

def wait_done(tag, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        p = sh("ls %s/result_%s.done" % (EXT, tag))
        if p.returncode == 0 and "No such file" not in (p.stdout + p.stderr): return True, time.time() - t0
        time.sleep(1.5)
    return False, time.time() - t0

def wait_ready(timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        lg = adb("logcat", "-d", "-s", "HydrogenH5:*", timeout=30).stdout
        if "就绪" in lg: return True, time.time() - t0
        time.sleep(1)
    return False, time.time() - t0

def edit_text_of(root):
    if root is None: return None
    for n in root.iter("node"):
        if n.get("class") == "android.widget.EditText": return n.get("text")
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apk", default=os.path.join(H5_DIR, "apk_v2", "hydrogen-h5-chat-v2-preview.apk"))
    ap.add_argument("--model", default=os.path.join(ANDROID_DIR, "inputs", "h5_o_v3.h2m"))
    ap.add_argument("--s-bin", default=os.path.join(ANDROID_DIR, "inputs", "h5_s_v2.bin"))
    ap.add_argument("--r-bin", default=os.path.join(ANDROID_DIR, "inputs", "h5_r_v2.bin"))
    ap.add_argument("--itos", default=os.path.join(ANDROID_DIR, "inputs", "h5_r_itos.txt"))
    ap.add_argument("--h2cli", default="/home/ship-2057/项目-未知/Hydrogen/h3/infer/bin/h2cli-linux-amd64")
    ap.add_argument("--cases", default=os.path.join(HERE, "v2_cases.json"))
    ap.add_argument("--skip-install", action="store_true")
    ap.add_argument("--skip-ui", action="store_true")
    ap.add_argument("--skip-host", action="store_true")
    args = ap.parse_args()
    if not os.path.isfile(args.apk): sys.exit("APK not found: " + args.apk)
    TR = os.path.join(ANDROID_DIR, "test_results")
    EMU_DIR = os.path.join(TR, "emulator"); PULLED = os.path.join(TR, "pulled")
    SHOTS = os.path.join(TR, "screenshots"); HOST_DIR = os.path.join(TR, "host"); TMP = os.path.join(TR, "tmp")
    for d in (EMU_DIR, PULLED, SHOTS, HOST_DIR, TMP): os.makedirs(d, exist_ok=True)
    spec = json.load(open(args.cases, encoding="utf-8"))

    print("[1/8] emulator / offline / device info")
    if adb("shell", "getprop", "sys.boot_completed").stdout.strip() != "1":
        sys.exit("emulator not booted; not starting a new emulator")
    sh("svc power stayon true"); sh("input keyevent 224")
    sh("cmd connectivity airplane-mode enable; svc wifi disable; svc data disable"); time.sleep(2)
    off = []
    off.append("airplane_mode_on=" + sh_out("settings get global airplane_mode_on"))
    off.append(sh("dumpsys connectivity 2>/dev/null | grep -i 'Active default network' | head -2").stdout.strip())
    off.append("ping 8.8.8.8: " + sh_out("ping -c 1 -W 2 8.8.8.8 2>&1 | tail -2"))
    open(os.path.join(EMU_DIR, "offline_check.txt"), "w", encoding="utf-8").write("\n".join(off) + "\n")
    print("  " + " | ".join(x for x in off if x))
    dev = []
    for k in ("ro.product.model", "ro.build.version.release", "ro.build.version.sdk", "ro.product.cpu.abi", "ro.kernel.qemu", "ro.build.fingerprint"):
        dev.append("%s=%s" % (k, sh_out("getprop " + k)))
    open(os.path.join(EMU_DIR, "device_info.txt"), "w", encoding="utf-8").write("avd=tesseract_api34\n" + "\n".join(dev) + "\n")

    if not args.skip_install:
        print("[2/8] clean install")
        adb("uninstall", PKG, timeout=120)
        p = adb("install", args.apk, timeout=300)
        print("  " + (p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr.strip()))
        if "Success" not in (p.stdout + p.stderr): sys.exit("install failed: " + p.stdout + p.stderr)
    else:
        print("[2/8] install skipped")
    dump = []
    dump.append("pkg_path=" + sh_out("pm path " + PKG))
    dump.append(sh_out("dumpsys package %s | grep -E 'versionName|versionCode|requested permissions|uses-permission|android.permission|installerPackageName' | head -12" % PKG))
    nd = sh_out("dirname $(pm path %s | cut -d: -f2)" % PKG)
    dump.append("native_dir=" + nd + "/lib/x86_64")
    dump.append(sh_out("ls -la %s/lib/x86_64/ 2>/dev/null; sha256sum %s/lib/x86_64/*.so 2>/dev/null" % (nd, nd)))
    open(os.path.join(EMU_DIR, "dumpsys_package.txt"), "w", encoding="utf-8").write("\n".join(dump) + "\n")
    rt_host = os.path.join(ANDROID_DIR, "app", "jniLibs", "x86_64", "libh2cli.so")
    open(os.path.join(EMU_DIR, "runtime_hashes.txt"), "w", encoding="utf-8").write(
        "host_apk_lib_sha256=" + subprocess.check_output(["sha256sum", rt_host], text=True).split()[0] + "\n" +
        "device_native_lib=" + sh_out("sha256sum %s/lib/x86_64/libh2cli.so" % nd) + "\n")

    print("[3/8] launch app, wait assets copy")
    adb("logcat", "-c"); sh("am force-stop " + PKG); sh("am start -n %s/.MainActivity" % PKG)
    okr, dt = wait_ready(90); print("  app ready=%s (%.1fs)" % (okr, dt))
    if not okr: print(adb("logcat", "-d", "-s", "HydrogenH5:*").stdout[-2000:])
    time.sleep(1.5); screencap(os.path.join(SHOTS, "narrow_ui_home.png"))

    print("[4/8] autorun narrow-preview cases")
    case_log = []
    for c in spec["cases"]:
        tag = c["tag"]; mode = c.get("mode", "pipeline"); timeout = c.get("timeout", 240); abl = c.get("ablation", "none")
        sh("am force-stop " + PKG); sh("rm -f %s/result_%s.done" % (EXT, tag))
        if mode == "selfcheck":
            cmd = "am start -n %s/.MainActivity --ez autorun true --es mode selfcheck --es tag %s --ei max_new %d" % (PKG, q(tag), c.get("max_new", 128))
        else:
            cmd = "am start -n %s/.MainActivity --es prompt %s --ez autorun true --es mode %s --es tag %s --es ablation %s --ei max_new %d" % (
                PKG, q(c["prompt"]), q(mode), q(tag), q(abl), c.get("max_new", 128))
        t0 = time.time(); sh(cmd); done, waited = wait_done(tag, timeout); time.sleep(0.6)
        adb("pull", "%s/result_%s.json" % (EXT, tag), PULLED, timeout=60)
        adb("pull", "%s/raw_%s.txt" % (EXT, tag), PULLED, timeout=60)
        rec = {"tag": tag, "mode": mode, "prompt": c.get("prompt", ""), "ablation": abl, "done": done, "waited_s": round(waited, 1), "launch_cmd": cmd}
        rp = os.path.join(PULLED, "result_%s.json" % tag)
        if os.path.isfile(rp):
            j = json.load(open(rp, encoding="utf-8"))
            if mode == "selfcheck":
                sc = j.get("selfcheck", {}); rec.update({"ok": sc.get("ok"), "checks_passed": sc.get("checks_passed"), "checks_total": sc.get("checks_total"), "checks": sc.get("checks")})
                print("  %-22s done=%s %.1fs ok=%s %s/%s" % (tag, done, waited, sc.get("ok"), sc.get("checks_passed"), sc.get("checks_total")))
            else:
                p = j.get("pipeline", {}); h = p.get("h5o") or {}
                abstain = (p.get("state_task") == "abstain")
                rec.update({"ok": bool(abstain or h.get("ok")), "route": p.get("route"), "state_task": p.get("state_task"), "state_json": p.get("state_json"), "gate": p.get("gate"), "abstain_reason": p.get("abstain_reason"), "h5s_ran": p.get("h5s_ran"), "h5o_called": p.get("h5o_called"), "h5s_count_answer": p.get("h5s_count_answer"), "h5s_count_truth": p.get("h5s_count_truth"), "h5s_registers": p.get("h5s_registers"), "h5s_truth_registers": p.get("h5s_truth_registers"), "guard": p.get("guard"), "fallback": p.get("fallback"), "final_text": p.get("final_text"), "text": h.get("text"), "n_generated": h.get("n_generated"), "finish_reason": h.get("finish_reason"), "h5o": h, "pipeline": p})
                print("  %-22s done=%s %.1fs state=%-10s h5s=%-5s h5o=%-5s route=%s out=%r" % (tag, done, waited, p.get("state_task"), p.get("h5s_ran"), p.get("h5o_called"), str(p.get("route"))[:40], (p.get("final_text") or "")[:46]))
        else:
            rec.update({"ok": False, "error": "no result file"}); print("  %-22s TIMEOUT/no result" % tag)
        case_log.append(rec)
    json.dump(case_log, open(os.path.join(EMU_DIR, "autorun_cases.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    ui_log = {}
    if not args.skip_ui:
        print("[5/8] UI tests (real typing/prefill + tap 发送, screenshots)")
        # (a) typed ASCII
        ui = dict(spec["ui_typed"])
        sh("am force-stop " + PKG); sh("pm clear " + PKG); adb("logcat", "-c")
        sh("am start -n %s/.MainActivity" % PKG); okr, dt = wait_ready(90); time.sleep(1.5)
        root = ui_dump(); et = node_center(root, cls="android.widget.EditText"); typed = False; edit_text = None
        if et:
            tap(et); time.sleep(1.2)
            sh("input text %s" % q(ui["prompt"].replace(" ", "%s"))); time.sleep(1.2)
            sh("input keyevent 4"); time.sleep(1.2)
            root = ui_dump(); edit_text = edit_text_of(root); typed = (edit_text == ui["prompt"])
            btn = node_center(root, text="发送"); print("  typed EditText=%r send_btn=%s" % (edit_text, btn))
            if typed and btn:
                sh("rm -f %s/result_ui_last.done" % EXT); tap(btn); done, waited = wait_done("ui_last", ui.get("timeout", 240)); time.sleep(2.2)
                screencap(os.path.join(SHOTS, "narrow_ui_typed_en.png"))
                adb("pull", "%s/result_ui_last.json" % EXT, os.path.join(PULLED, "ui_typed_en.json"), timeout=60)
                adb("pull", "%s/raw_ui_last.txt" % EXT, os.path.join(PULLED, "raw_ui_typed_en.txt"), timeout=60)
                ui["typed"] = {"edit_text_before_send": edit_text, "input_method": "adb shell input text -> tap 发送", "done": done, "waited_s": round(waited, 1)}
                print("  typed UI done=%s %.1fs" % (done, waited))
        ui_log["ui_typed"] = ui
        # (b) prefills: strawberry, arith, ood (你好), trap (1+13有几个数字)
        for key, shot in (("ui_prefill_strawberry", "narrow_ui_strawberry.png"), ("ui_prefill_arith", "narrow_ui_arith.png"), ("ui_prefill_ood", "narrow_ui_ood.png"), ("ui_prefill_trap", "narrow_ui_trap.png")):
            ui2 = dict(spec[key]); sh("am force-stop " + PKG); adb("logcat", "-c")
            sh("am start -n %s/.MainActivity --es prefill %s" % (PKG, q(ui2["prompt"])))
            okr, dt = wait_ready(90); time.sleep(2.0)
            root = ui_dump(); ptext = edit_text_of(root); btn = node_center(root, text="发送")
            print("  prefill[%s] EditText=%r send_btn=%s" % (key, ptext, btn))
            if btn and ptext == ui2["prompt"]:
                sh("rm -f %s/result_ui_last.done" % EXT); tap(btn); done, waited = wait_done("ui_last", ui2.get("timeout", 240)); time.sleep(2.2)
                screencap(os.path.join(SHOTS, shot))
                adb("pull", "%s/result_ui_last.json" % EXT, os.path.join(PULLED, key + ".json"), timeout=60)
                adb("pull", "%s/raw_ui_last.txt" % EXT, os.path.join(PULLED, "raw_" + key + ".txt"), timeout=60)
                ui2["prefill"] = {"edit_text_before_send": ptext, "input_method": "am start --es prefill -> tap 发送", "done": done, "waited_s": round(waited, 1)}
                print("  prefill UI [%s] done=%s %.1fs" % (key, done, waited))
            ui_log[key] = ui2
        # (c) selfcheck button
        sh("am force-stop " + PKG); sh("am start -n %s/.MainActivity" % PKG); wait_ready(90); time.sleep(1.5)
        sh("rm -f %s/result_ui_selfcheck.done" % EXT); root = ui_dump(); btn = node_center(root, text="自检")
        if btn:
            tap(btn); done, waited = wait_done("ui_selfcheck", 180); time.sleep(2.2)
            screencap(os.path.join(SHOTS, "narrow_ui_selfcheck.png"))
            adb("pull", "%s/result_ui_selfcheck.json" % EXT, PULLED, timeout=60)
            ui_log["ui_selfcheck"] = {"clicked": True, "done": done, "waited_s": round(waited, 1)}
            print("  selfcheck UI done=%s %.1fs" % (done, waited))
        json.dump(ui_log, open(os.path.join(EMU_DIR, "ui_cases.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    else:
        print("[5/8] UI tests skipped")

    print("[6/8] pull artifacts / logcat")
    adb("pull", EXT + "/.", PULLED + "/", timeout=120)
    lg = adb("logcat", "-d", "-s", "HydrogenH5:*", timeout=60).stdout
    open(os.path.join(EMU_DIR, "logcat.txt"), "w", encoding="utf-8").write(lg)

    if not args.skip_host:
        print("[7/8] host reference + parity")
        p = run([sys.executable, os.path.join(HERE, "host_reference_v2.py"), "--s-bin", args.s_bin, "--r-bin", args.r_bin, "--itos", args.itos,
                 "--h2cli", args.h2cli, "--model", args.model, "--cases", args.cases, "--out", HOST_DIR], timeout=3600)
        print(p.stdout[-3000:])
        if p.returncode != 0: print("HOST_REFERENCE_NONZERO", p.returncode, p.stderr[-1000:])
    else:
        print("[7/8] host reference skipped")

    print("[8/8] aggregate evidence")
    p = run([sys.executable, os.path.join(HERE, "v2_evidence.py"), "--apk", args.apk, "--model", args.model, "--s-bin", args.s_bin, "--r-bin", args.r_bin, "--itos", args.itos], timeout=600)
    print(p.stdout[-4000:])
    if p.returncode != 0: print(p.stderr[-2000:]); sys.exit(p.returncode)

if __name__ == "__main__":
    main()
