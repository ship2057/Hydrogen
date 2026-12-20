package org.hydrogen.h5;

import android.app.Activity;
import android.content.Intent;
import android.content.res.AssetManager;
import android.graphics.Color;
import android.graphics.drawable.GradientDrawable;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.InputType;
import android.text.util.Linkify;
import android.util.Log;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

/**
 * H5-Chat narrow-preview Android shell.
 * Narrow on-device loop: H5-R v2 (pure-Java router) -> route gate -> H5-S v2 (pure-Java state core)
 * -> [STATE] JSON -> H5-O v3.2 (Go libh2cli, [STATE] formatter) ONLY for accepted count_char/register/arith.
 * Gate rejects / out-of-domain / unverified: state=abstain, H5-S and H5-O are NOT run, local safe "don't know" text.
 * There is no free-chat path, no chat state, no code model, no LLM fallback, no network. H5-M is host-side only.
 * Zero permissions, no INTERNET, no network APIs. Assets are copied to filesDir on first run.
 */
public class MainActivity extends Activity {
  static final String TAG = "HydrogenH5";
  static final String MODEL = "h5_o.h2m";
  static final String S_BIN = "h5_s_v2.bin";
  static final String R_BIN = "h5_r_v2.bin";
  static final String R_ITOS = "h5_r_itos.txt";
  static final String MODEL_ASSET = "models/" + MODEL;
  static final String S_ASSET = "models/" + S_BIN;
  static final String R_ASSET = "models/" + R_BIN;
  static final String ITOS_ASSET = "models/" + R_ITOS;
  static final String MARKER = "h5_narrow_assets.ok";
  static final int DEFAULT_MAX_NEW = 128;
  static final String APP_TITLE = "H5-Chat narrow-preview";
  static final String BADGE = "Narrow Preview 窄任务预览 · 端侧 H5-R + H5-S + H5-O · 离线 · 零权限 · 无 INTERNET · CPU";
  static final String NOTE = "narrow-preview：只做字符计数与模 16 寄存器/算术计算（H5-R 路由 → H5-S 状态计算 → H5-O 仅格式化 [STATE]）。路由闸门拒绝 / 域外 / 校验未通过 → 本地回答『不知道』，不调用 H5-S、不调用 H5-O；没有自由聊天、没有代码模型、没有 LLM 回退、不联网。";
  static final String LOCAL_UNKNOWN = "我不知道。这个问题不在 H5-Chat narrow-preview 的能力范围内：它只做字符计数和模 16 寄存器/算术计算，其他问题不作答、不猜测。";
  static final int C_USER_BG = Color.rgb(214, 230, 255);
  static final int C_ASST_BG = Color.rgb(241, 243, 245);
  static final int C_ERR_BG = Color.rgb(253, 232, 232);
  static final int C_USER_LABEL = Color.rgb(30, 80, 150);
  static final int C_ASST_LABEL = Color.rgb(70, 110, 90);
  static final String[] OP_NAMES = {"set", "add", "xor", "sub"};
  EditText input;
  TextView status;
  LinearLayout chatBox;
  ScrollView chatScroll;
  Button btnSend, btnSelf, btnClear;
  File baseDir;
  File extDir;
  String nativeDir;
  boolean assetsReady = false;
  boolean modelsReady = false;
  boolean busy = false;
  H5S h5s;
  H5R h5r;
  final Handler ui = new Handler(Looper.getMainLooper());
  final ExecutorService exec = Executors.newSingleThreadExecutor();

  @Override protected void onCreate(Bundle savedInstanceState) {
    super.onCreate(savedInstanceState);
    baseDir = getFilesDir();
    extDir = getExternalFilesDir(null);
    nativeDir = getApplicationInfo().nativeLibraryDir;
    Log.i(TAG, "onCreate nativeDir=" + nativeDir + " filesDir=" + baseDir + " extDir=" + extDir);
    setContentView(buildUi());
    addSystem(NOTE);
    addBubble("本地", "你好，我是 H5-Chat narrow-preview（窄任务预览版）。我只做字符计数和模 16 寄存器/算术计算：H5-R 解析问题，H5-S 计算状态，H5-O 只把 [STATE] 格式化成回答；其他问题我会直接说『不知道』，不猜测、不调用 H5-O。可以试试「单词 strawberry 里面有几个字母 r?」或「初始时 R0=7，其他寄存器都是 0。依次执行：加上 5。求 R0 的值（模 16）。」", "narrow-preview · 本地说明", false, false);
    final Intent it = getIntent();
    final String autorunPrompt = it != null ? it.getStringExtra("prompt") : null;
    final boolean autorun = it != null && it.getBooleanExtra("autorun", false);
    final String prefill = it != null ? it.getStringExtra("prefill") : null;
    exec.execute(new Runnable() {
      @Override public void run() {
        try {
          prepareAssets();
          setStatus("就绪 · H5-Chat narrow-preview · H5-R + H5-S + H5-O（域外本地说『不知道』）");
          if (autorun) {
            String mode = it.getStringExtra("mode");
            if (mode == null) mode = "pipeline";
            String tag = it.getStringExtra("tag");
            if (tag == null) tag = mode;
            String ablation = it.getStringExtra("ablation");
            if (ablation == null) ablation = "none";
            String prompt = autorunPrompt != null ? autorunPrompt : "单词 strawberry 里面有几个字母 r?";
            int maxNew = it.getIntExtra("max_new", DEFAULT_MAX_NEW);
            runAutorun(mode, tag, prompt, ablation, maxNew);
          } else if (prefill != null) {
            final String pf = prefill;
            ui.post(new Runnable() { @Override public void run() { input.setText(pf); input.setSelection(pf.length()); } });
          }
        } catch (Exception e) {
          Log.e(TAG, "startup failed", e);
          setStatus("启动失败: " + e);
        }
      }
    });
  }

  @Override protected void onDestroy() {
    super.onDestroy();
    exec.shutdownNow();
  }

  int dp(int v) { return (int) (getResources().getDisplayMetrics().density * v + 0.5f); }

  View buildUi() {
    LinearLayout root = new LinearLayout(this);
    root.setOrientation(LinearLayout.VERTICAL);
    root.setPadding(dp(14), dp(10), dp(14), dp(10));
    root.setBackgroundColor(Color.WHITE);
    root.setFitsSystemWindows(true);
    TextView title = new TextView(this);
    title.setText(APP_TITLE);
    title.setTextSize(20f);
    title.setTextColor(Color.rgb(20, 60, 120));
    title.setTypeface(null, android.graphics.Typeface.BOLD);
    root.addView(title);
    TextView badge = new TextView(this);
    badge.setText(BADGE);
    badge.setTextSize(11f);
    badge.setTextColor(Color.rgb(60, 110, 160));
    badge.setPadding(0, dp(2), 0, dp(6));
    root.addView(badge);
    chatScroll = new ScrollView(this);
    chatScroll.setFillViewport(true);
    chatBox = new LinearLayout(this);
    chatBox.setOrientation(LinearLayout.VERTICAL);
    chatBox.setPadding(0, dp(2), 0, dp(6));
    chatScroll.addView(chatBox, new ScrollView.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
    root.addView(chatScroll, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));
    status = new TextView(this);
    status.setText("准备中…");
    status.setTextSize(11f);
    status.setTextColor(Color.rgb(110, 110, 110));
    status.setPadding(dp(4), dp(4), dp(4), dp(4));
    root.addView(status);
    LinearLayout inputRow = new LinearLayout(this);
    inputRow.setOrientation(LinearLayout.HORIZONTAL);
    inputRow.setGravity(Gravity.CENTER_VERTICAL);
    input = new EditText(this);
    input.setHint("输入问题（仅字符计数 / 模 16 寄存器·算术）…");
    input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
    input.setMinLines(1);
    input.setMaxLines(4);
    input.setTextSize(15f);
    inputRow.addView(input, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
    btnSend = new Button(this);
    btnSend.setText("发送");
    btnSend.setContentDescription("发送消息");
    inputRow.addView(btnSend);
    root.addView(inputRow);
    LinearLayout ctrlRow = new LinearLayout(this);
    ctrlRow.setOrientation(LinearLayout.HORIZONTAL);
    ctrlRow.setGravity(Gravity.CENTER_VERTICAL);
    TextView pipe = new TextView(this);
    pipe.setText("H5-R → H5-S → H5-O（端侧）");
    pipe.setTextSize(12f);
    pipe.setTextColor(Color.rgb(70, 110, 90));
    ctrlRow.addView(pipe, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
    btnSelf = new Button(this);
    btnSelf.setText("自检");
    btnSelf.setTextSize(12f);
    ctrlRow.addView(btnSelf);
    btnClear = new Button(this);
    btnClear.setText("清空");
    btnClear.setTextSize(12f);
    ctrlRow.addView(btnClear);
    root.addView(ctrlRow);
    btnSend.setOnClickListener(new View.OnClickListener() { @Override public void onClick(View v) { onSend(); } });
    btnSelf.setOnClickListener(new View.OnClickListener() { @Override public void onClick(View v) { onSelfcheck(); } });
    btnClear.setOnClickListener(new View.OnClickListener() {
      @Override public void onClick(View v) {
        if (busy) return;
        chatBox.removeAllViews();
        addSystem(NOTE);
        setStatus("已清空对话");
      }
    });
    return root;
  }

  LinearLayout makeBubble(String role, String text, String meta, int bg, int labelColor, boolean right) {
    LinearLayout bubble = new LinearLayout(this);
    bubble.setOrientation(LinearLayout.VERTICAL);
    bubble.setPadding(dp(12), dp(8), dp(12), dp(9));
    GradientDrawable g = new GradientDrawable();
    g.setColor(bg);
    g.setCornerRadius(dp(14));
    bubble.setBackground(g);
    TextView head = new TextView(this);
    head.setText(meta != null && !meta.isEmpty() ? role + "  ·  " + meta : role);
    head.setTextSize(10.5f);
    head.setTextColor(labelColor);
    head.setPadding(0, 0, 0, dp(2));
    bubble.addView(head);
    TextView body = new TextView(this);
    body.setText(text != null ? text : "");
    body.setTextSize(15f);
    body.setTextColor(Color.rgb(20, 20, 20));
    body.setTextIsSelectable(true);
    body.setLineSpacing(0f, 1.12f);
    Linkify.addLinks(body, Linkify.WEB_URLS);
    bubble.addView(body);
    LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
    if (right) { lp.setMargins(dp(56), dp(3), 0, dp(3)); } else { lp.setMargins(0, dp(3), dp(34), dp(3)); }
    bubble.setLayoutParams(lp);
    return bubble;
  }

  void addBubble(String role, String text, String meta, boolean right, boolean error) {
    int bg = error ? C_ERR_BG : (right ? C_USER_BG : C_ASST_BG);
    int lc = right ? C_USER_LABEL : (error ? Color.rgb(170, 40, 40) : C_ASST_LABEL);
    chatBox.addView(makeBubble(role, text, meta, bg, lc, right));
    scrollToBottom();
  }

  void addSystem(String text) {
    TextView tv = new TextView(this);
    tv.setText(text);
    tv.setTextSize(11f);
    tv.setTextColor(Color.rgb(120, 120, 120));
    tv.setPadding(dp(4), dp(4), dp(4), dp(4));
    tv.setLineSpacing(0f, 1.1f);
    chatBox.addView(tv);
    scrollToBottom();
  }

  void scrollToBottom() {
    chatScroll.post(new Runnable() { @Override public void run() { chatScroll.fullScroll(View.FOCUS_DOWN); } });
  }

  boolean isBusy() { return busy; }
  void setBusy(final boolean b) {
    busy = b;
    ui.post(new Runnable() { @Override public void run() { btnSend.setEnabled(!b); btnSelf.setEnabled(!b); btnClear.setEnabled(!b); } });
  }

  void onSend() {
    if (isBusy()) return;
    final String prompt = input.getText().toString().trim();
    if (prompt.isEmpty()) { setStatus("请输入内容再发送"); return; }
    input.setText("");
    addBubble("你", prompt, null, true, false);
    setBusy(true);
    setStatus("端侧管线运行中：H5-R → H5-S → H5-O…");
    exec.execute(new Runnable() {
      @Override public void run() {
        try {
          prepareAssets();
          final PipelineResult pr = runPipeline(prompt, "none", DEFAULT_MAX_NEW);
          writePipelineEvidence("ui_last", "pipeline", prompt, "none", pr);
          ui.post(new Runnable() { @Override public void run() { setBusy(false); showPipelineResult(pr, "none"); }});
        } catch (Exception e) {
          Log.e(TAG, "pipeline failed", e);
          failUi("生成失败: " + e);
        }
      }
    });
  }

  void onSelfcheck() {
    if (isBusy()) return;
    setBusy(true);
    setStatus("自检中…");
    exec.execute(new Runnable() {
      @Override public void run() {
        try {
          prepareAssets();
          final JSONObject sc = runSelfcheck();
          writeSelfcheckEvidence("ui_selfcheck", sc, "");
          final String text = formatSelfcheck(sc);
          boolean ok = sc.optBoolean("ok", false);
          ui.post(new Runnable() { @Override public void run() {
            setBusy(false);
            addBubble("自检", text, "H5-R v2 + H5-S v2 + H5-O v3 + libh2cli.so（端侧）", false, !ok);
            setStatus("自检 " + (ok ? "通过" : "未通过") + " " + sc.optInt("checks_passed") + "/" + sc.optInt("checks_total"));
          }});
        } catch (Exception e) {
          Log.e(TAG, "selfcheck failed", e);
          failUi("自检失败: " + e);
        }
      }
    });
  }

  void failUi(final String msg) {
    ui.post(new Runnable() { @Override public void run() {
      setBusy(false);
      addBubble("系统", msg, null, false, true);
      setStatus("失败");
    }});
  }

  // ------------------------------------------------------------------ assets
  void prepareAssets() throws Exception {
    if (assetsReady) return;
    File marker = new File(baseDir, MARKER);
    String[] assets = { MODEL_ASSET, S_ASSET, R_ASSET, ITOS_ASSET };
    boolean all = marker.exists();
    for (String a : assets) if (!new File(baseDir, a).exists()) all = false;
    if (all) { assetsReady = true; return; }
    AssetManager am = getAssets();
    setStatus("首次启动：复制 H5-O / H5-R / H5-S 到应用私有目录…");
    for (int i = 0; i < assets.length; i++) {
      File dst = new File(baseDir, assets[i]);
      File parent = dst.getParentFile();
      if (!parent.exists()) parent.mkdirs();
      File tmp = new File(dst.getAbsolutePath() + ".tmp");
      InputStream in = am.open(assets[i]);
      OutputStream out = new FileOutputStream(tmp);
      byte[] buf = new byte[1 << 20];
      int n; long total = 0;
      while ((n = in.read(buf)) > 0) { out.write(buf, 0, n); total += n; }
      out.flush(); out.close(); in.close();
      if (dst.exists()) dst.delete();
      if (!tmp.renameTo(dst)) throw new Exception("rename failed " + dst);
      Log.i(TAG, "asset copied " + assets[i] + " bytes=" + total);
      setStatus("已复制 " + assets[i] + " (" + (total / 1048576) + " MB)");
    }
    FileOutputStream mo = new FileOutputStream(marker);
    mo.write("h5 v2 assets ok: h5_o + h5_s + h5_r + itos\n".getBytes(StandardCharsets.UTF_8));
    mo.close();
    assetsReady = true;
  }

  void ensureModels() throws Exception {
    if (modelsReady) return;
    h5s = H5S.load(file("models/" + S_BIN));
    h5r = H5R.load(file("models/" + R_BIN), file("models/" + R_ITOS));
    modelsReady = true;
    Log.i(TAG, "models loaded: H5-S + H5-R");
  }

  // ------------------------------------------------------------------ CLI
  static class CliResult { int exit; long ms; String text; JSONObject json; }

  String lib(String name) { return new File(nativeDir, name).getAbsolutePath(); }
  String file(String rel) { return new File(baseDir, rel).getAbsolutePath(); }

  CliResult runCmd(List<String> args, long timeoutSec) throws Exception {
    List<String> cmd = new ArrayList<String>();
    cmd.add(lib("libh2cli.so"));
    cmd.addAll(args);
    long t0 = System.currentTimeMillis();
    ProcessBuilder pb = new ProcessBuilder(cmd);
    pb.directory(baseDir);
    pb.redirectErrorStream(true);
    final Process p = pb.start();
    final StringBuilder sb = new StringBuilder();
    Thread reader = new Thread(new Runnable() {
      @Override public void run() {
        try {
          BufferedReader br = new BufferedReader(new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8));
          String line; while ((line = br.readLine()) != null) { sb.append(line).append('\n'); }
        } catch (Exception ignored) {}
      }
    });
    reader.start();
    boolean done = p.waitFor(timeoutSec, TimeUnit.SECONDS);
    if (!done) { p.destroy(); reader.join(1000); throw new Exception("timeout after " + timeoutSec + "s"); }
    reader.join(2000);
    CliResult r = new CliResult();
    r.exit = p.exitValue();
    r.ms = System.currentTimeMillis() - t0;
    r.text = sb.toString().trim();
    Log.i(TAG, "cmd exit=" + r.exit + " ms=" + r.ms + " args=" + args);
    int a = r.text.indexOf('{'), b = r.text.lastIndexOf('}');
    if (a >= 0 && b > a) {
      try { r.json = new JSONObject(r.text.substring(a, b + 1)); } catch (Exception e) { Log.w(TAG, "json parse failed: " + e); }
    }
    return r;
  }

  /** H5-O v3 is a pure [STATE] formatter: no H3 memory/context flags, no index. */
  CliResult runH5O(String fullPrompt, int maxNew) throws Exception {
    List<String> a = new ArrayList<String>();
    a.add("-llm-model"); a.add(file("models/" + MODEL));
    a.add("-no-mem-context");
    a.add("-prompt"); a.add(fullPrompt);
    a.add("-max-new"); a.add(String.valueOf(maxNew));
    a.add("-threads"); a.add("2");
    a.add("-json");
    return runCmd(a, 300);
  }

  CliResult runNativeSelfcheck() throws Exception {
    List<String> a = new ArrayList<String>();
    a.add("-selfcheck");
    a.add("-llm-model"); a.add(file("models/" + MODEL));
    a.add("-json");
    return runCmd(a, 120);
  }

  // ------------------------------------------------------------------ state JSON (H5-O v3 schema)
  static String jsonEsc(String s) {
    if (s == null) return "";
    StringBuilder sb = new StringBuilder();
    for (int i = 0; i < s.length(); i++) {
      char c = s.charAt(i);
      if (c == '"' || c == '\\') sb.append('\\').append(c);
      else if (c == '\n') sb.append("\\n");
      else if (c == '\r') sb.append("\\r");
      else if (c == '\t') sb.append("\\t");
      else if (c < 32) sb.append(String.format("\\u%04x", (int) c));
      else sb.append(c);
    }
    return sb.toString();
  }

  static String countState(String text, char target, int answer, boolean verified) {
    return "{\"task\":\"count_char\",\"text\":\"" + jsonEsc(text) + "\",\"target\":\"" + jsonEsc(String.valueOf(target)) + "\",\"answer\":" + answer + ",\"verified\":" + verified + "}";
  }

  static String registerState(String task, int[] init, int[][] prog, int[] regs, boolean verified) {
    StringBuilder sb = new StringBuilder();
    sb.append("{\"task\":\"").append(task).append("\",\"init\":[");
    for (int i = 0; i < init.length; i++) { if (i > 0) sb.append(','); sb.append(init[i]); }
    sb.append("],\"program\":[");
    for (int i = 0; i < prog.length; i++) {
      if (i > 0) sb.append(',');
      sb.append("[\"").append(OP_NAMES[prog[i][0]]).append("\",").append(prog[i][1]).append(',').append(prog[i][2]).append(']');
    }
    sb.append("],\"registers\":[");
    for (int i = 0; i < regs.length; i++) { if (i > 0) sb.append(','); sb.append(regs[i]); }
    sb.append("],\"answer\":").append(regs[0]).append(",\"verified\":").append(verified).append('}');
    return sb.toString();
  }

  // ------------------------------------------------------------------ pipeline
  static class PipelineResult {
    String prompt; String ablation = "none";
    int[] srcIds; int[] routeTokens; H5R.Route route; boolean routeOff;
    String gate = ""; boolean onDomain;
    boolean h5sRan = false, h5oRan = false;
    String abstainReason = "";
    int countAnswer = -1; int countTruth = -1; int[] regs; int[] truthRegs;
    String stateTask = ""; String stateJson = "";
    int h5sMs; int h5rMs;
    CliResult h5o;
    String guard = "none";
    boolean fallback = false;
    String finalText = "";
    String error = "";
    String h5oQuestion = "";
  }

  static boolean hasDigit(String s) { for (int i = 0; i < s.length(); i++) { char c = s.charAt(i); if (c >= '0' && c <= '9') return true; } return false; }

  /** Arithmetic/register prompts must carry digit(s) and register/mod-16/arithmetic cues (tightened; no generic chat words). */
  static boolean looksArithmetic(String prompt) {
    if (prompt == null || !hasDigit(prompt)) return false;
    String low = prompt.toLowerCase(Locale.ROOT);
    String[] cues = {"r0", "r1", "r2", "register", "寄存器", "模 16", "模16", "mod 16", "mod16", "modulo 16",
        "加上", "减去", "异或", "add ", "subtract", "xor", "初值", "初始", "执行", "apply"};
    for (String c : cues) if (low.contains(c)) return true;
    return false;
  }

  static int[] simulateRegister(int[] init, int[][] prog) {
    int[] r = new int[8];
    for (int i = 0; i < 8; i++) r[i] = init[i] & 15;
    for (int[] p : prog) {
      int op = p[0], tg = p[1], ag = p[2] & 15;
      if (op == 0) r[tg] = ag;
      else if (op == 1) r[tg] = (r[tg] + ag) & 15;
      else if (op == 2) r[tg] = (r[tg] ^ ag) & 15;
      else if (op == 3) r[tg] = (r[tg] - ag) & 15;
    }
    return r;
  }

  static int countExact(String text, char target) {
    int c = 0; for (int i = 0; i < text.length(); i++) if (text.charAt(i) == target) c++; return c;
  }

  static boolean looksDegenerate(String t) {
    if (t == null) return true;
    String s = t.trim();
    if (s.isEmpty()) return true;
    int n = s.length(), maxRun = 1, run = 1;
    boolean hasContent = false;
    boolean[] seen = new boolean[65536]; int distinct = 0;
    for (int i = 0; i < n; i++) {
      char c = s.charAt(i);
      if (Character.isLetterOrDigit(c) || (c >= 0x4e00 && c <= 0x9fff)) hasContent = true;
      if (!seen[c]) { seen[c] = true; distinct++; }
      if (i > 0 && c == s.charAt(i - 1)) { run++; if (run > maxRun) maxRun = run; } else run = 1;
    }
    if (!hasContent) return true;
    if (maxRun >= 8) return true;
    if (n >= 24 && distinct <= 5) return true;
    return false;
  }

  static boolean hasCountCue(String prompt) {
    String low = prompt.toLowerCase(Locale.ROOT);
    String[] cues = {"how many", "how often", "count", "number of", "occurrences", "frequency", "how many times",
        "几个", "多少", "几次", "次数", "统计", "数一数", "数出", "数一下", "数量", "频率", "一共出现", "出现了", "共有"};
    for (String c : cues) if (low.contains(c)) return true;
    return false;
  }

  static boolean hasDigitCue(String prompt) {
    String low = prompt.toLowerCase(Locale.ROOT);
    String[] cues = {"数字", "digit", "digits", "numeric", "number of digits", "numbers in"};
    for (String c : cues) if (low.contains(c)) return true;
    return false;
  }

  static boolean isAsciiAlnum(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
  }

  /** True iff text occurs in prompt as a whole token (not a substring of a longer latin/digit run). */
  static boolean wordBounded(String prompt, String text) {
    if (prompt == null || text == null || text.isEmpty()) return false;
    int from = 0;
    while (true) {
      int idx = prompt.indexOf(text, from);
      if (idx < 0) return false;
      boolean leftOk = idx == 0 || !isAsciiAlnum(prompt.charAt(idx - 1));
      int end = idx + text.length();
      boolean rightOk = end >= prompt.length() || !isAsciiAlnum(prompt.charAt(end));
      if (leftOk && rightOk) return true;
      from = idx + 1;
    }
  }

  /** Returns null if count route is acceptable; otherwise a short reject reason (never calls H5-S/H5-O on reject). */
  static String countRouteRejectReason(H5R.Route r, String prompt) {
    if (r == null || !"count_char".equals(r.task) || r.text == null) return "invalid_count_route";
    String t = r.text;
    if (t.length() < 2 || t.length() > 32) return "invalid_text_length";
    boolean alnum = false;
    for (int i = 0; i < t.length(); i++) {
      char c = t.charAt(i);
      if (c < 32 || c > 126) return "invalid_text_chars";
      if (Character.isLetterOrDigit(c)) alnum = true;
    }
    if (!alnum) return "invalid_text";
    if (Character.isDigit(r.target)) return "digit_count_unsupported";
    if (!Character.isLetter(r.target)) return "invalid_target";
    if (hasDigitCue(prompt)) return "digit_count_unsupported";
    if (!wordBounded(prompt, t)) return "route_text_not_whole_word_in_prompt";
    if (!prompt.contains(String.valueOf(r.target))) return "target_not_in_prompt";
    if (!hasCountCue(prompt)) return "no_count_cue";
    return null;
  }

  static boolean validCountRoute(H5R.Route r, String prompt) { return countRouteRejectReason(r, prompt) == null; }

  PipelineResult runPipeline(String question, String ablation, int maxNew) throws Exception {
    ensureModels();
    PipelineResult pr = new PipelineResult();
    pr.prompt = question;
    pr.ablation = (ablation == null || ablation.isEmpty()) ? "none" : ablation;
    if (!"h5s_off".equals(pr.ablation) && !"route_off".equals(pr.ablation)) pr.ablation = "none";
    long tAll = System.currentTimeMillis();
    // ---- 1) H5-R router (on-device, pure Java) + route gate
    if (!"route_off".equals(pr.ablation)) {
      long tr = System.currentTimeMillis();
      pr.srcIds = h5r.tokenize(question);
      pr.routeTokens = h5r.generate(pr.srcIds);
      pr.route = H5R.decodeRoute(pr.routeTokens);
      pr.h5rMs = (int) (System.currentTimeMillis() - tr);
      if (pr.route != null) {
        if ("count_char".equals(pr.route.task)) {
          String reason = countRouteRejectReason(pr.route, question);
          pr.onDomain = reason == null;
          pr.gate = pr.onDomain ? "count_char: valid route (whole-word text + letter target + count cue)" : "count_char: rejected (" + reason + ")";
          if (!pr.onDomain) pr.abstainReason = reason;
        } else if ("register".equals(pr.route.task)) {
          pr.onDomain = looksArithmetic(question);
          pr.gate = pr.onDomain ? "register: arithmetic/mod-16 prompt" : "register: rejected (not an arithmetic/mod-16 prompt)";
          if (!pr.onDomain) pr.abstainReason = "not_arithmetic_or_register_prompt";
        } else {
          pr.gate = "route: unsupported task";
          pr.abstainReason = "unsupported_route_task";
        }
      } else {
        pr.gate = "route decode failed";
        pr.abstainReason = "route_decode_failed";
      }
    } else {
      pr.routeOff = true; pr.gate = "route_off ablation"; pr.abstainReason = "route_off";
    }
    // ---- 2) H5-S state computation (ONLY when gate accepts)
    boolean domain = pr.onDomain && !pr.routeOff;
    if (domain) {
      long ts = System.currentTimeMillis();
      int mode = "h5s_off".equals(pr.ablation) ? H5S.MODE_STATE_ZERO : H5S.MODE_FULL;
      boolean verified;
      if ("count_char".equals(pr.route.task)) {
        pr.countAnswer = h5s.countChar(pr.route.text, pr.route.target, mode);
        pr.countTruth = countExact(pr.route.text, pr.route.target);
        verified = pr.countAnswer == pr.countTruth;
        pr.stateTask = "count_char";
        pr.stateJson = countState(pr.route.text, pr.route.target, pr.countAnswer, verified);
      } else {
        pr.regs = h5s.register(pr.route.init, pr.route.program, mode);
        pr.truthRegs = simulateRegister(pr.route.init, pr.route.program);
        verified = Arrays.equals(pr.regs, pr.truthRegs);
        pr.stateTask = looksArithmetic(question) ? "arith" : "register";
        pr.stateJson = registerState(pr.stateTask, pr.route.init, pr.route.program, pr.regs, verified);
      }
      pr.h5sRan = true;
      pr.h5sMs = (int) (System.currentTimeMillis() - ts);
      if (!verified && !"h5s_off".equals(pr.ablation)) {
        // Never let H5-O verbalize a state that failed the exact verifier: abstain locally.
        domain = false; pr.abstainReason = "h5s_verification_failed"; pr.gate = pr.gate + " -> H5-S verification failed";
      }
    }
    // ---- 3) H5-O formatter: ONLY accepted count_char/register/arith [STATE]; never chat/abstain, never bare prompt
    if (domain) {
      pr.onDomain = true;
      pr.h5oQuestion = question;
      String h5oPrompt = "[STATE]" + pr.stateJson + "[/STATE]\n" + question;
      pr.h5o = runH5O(h5oPrompt, maxNew);
      pr.h5oRan = true;
      JSONObject j = pr.h5o.json;
      boolean ok = j != null && j.optBoolean("ok", false);
      String text = ok ? j.optString("text", "") : "";
      pr.error = ok ? "" : ("h5o failed exit=" + pr.h5o.exit + (j != null ? " " + j.optString("error", "") : ""));
      if (!ok || looksDegenerate(text)) {
        pr.guard = ok ? "degenerate_output_detected" : "h5o_failed";
        pr.fallback = true; pr.finalText = LOCAL_UNKNOWN;
      } else {
        pr.guard = "none"; pr.finalText = text;
      }
    } else {
      pr.onDomain = false;
      pr.stateTask = "abstain";
      if (pr.abstainReason == null || pr.abstainReason.isEmpty()) pr.abstainReason = pr.routeOff ? "route_off" : "gate_rejected";
      pr.stateJson = "{\"task\":\"abstain\",\"reason\":\"" + jsonEsc(pr.abstainReason) + "\",\"verified\":false}";
      pr.finalText = LOCAL_UNKNOWN;
      pr.guard = "none"; pr.fallback = false;
      pr.h5o = null; pr.h5oRan = false; pr.h5oQuestion = "";
    }
    Log.i(TAG, "pipeline done ablation=" + pr.ablation + " route=" + (pr.route != null ? pr.route.toStr() : "null") + " gate=" + pr.gate + " state=" + pr.stateJson + " h5sRan=" + pr.h5sRan + " h5oRan=" + pr.h5oRan + " ms=" + (System.currentTimeMillis() - tAll));
    return pr;
  }

  // ------------------------------------------------------------------ selfcheck
  JSONObject runSelfcheck() throws Exception {
    ensureModels();
    JSONArray checks = new JSONArray();
    int pass = 0;
    // 1) H5-S count strawberry/r
    int ans = h5s.countChar("strawberry", 'r', H5S.MODE_FULL);
    boolean c1 = ans == 3;
    checks.put(check("h5s_count_strawberry_r", c1, "H5-S count(strawberry,r)=" + ans + " expected 3"));
    // 2) H5-R route for strawberry
    String q1 = "How many r are in strawberry?";
    H5R.Route r1 = H5R.decodeRoute(h5r.generate(h5r.tokenize(q1)));
    String s1 = r1 != null ? r1.toStr() : "null";
    boolean c2 = "count_char|strawberry|r".equals(s1);
    checks.put(check("h5r_route_strawberry", c2, "route(\"" + q1 + "\")=" + s1 + " expected count_char|strawberry|r"));
    // 3) H5-S register 7+5 mod 16
    int[] regs = h5s.register(new int[]{0,0,0,0,0,0,0,0}, new int[][]{{0,0,7},{1,0,5}}, H5S.MODE_FULL);
    boolean c3 = regs != null && regs[0] == 12;
    checks.put(check("h5s_register_7plus5_mod16", c3, "H5-S regs=" + Arrays.toString(regs) + " expected r0=12"));
    // 4) H5-R route for arithmetic prompt
    String q2 = "初始时 R0=3，其他寄存器都是 0。依次执行：加上 4。求 R0 的值（模 16）。";
    H5R.Route r2 = H5R.decodeRoute(h5r.generate(h5r.tokenize(q2)));
    boolean c4 = r2 != null && "register".equals(r2.task) && r2.init != null && r2.program != null && looksArithmetic(q2);
    String s2 = r2 != null ? r2.toStr() : "null";
    checks.put(check("h5r_route_arith_mod16", c4, "route(\"" + q2 + "\")=" + s2));
    // 5) native runtime selfcheck (H5-O v3.2 model load only, no memory index, no inference)
    CliResult nc = runNativeSelfcheck();
    boolean c5 = nc.json != null && nc.json.optBoolean("ok", false);
    checks.put(check("h2cli_selfcheck_h5o_only", c5, "exit=" + nc.exit + " checks=" + (nc.json != null ? nc.json.optInt("checks_passed") + "/" + nc.json.optInt("checks_total") : "?")));
    // 6) H5-O formats [STATE] strawberry=3 correctly (the only kind of prompt H5-O receives)
    String st = countState("strawberry", 'r', 3, true);
    String q3 = "草莓里有几个字母 r？";
    CliResult oc = runH5O("[STATE]" + st + "[/STATE]\n" + q3, 96);
    String ot = oc.json != null ? oc.json.optString("text", "") : "";
    boolean c6 = oc.json != null && oc.json.optBoolean("ok", false) && ot.contains("3") && !looksDegenerate(ot);
    checks.put(check("h5o_formats_state_strawberry_3", c6, "H5-O text=" + ot));
    // 7) digit counting must be rejected by the gate (H5-S/H5-O never run)
    H5R.Route rr = new H5R.Route(); rr.task = "count_char"; rr.text = "1+"; rr.target = '1';
    String dq = "1+13有几个数字";
    String dreason = countRouteRejectReason(rr, dq);
    boolean c7 = !validCountRoute(rr, dq) && "digit_count_unsupported".equals(dreason);
    checks.put(check("gate_rejects_digit_count", c7, "reason=" + dreason + " (digit counting unsupported, must abstain)"));
    // 8) out-of-domain (capability / code) must be rejected by the gate
    String[] ood = {"展示你的能力", "编写GO语言微服务"};
    boolean c8 = true; StringBuilder od = new StringBuilder();
    for (String q : ood) {
      H5R.Route ro = H5R.decodeRoute(h5r.generate(h5r.tokenize(q)));
      boolean rejected = ro == null || !("register".equals(ro.task) && looksArithmetic(q));
      c8 = c8 && rejected; od.append(q).append("->").append(ro != null ? ro.toStr() : "null").append("; ");
    }
    checks.put(check("gate_rejects_ood_capability_code", c8, od.toString()));
    for (int i = 0; i < checks.length(); i++) if (checks.getJSONObject(i).optBoolean("ok", false)) pass++;
    JSONObject out = new JSONObject();
    out.put("app", "H5-Chat narrow-preview");
    out.put("ok", pass == checks.length());
    out.put("checks_passed", pass); out.put("checks_total", checks.length());
    out.put("checks", checks);
    out.put("h5s", "pure-java H5-S v2 seed1 full 10.24M (645,249 params, state core)");
    out.put("h5r", "pure-java H5-R v2 primary final (2+2 transformer + copy head, 839,553 params)");
    out.put("h5o", "Go libh2cli.so + H5-O v3.2 [STATE] formatter; called ONLY for accepted count_char/register/arith [STATE]; -no-mem-context; no H5-M index bundled");
    out.put("native_selfcheck", nc.json != null ? nc.json : JSONObject.NULL);
    return out;
  }

  static JSONObject check(String name, boolean ok, String detail) throws Exception {
    JSONObject o = new JSONObject(); o.put("name", name); o.put("ok", ok); o.put("detail", detail); return o;
  }

  static String formatSelfcheck(JSONObject sc) {
    StringBuilder sb = new StringBuilder();
    sb.append(sc.optBoolean("ok") ? "通过" : "未通过").append("：").append(sc.optInt("checks_passed")).append("/").append(sc.optInt("checks_total")).append(" 项检查");
    sb.append("\nH5-R: ").append(sc.optString("h5r"));
    sb.append("\nH5-S: ").append(sc.optString("h5s"));
    sb.append("\nH5-O: ").append(sc.optString("h5o"));
    JSONArray cs = sc.optJSONArray("checks");
    if (cs != null) for (int i = 0; i < cs.length(); i++) {
      JSONObject c = cs.optJSONObject(i);
      sb.append("\n").append(c.optBoolean("ok") ? "✓ " : "✗ ").append(c.optString("name")).append(" — ").append(c.optString("detail"));
    }
    return sb.toString();
  }

  // ------------------------------------------------------------------ results
  String pipelineMeta(PipelineResult pr) {
    StringBuilder sb = new StringBuilder("narrow-preview");
    if (!"none".equals(pr.ablation)) sb.append(" · 消融=").append(pr.ablation);
    if (pr.route != null) sb.append(" · H5-R: ").append(pr.route.toStr());
    else if (pr.routeOff) sb.append(" · H5-R: off");
    else sb.append(" · H5-R: 无有效路由");
    if ("abstain".equals(pr.stateTask)) {
      sb.append(" · 闸门: ").append(pr.gate).append(" · H5-S: 未运行 · H5-O: 未调用 · 本地安全回答");
      return sb.toString();
    }
    if ("count_char".equals(pr.stateTask)) sb.append(" · H5-S: count=").append(pr.countAnswer).append(pr.countAnswer == pr.countTruth ? " ✓" : " ✗(truth=" + pr.countTruth + ")");
    else sb.append(" · H5-S: r0=").append(pr.regs != null ? pr.regs[0] : "?").append(pr.regs != null && Arrays.equals(pr.regs, pr.truthRegs) ? " ✓" : " ✗");
    if (pr.h5o != null) {
      JSONObject j = pr.h5o.json;
      sb.append(" · H5-O: ").append(j != null ? j.optInt("n_generated", 0) + " tok / " + j.optString("finish_reason", "?") : ("exit=" + pr.h5o.exit));
    }
    if (pr.fallback) sb.append(" · H5-O 输出异常，已回退本地『不知道』");
    return sb.toString();
  }

  void showPipelineResult(PipelineResult pr, String mode) {
    boolean abstain = "abstain".equals(pr.stateTask);
    String text = pr.finalText;
    if (text == null || text.isEmpty()) text = "（空输出）";
    String meta = pipelineMeta(pr);
    boolean err = !abstain && (pr.h5o == null || pr.h5o.json == null || !pr.h5o.json.optBoolean("ok", false));
    addBubble(abstain ? "本地" : "H5-O", text, meta, false, err);
    addSystem("状态: " + pr.stateJson + (abstain ? "\n(路由闸门拒绝/域外：H5-S 与 H5-O 均未调用，本地回答『不知道』)" : ""));
    setStatus("完成 · state=" + pr.stateTask + " · H5-R " + pr.h5rMs + " ms" + (pr.h5sRan ? " · H5-S " + pr.h5sMs + " ms" : " · H5-S 未运行") + (pr.h5oRan ? " · H5-O " + (pr.h5o != null ? pr.h5o.ms : 0) + " ms" : " · H5-O 未调用"));
  }

  // ------------------------------------------------------------------ autorun (automated evidence)
  void runAutorun(String mode, String tag, String prompt, String ablation, int maxNew) throws Exception {
    if ("selfcheck".equals(mode)) {
      JSONObject sc = runSelfcheck();
      writeSelfcheckEvidence(tag, sc, "");
      final String text = formatSelfcheck(sc);
      final boolean ok = sc.optBoolean("ok", false);
      ui.post(new Runnable() { @Override public void run() {
        addBubble("自检", text, "H5-R + H5-S + H5-O（narrow-preview）", false, !ok);
      }});
      Log.i(TAG, "autorun selfcheck done tag=" + tag + " ok=" + ok);
      return;
    }
    final PipelineResult pr = runPipeline(prompt, ablation, maxNew);
    writePipelineEvidence(tag, mode, prompt, ablation, pr);
    final String fp = prompt; final String fmode = mode; final String fab = ablation;
    ui.post(new Runnable() { @Override public void run() {
      addBubble("你", fp, fab != null && !"none".equals(fab) ? "autorun · " + fab : "autorun", true, false);
      showPipelineResult(pr, fmode);
    }});
    Log.i(TAG, "autorun done tag=" + tag + " mode=" + mode + " ablation=" + ablation + " route=" + (pr.route != null ? pr.route.toStr() : "null") + " state=" + pr.stateJson);
  }

  JSONObject pipelineToJson(PipelineResult pr) throws Exception {
    JSONObject o = new JSONObject();
    o.put("prompt", pr.prompt);
    o.put("ablation", pr.ablation);
    o.put("routeOff", pr.routeOff);
    o.put("src_ids", pr.srcIds != null ? new JSONArray(pr.srcIds) : JSONObject.NULL);
    o.put("route_tokens", pr.routeTokens != null ? new JSONArray(pr.routeTokens) : JSONObject.NULL);
    o.put("route", pr.route != null ? pr.route.toStr() : JSONObject.NULL);
    o.put("route_task", pr.route != null ? pr.route.task : JSONObject.NULL);
    o.put("gate", pr.gate);
    o.put("h5o_question", pr.h5oQuestion);
    o.put("h5s_ran", pr.h5sRan);
    o.put("h5o_called", pr.h5oRan);
    o.put("abstain_reason", pr.abstainReason);
    o.put("local_safe_text", LOCAL_UNKNOWN);
    o.put("error", pr.error);
    o.put("on_domain", pr.onDomain);
    o.put("state_task", pr.stateTask);
    o.put("state_json", pr.stateJson);
    o.put("h5s_count_answer", pr.countAnswer);
    o.put("h5s_count_truth", pr.countTruth);
    o.put("h5s_registers", pr.regs != null ? new JSONArray(pr.regs) : JSONObject.NULL);
    o.put("h5s_truth_registers", pr.truthRegs != null ? new JSONArray(pr.truthRegs) : JSONObject.NULL);
    o.put("h5s_ms", pr.h5sMs);
    o.put("h5r_ms", pr.h5rMs);
    o.put("guard", pr.guard);
    o.put("fallback", pr.fallback);
    o.put("final_text", pr.finalText);
    int exit = pr.h5o != null ? pr.h5o.exit : -1;
    long ms = pr.h5o != null ? pr.h5o.ms : 0;
    o.put("h5o_exit", exit);
    o.put("h5o_ms", ms);
    o.put("h5o", pr.h5o != null && pr.h5o.json != null ? pr.h5o.json : JSONObject.NULL);
    return o;
  }

  void writePipelineEvidence(String tag, String mode, String prompt, String ablation, PipelineResult pr) {
    try {
      if (extDir == null) extDir = new File(baseDir, "ext");
      if (!extDir.exists()) extDir.mkdirs();
      JSONObject rec = new JSONObject();
      rec.put("app", "H5-Chat narrow-preview");
      rec.put("tag", tag); rec.put("mode", mode);
      rec.put("nativeDir", nativeDir); rec.put("filesDir", baseDir.getAbsolutePath());
      rec.put("pipeline", pipelineToJson(pr));
      FileOutputStream fo = new FileOutputStream(new File(extDir, "result_" + tag + ".json"));
      fo.write(rec.toString(2).getBytes(StandardCharsets.UTF_8)); fo.close();
      FileOutputStream ro = new FileOutputStream(new File(extDir, "raw_" + tag + ".txt"));
      ro.write((pr.h5o != null ? pr.h5o.text : "").getBytes(StandardCharsets.UTF_8)); ro.close();
      FileOutputStream done = new FileOutputStream(new File(extDir, "result_" + tag + ".done"));
      done.write("ok\n".getBytes(StandardCharsets.UTF_8)); done.close();
    } catch (Exception e) { Log.e(TAG, "writePipelineEvidence failed", e); }
  }

  void writeSelfcheckEvidence(String tag, JSONObject sc, String raw) {
    try {
      if (extDir == null) extDir = new File(baseDir, "ext");
      if (!extDir.exists()) extDir.mkdirs();
      JSONObject rec = new JSONObject();
      rec.put("app", "H5-Chat narrow-preview");
      rec.put("tag", tag); rec.put("mode", "selfcheck");
      rec.put("nativeDir", nativeDir); rec.put("filesDir", baseDir.getAbsolutePath());
      rec.put("selfcheck", sc);
      FileOutputStream fo = new FileOutputStream(new File(extDir, "result_" + tag + ".json"));
      fo.write(rec.toString(2).getBytes(StandardCharsets.UTF_8)); fo.close();
      FileOutputStream ro = new FileOutputStream(new File(extDir, "raw_" + tag + ".txt"));
      ro.write(formatSelfcheck(sc).getBytes(StandardCharsets.UTF_8)); ro.close();
      FileOutputStream done = new FileOutputStream(new File(extDir, "result_" + tag + ".done"));
      done.write("ok\n".getBytes(StandardCharsets.UTF_8)); done.close();
    } catch (Exception e) { Log.e(TAG, "writeSelfcheckEvidence failed", e); }
  }

  void setStatus(final String s) {
    Log.i(TAG, s);
    ui.post(new Runnable() { @Override public void run() { if (status != null) status.setText(s); } });
  }
}
