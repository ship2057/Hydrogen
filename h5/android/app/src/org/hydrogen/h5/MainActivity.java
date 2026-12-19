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
import android.widget.CheckBox;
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
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

/**
 * Hydrogen H5 Chat (Preview) Android shell.
 * Offline, zero-permission chat UI over the bundled Go runtime libh2cli.so (H3 end-side runtime, unmodified;
 * h2cli executes the NEW H5-O language model h5_o.h2m only). Retrieval uses the H3 RAG/BM25 index as the
 * "H5-M baseline". H5-R router and H5-S state core are host-only and are NOT part of this APK.
 * Zero permissions, no INTERNET, no network APIs. Assets are copied to filesDir on first run; the native
 * PIE executable is run from nativeLibraryDir (extractNativeLibs=true).
 */
public class MainActivity extends Activity {
  static final String TAG = "HydrogenH5";
  static final String MODEL = "h5_o.h2m";
  static final String INDEX = "h5m_baseline_h3_rag.h2mi";
  static final String MODEL_ASSET = "models/" + MODEL;
  static final String INDEX_ASSET = "memory/" + INDEX;
  static final String MARKER = "h5_assets_v1.ok";
  static final int CTX_HITS = 3;
  static final int CTX_CHARS = 600;
  static final int DEFAULT_MAX_NEW = 160;
  static final double REP_PENALTY = 1.0; // greedy defaults; repetition penalty off unless H5-O calls for it
  static final int NO_REPEAT_NGRAM = 0;
  static final String STOP_STRINGS = ""; // JSON array or comma list; empty = off
  static final String CONTEXT_TEMPLATE = ""; // empty = h2cli default H3 RAG contract
  static final String APP_TITLE = "Hydrogen H5 Chat";
  static final String BADGE = "Preview 预览版 · 离线 · 零权限 · 无 INTERNET · CPU（2 线程）";
  static final String NOTE = "H5-O 语言头（从零训练，新权重，无 H3/H4 权重）｜H5-M baseline = H3 RAG/BM25 index (not new H5-M)｜H5-R / H5-S 仅主机端，未接入 APK｜回答可能不准确，仅供预览";
  static final int C_USER_BG = Color.rgb(214, 230, 255);
  static final int C_ASST_BG = Color.rgb(241, 243, 245);
  static final int C_ERR_BG = Color.rgb(253, 232, 232);
  static final int C_USER_LABEL = Color.rgb(30, 80, 150);
  static final int C_ASST_LABEL = Color.rgb(70, 110, 90);

  EditText input;
  TextView status;
  LinearLayout chatBox;
  ScrollView chatScroll;
  Button btnSend, btnSelf, btnClear;
  CheckBox ragBox;
  File baseDir;
  File extDir;
  String nativeDir;
  boolean assetsReady = false;
  boolean busy = false;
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
    addBubble("H5-O", "你好，我是 Hydrogen H5 Chat（Preview 预览版）。我运行在你的设备本地，不联网、不申请任何权限。给我发一条消息开始聊天吧。", "从零训练的 H5-O 语言头", false, false);
    final Intent it = getIntent();
    final String autorunPrompt = it != null ? it.getStringExtra("prompt") : null;
    final boolean autorun = it != null && it.getBooleanExtra("autorun", false);
    final String prefill = it != null ? it.getStringExtra("prefill") : null;
    exec.execute(new Runnable() {
      @Override public void run() {
        try {
          prepareAssets();
          setStatus("就绪 · 模型 " + MODEL + " · 索引 " + INDEX + "（RAG 默认开启）");
          if (autorun) {
            String mode = it.getStringExtra("mode");
            if (mode == null) mode = "chat";
            String tag = it.getStringExtra("tag");
            if (tag == null) tag = mode;
            String prompt = autorunPrompt != null ? autorunPrompt : "你好，介绍一下你自己";
            int maxNew = it.getIntExtra("max_new", DEFAULT_MAX_NEW);
            boolean useRag = it.getBooleanExtra("context", it.getBooleanExtra("rag", true));
            runAutorun(mode, tag, prompt, maxNew, useRag);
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
    input.setHint("输入任意问题（自由文本）…");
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
    ragBox = new CheckBox(this);
    ragBox.setText("RAG（H5-M baseline）");
    ragBox.setTextSize(12f);
    ragBox.setChecked(true);
    ctrlRow.addView(ragBox, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
    btnSelf = new Button(this);
    btnSelf.setText("自检");
    btnSelf.setTextSize(12f);
    ctrlRow.addView(btnSelf);
    btnClear = new Button(this);
    btnClear.setText("清空");
    btnClear.setTextSize(12f);
    ctrlRow.addView(btnClear);
    root.addView(ctrlRow);

    btnSend.setOnClickListener(new View.OnClickListener() {
      @Override public void onClick(View v) { onSend(); }
    });
    btnSelf.setOnClickListener(new View.OnClickListener() {
      @Override public void onClick(View v) { onSelfcheck(); }
    });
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

  // ------------------------------------------------------------------ chat bubbles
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

  // ------------------------------------------------------------------ UI actions
  void onSend() {
    if (isBusy()) return;
    final String prompt = input.getText().toString().trim();
    if (prompt.isEmpty()) { setStatus("请输入内容再发送"); return; }
    final boolean useRag = ragBox.isChecked();
    input.setText("");
    addBubble("你", prompt, null, true, false);
    setBusy(true);
    setStatus("生成中…（H5-O 端侧推理，CPU 2 线程）");
    exec.execute(new Runnable() {
      @Override public void run() {
        try {
          prepareAssets();
          final CliResult r = runChat(prompt, DEFAULT_MAX_NEW, useRag);
          writeEvidence("ui_last", "chat", prompt, useRag, r);
          ui.post(new Runnable() { @Override public void run() {
            setBusy(false);
            showChatResult(r, useRag);
          }});
        } catch (Exception e) {
          Log.e(TAG, "chat failed", e);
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
          final CliResult r = runSelfcheck();
          writeEvidence("ui_selfcheck", "selfcheck", "", true, r);
          ui.post(new Runnable() { @Override public void run() {
            setBusy(false);
            showSelfcheckResult(r);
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
    File modelDst = new File(baseDir, MODEL_ASSET);
    File indexDst = new File(baseDir, INDEX_ASSET);
    if (marker.exists() && modelDst.exists() && indexDst.exists()) { assetsReady = true; return; }
    AssetManager am = getAssets();
    setStatus("首次启动：复制 H5-O 模型与 H5-M baseline 索引到应用私有目录…");
    String[] assets = { MODEL_ASSET, INDEX_ASSET };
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
    // remove stale model/index files from earlier dev builds (only current H5-O model is kept)
    cleanDir(new File(baseDir, "models"), MODEL);
    cleanDir(new File(baseDir, "memory"), INDEX);
    FileOutputStream mo = new FileOutputStream(marker);
    mo.write("h5 assets ok: h5_o only\n".getBytes(StandardCharsets.UTF_8));
    mo.close();
    assetsReady = true;
  }

  void cleanDir(File dir, String keep) {
    File[] fs = dir.listFiles();
    if (fs == null) return;
    for (File f : fs) { if (!f.getName().equals(keep)) { try { f.delete(); } catch (Exception ignored) {} } }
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

  CliResult runChat(String prompt, int maxNew, boolean useRag) throws Exception {
    List<String> a = new ArrayList<String>();
    a.add("-llm-model"); a.add(file("models/" + MODEL));
    if (useRag) {
      a.add("-mem-index"); a.add(file("memory/" + INDEX));
      a.add("-context-hits"); a.add(String.valueOf(CTX_HITS));
      a.add("-context-chars"); a.add(String.valueOf(CTX_CHARS));
    } else {
      a.add("-no-mem-context");
    }
    if (!CONTEXT_TEMPLATE.isEmpty()) { a.add("-context-template"); a.add(CONTEXT_TEMPLATE); }
    a.add("-prompt"); a.add(prompt);
    a.add("-max-new"); a.add(String.valueOf(maxNew));
    a.add("-threads"); a.add("2");
    a.add("-repetition-penalty"); a.add(String.format(Locale.US, "%.3f", REP_PENALTY));
    a.add("-no-repeat-ngram"); a.add(String.valueOf(NO_REPEAT_NGRAM));
    if (!STOP_STRINGS.isEmpty()) { a.add("-stop-strings"); a.add(STOP_STRINGS); }
    a.add("-json");
    return runCmd(a, 300);
  }

  CliResult runSelfcheck() throws Exception {
    List<String> a = new ArrayList<String>();
    a.add("-selfcheck");
    a.add("-llm-model"); a.add(file("models/" + MODEL));
    a.add("-mem-index"); a.add(file("memory/" + INDEX));
    a.add("-json");
    return runCmd(a, 120);
  }

  // ------------------------------------------------------------------ results
  String retrievalMeta(JSONObject j, boolean useRag) {
    if (!useRag) return "无 RAG";
    try {
      JSONObject ret = j.optJSONObject("retrieval");
      JSONArray hits = ret != null ? ret.optJSONArray("hits") : null;
      return "RAG hits=" + (hits != null ? hits.length() : 0);
    } catch (Exception e) { return "RAG"; }
  }

  void showChatResult(CliResult r, boolean useRag) {
    JSONObject j = r.json;
    boolean ok = j != null && j.optBoolean("ok", false);
    if (ok) {
      String text = j.optString("text", "");
      if (text.isEmpty()) text = "（空输出）";
      String meta = "Preview · " + j.optInt("n_generated", 0) + " tok · " + String.format(Locale.US, "%.1f", j.optDouble("ms_total", 0) / 1000.0) + " s · "
          + (j.optString("finish_reason", "").isEmpty() ? "?" : j.optString("finish_reason")) + " · " + retrievalMeta(j, useRag);
      addBubble("H5-O", text, meta, false, false);
      setStatus("完成 · exit=" + r.exit + " · wall=" + r.ms + " ms · " + meta);
    } else {
      String err = j != null ? j.optString("error", "") : "";
      if (err.isEmpty()) err = r.text;
      if (err.length() > 600) err = err.substring(0, 600) + " …";
      addBubble("H5-O", "生成失败（exit=" + r.exit + "）：\n" + err, "Preview · 错误", false, true);
      setStatus("生成失败 · exit=" + r.exit + " · wall=" + r.ms + " ms");
    }
  }

  void showSelfcheckResult(CliResult r) {
    JSONObject j = r.json;
    if (j == null) { addBubble("自检", "自检失败（无法解析输出，exit=" + r.exit + "）：\n" + r.text, null, false, true); setStatus("自检失败"); return; }
    int pass = j.optInt("checks_passed", 0), total = j.optInt("checks_total", 0);
    StringBuilder sb = new StringBuilder();
    sb.append(j.optBoolean("ok") ? "通过" : "未通过").append("：").append(pass).append("/").append(total).append(" 项检查");
    sb.append("\nplatform=").append(j.optString("platform", "?")).append("  app=").append(j.optString("app", "?"));
    JSONArray checks = j.optJSONArray("checks");
    if (checks != null) {
      StringBuilder bad = new StringBuilder();
      for (int i = 0; i < checks.length(); i++) {
        JSONObject c = checks.optJSONObject(i);
        if (c != null && !c.optBoolean("ok", false)) bad.append("\n✗ ").append(c.optString("name")).append(": ").append(c.optString("detail"));
      }
      if (bad.length() > 0) sb.append("\n失败项:").append(bad);
    }
    JSONObject m = j.optJSONObject("model");
    if (m != null) {
      sb.append("\nmodel=").append(m.optString("model_name", "?")).append("  params=").append(m.optLong("params", 0));
      sb.append("  sha256=").append(m.optString("model_file_sha256", "?")).append("  family=").append(m.optString("family", "?"));
    }
    JSONObject mem = j.optJSONObject("mem");
    if (mem != null) sb.append("\nindex_sha256=").append(mem.optString("index_sha256", "?"));
    addBubble("自检", sb.toString(), "H3 端侧运行时 libh2cli.so + H5-O 模型 + H5-M baseline 索引", false, !j.optBoolean("ok", false));
    setStatus("自检 " + (j.optBoolean("ok") ? "通过" : "未通过") + " " + pass + "/" + total + " · exit=" + r.exit + " · wall=" + r.ms + " ms");
  }

  // ------------------------------------------------------------------ autorun (automated evidence)
  void runAutorun(String mode, String tag, String prompt, int maxNew, boolean useRag) throws Exception {
    CliResult r;
    if ("selfcheck".equals(mode)) {
      r = runSelfcheck();
      writeEvidence(tag, mode, "", true, r);
      ui.post(new Runnable() { @Override public void run() { showSelfcheckResult(r); } });
    } else {
      r = runChat(prompt, maxNew, useRag);
      writeEvidence(tag, mode, prompt, useRag, r);
      final CliResult fr = r;
      final String fp = prompt;
      ui.post(new Runnable() { @Override public void run() {
        addBubble("你", fp, "autorun", true, false);
        showChatResult(fr, useRag);
      }});
    }
    Log.i(TAG, "autorun done tag=" + tag + " exit=" + r.exit + " ms=" + r.ms);
  }

  void writeEvidence(String tag, String mode, String prompt, boolean useRag, CliResult r) {
    try {
      if (extDir == null) extDir = new File(baseDir, "ext");
      if (!extDir.exists()) extDir.mkdirs();
      JSONObject rec = new JSONObject();
      rec.put("app", "Hydrogen H5 Chat");
      rec.put("tag", tag); rec.put("mode", mode); rec.put("prompt", prompt); rec.put("rag", useRag);
      rec.put("exit", r.exit); rec.put("ms_wall_java", r.ms);
      rec.put("nativeDir", nativeDir); rec.put("filesDir", baseDir.getAbsolutePath());
      rec.put("result", r.json != null ? r.json : JSONObject.NULL);
      FileOutputStream fo = new FileOutputStream(new File(extDir, "result_" + tag + ".json"));
      fo.write(rec.toString(2).getBytes(StandardCharsets.UTF_8)); fo.close();
      FileOutputStream ro = new FileOutputStream(new File(extDir, "raw_" + tag + ".txt"));
      ro.write(r.text.getBytes(StandardCharsets.UTF_8)); ro.close();
      FileOutputStream done = new FileOutputStream(new File(extDir, "result_" + tag + ".done"));
      done.write("ok\n".getBytes(StandardCharsets.UTF_8)); done.close();
    } catch (Exception e) {
      Log.e(TAG, "writeEvidence failed", e);
    }
  }

  void setStatus(final String s) {
    Log.i(TAG, s);
    ui.post(new Runnable() { @Override public void run() { if (status != null) status.setText(s); } });
  }
}
