package org.hydrogen.h2.hotfix3;

import android.app.Activity;
import android.content.Intent;
import android.content.res.AssetManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.InputType;
import android.util.Log;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.EditText;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

/**
 * Hydrogen H2 Android shell.
 * Offline, zero-permission UI over the bundled Go runtime libh2cli.so (h2cli: tiny-LLM + h2mem search +
 * H1 image dispatch) and libh1cli.so (H1 image engine). Models/index are assets copied to filesDir on
 * first run; the native programs are executed from nativeLibraryDir (extractNativeLibs=true).
 * No network APIs are used (no INTERNET permission).
 */
public class MainActivity extends Activity {
  static final String TAG = "HydrogenH2";
  static final String[] ASSET_FILES = {
      "models/tinyllm_hotfix3_balanced.h2m", "models/h1_128.h1m", "memory/h2_hotfixed3_rag_raw.h2mi"
  };
  static final String[] ASSET_SRC = {
      "models/tinyllm_hotfix3_balanced.h2m", "models/h1_128.h1m", "memory/h2_hotfixed3_rag_raw.h2mi"
  };
  static final String MODEL = "tinyllm_hotfix3_balanced.h2m";
  static final String H1MODEL = "h1_128.h1m";
  static final String INDEX = "h2_hotfixed3_rag_raw.h2mi";
  static final String MARKER = "h2_hotfix3_assets_v1.ok";
  static final int CTX_HITS = 3;
  static final int REP_PENALTY_MILLI = 1000; // repetition_penalty = 1.0 (off; update if adopted)
  static final int NO_REPEAT_NGRAM = 0; // 0 = off
  static final String STOP_STRINGS = ""; // JSON/comma; empty = off
  static final boolean CODE_RENAME_DEFAULT = true; // deterministic execution-layer code rename when prompt carries a signature 'def X('; extra code_rename overrides
  static final int CTX_CHARS = 600;

  EditText input;
  TextView status;
  TextView output;
  ImageView image;
  Button btnGen, btnImg, btnSelf;
  File baseDir;
  File extDir;
  String nativeDir;
  boolean assetsReady = false;
  final Handler ui = new Handler(Looper.getMainLooper());
  final ExecutorService exec = Executors.newSingleThreadExecutor();

  @Override
  protected void onCreate(Bundle savedInstanceState) {
    super.onCreate(savedInstanceState);
    baseDir = getFilesDir();
    extDir = getExternalFilesDir(null);
    nativeDir = getApplicationInfo().nativeLibraryDir;
    Log.i(TAG, "onCreate nativeDir=" + nativeDir + " filesDir=" + baseDir + " extDir=" + extDir);
    setContentView(buildUi());
    final Intent it = getIntent();
    final String autorunPrompt = it != null ? it.getStringExtra("prompt") : null;
    final boolean autorun = it != null && it.getBooleanExtra("autorun", false);
    exec.execute(new Runnable() {
      @Override public void run() {
        try {
          prepareAssets();
          setStatus("资源就绪：模型/索引已复制到应用私有目录");
          if (autorun) {
            String mode = it.getStringExtra("mode");
            if (mode == null) mode = "auto";
            String tag = it.getStringExtra("tag");
            if (tag == null) tag = mode;
            String prompt = autorunPrompt != null ? autorunPrompt : "你是谁";
            int maxNew = it.getIntExtra("max_new", 96);
            boolean codeRename = it.getBooleanExtra("code_rename", CODE_RENAME_DEFAULT && looksLikeCodePrompt(prompt));
            boolean useCtx = it.getBooleanExtra("context", true);
            runAutorun(mode, tag, prompt, maxNew, useCtx, codeRename);
          }
        } catch (Exception e) {
          Log.e(TAG, "startup failed", e);
          setStatus("启动失败: " + e);
        }
      }
    });
  }

  View buildUi() {
    LinearLayout root = new LinearLayout(this);
    root.setOrientation(LinearLayout.VERTICAL);
    root.setPadding(28, 28, 28, 28);
    root.setBackgroundColor(Color.WHITE);

    TextView title = new TextView(this);
    title.setText("Hydrogen H2 Hotfix3 · 离线端侧 tiny-LLM + RAG 检索 + 图像派发");
    title.setTextSize(19f);
    title.setTextColor(Color.rgb(20, 60, 120));
    title.setPadding(0, 0, 0, 8);
    root.addView(title);

    TextView badge = new TextView(this);
    badge.setText("离线 · 零权限 · 无 INTERNET · Hotfix3 RAG · 纯 Go 原生 libh2cli.so（LLM+RAG） + libh1cli.so（H1 图像）· CPU（NPU/GPU 未实现）");
    badge.setTextSize(11f);
    badge.setTextColor(Color.rgb(60, 110, 160));
    badge.setPadding(0, 0, 0, 12);
    root.addView(badge);

    input = new EditText(this);
    input.setHint("输入提示词，例如：你是谁 / Introduce yourself / 画一个红色圆形");
    input.setText("你是谁");
    input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE);
    input.setMinLines(1);
    input.setMaxLines(3);
    root.addView(input, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

    LinearLayout row = new LinearLayout(this);
    row.setOrientation(LinearLayout.HORIZONTAL);
    btnGen = new Button(this); btnGen.setText("生成回答 (LLM+检索)");
    btnImg = new Button(this); btnImg.setText("画图 (H1)");
    btnSelf = new Button(this); btnSelf.setText("自检");
    row.addView(btnGen); row.addView(btnImg); row.addView(btnSelf);
    root.addView(row);

    status = new TextView(this);
    status.setText("准备中…");
    status.setTextSize(12f);
    status.setPadding(0, 8, 0, 8);
    root.addView(status);

    ScrollView sv = new ScrollView(this);
    output = new TextView(this);
    output.setTextSize(14f);
    output.setTextColor(Color.rgb(20, 20, 20));
    output.setTextIsSelectable(true);
    sv.addView(output);
    root.addView(sv, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

    image = new ImageView(this);
    image.setAdjustViewBounds(true);
    root.addView(image, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, 360));

    btnGen.setOnClickListener(new View.OnClickListener() {
      @Override public void onClick(View v) { runFromUi("llm"); }
    });
    btnImg.setOnClickListener(new View.OnClickListener() {
      @Override public void onClick(View v) { runFromUi("image"); }
    });
    btnSelf.setOnClickListener(new View.OnClickListener() {
      @Override public void onClick(View v) { runFromUi("selfcheck"); }
    });
    return root;
  }

  void runFromUi(final String mode) {
    final String prompt = input.getText().toString().trim();
    setStatus("运行中: " + mode);
    output.setText("");
    exec.execute(new Runnable() {
      @Override public void run() {
        try {
          prepareAssets();
          if ("selfcheck".equals(mode)) {
            CliResult r = runSelfcheck();
            ui.post(new Runnable() { @Override public void run() {
              status.setText("自检 exit=" + r.exit + " wall=" + r.ms + "ms");
              output.setText(r.text);
            }});
          } else {
            String uiPrompt = prompt.isEmpty() ? "你是谁" : prompt;
            CliResult r = runMode(mode, uiPrompt, 96, true, CODE_RENAME_DEFAULT && looksLikeCodePrompt(uiPrompt));
            showCli(r, mode.equals("image"));
          }
        } catch (Exception e) {
          Log.e(TAG, "run failed", e);
          setStatus("失败: " + e);
        }
      }
    });
  }

  // ------------------------------------------------------------------ assets
  void prepareAssets() throws Exception {
    if (assetsReady) return;
    File marker = new File(baseDir, MARKER);
    if (marker.exists()) { assetsReady = true; return; }
    AssetManager am = getAssets();
    setStatus("首次启动：复制模型与索引到应用私有目录（约 104 MB，请稍候）…");
    for (int i = 0; i < ASSET_FILES.length; i++) {
      File dst = new File(baseDir, ASSET_FILES[i]);
      File parent = dst.getParentFile();
      if (!parent.exists()) parent.mkdirs();
      File tmp = new File(dst.getAbsolutePath() + ".tmp");
      InputStream in = am.open(ASSET_SRC[i]);
      OutputStream out = new FileOutputStream(tmp);
      byte[] buf = new byte[1 << 20];
      int n; long total = 0;
      while ((n = in.read(buf)) > 0) { out.write(buf, 0, n); total += n; }
      out.flush(); out.close(); in.close();
      if (dst.exists()) dst.delete();
      if (!tmp.renameTo(dst)) throw new Exception("rename failed " + dst);
      Log.i(TAG, "asset copied " + ASSET_FILES[i] + " bytes=" + total);
      setStatus("已复制 " + ASSET_FILES[i] + " (" + (total / 1048576) + " MB)");
    }
    FileOutputStream mo = new FileOutputStream(marker);
    mo.write("h2 assets ok\n".getBytes(StandardCharsets.UTF_8));
    mo.close();
    assetsReady = true;
  }

  // ------------------------------------------------------------------ CLI
  static class CliResult {
    int exit; long ms; String text; JSONObject json;
  }

  String lib(String name) { return new File(nativeDir, name).getAbsolutePath(); }
  String file(String rel) { return new File(baseDir, rel).getAbsolutePath(); }

  CliResult runCmd(List<String> args, long timeoutSec) throws Exception {
    List<String> cmd = new ArrayList<>();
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
    Log.i(TAG, "cmd=" + cmd + " exit=" + r.exit + " ms=" + r.ms);
    int a = r.text.indexOf('{'), b = r.text.lastIndexOf('}');
    if (a >= 0 && b > a) {
      try { r.json = new JSONObject(r.text.substring(a, b + 1)); } catch (Exception e) { Log.w(TAG, "json parse failed: " + e); }
    }
    return r;
  }

  static boolean looksLikeCodePrompt(String prompt) {
    if (prompt == null) return false;
    return prompt.contains("函数签名") || prompt.contains("Signature:") || prompt.contains("signature:");
  }

  List<String> baseArgs(String prompt, int maxNew, boolean withMem, boolean codeRename) {
    List<String> a = new ArrayList<>();
    a.add("-llm-model"); a.add(file("models/" + MODEL));
    if (withMem) { a.add("-mem-index"); a.add(file("memory/" + INDEX)); a.add("-context-hits"); a.add(String.valueOf(CTX_HITS)); a.add("-context-chars"); a.add(String.valueOf(CTX_CHARS)); }
    else { a.add("-no-mem-context"); }
    a.add("-prompt"); a.add(prompt);
    a.add("-max-new"); a.add(String.valueOf(maxNew));
    a.add("-threads"); a.add("2");
    a.add("-repetition-penalty"); a.add(String.format(java.util.Locale.US, "%.3f", REP_PENALTY_MILLI / 1000.0));
    a.add("-no-repeat-ngram"); a.add(String.valueOf(NO_REPEAT_NGRAM));
    if (STOP_STRINGS != null && !STOP_STRINGS.isEmpty()) { a.add("-stop-strings"); a.add(STOP_STRINGS); }
    if (codeRename) { a.add("-code-rename"); }
    a.add("-json");
    return a;
  }

  CliResult runMode(String mode, String prompt, int maxNew, boolean withMem, boolean codeRename) throws Exception {
    if ("image".equals(mode)) {
      List<String> a = new ArrayList<>();
      a.add("-image-model"); a.add(file("models/" + H1MODEL));
      a.add("-attempt".substring(0, 0) + "-prompt"); a.add(prompt);
      a.add("-out"); a.add(file("h2_image.png"));
      a.add("-h1cli"); a.add(lib("libh1cli.so"));
      a.add("-json");
      return runCmd(a, 180);
    }
    List<String> a = baseArgs(prompt, maxNew, withMem, codeRename);
    if ("auto".equals(mode) || "both".equals(mode)) {
      a.add("-image-model"); a.add(file("models/" + H1MODEL));
      a.add("-out"); a.add(file("h2_image.png"));
      a.add("-h1cli"); a.add(lib("libh1cli.so"));
      a.add("-image-route"); a.add("auto");
    }
    return runCmd(a, 300);
  }

  CliResult runSelfcheck() throws Exception {
    List<String> a = new ArrayList<>();
    a.add("-selfcheck");
    a.add("-llm-model"); a.add(file("models/" + MODEL));
    a.add("-mem-index"); a.add(file("memory/" + INDEX));
    a.add("-image-model"); a.add(file("models/" + H1MODEL));
    a.add("-h1cli"); a.add(lib("libh1cli.so"));
    a.add("-json");
    return runCmd(a, 120);
  }

  void showCli(final CliResult r, boolean wantImage) {
    ui.post(new Runnable() {
      @Override public void run() {
        status.setText("完成 exit=" + r.exit + " wall=" + r.ms + " ms");
        String txt = r.text;
        try {
          if (r.json != null) {
            StringBuilder sb = new StringBuilder();
            sb.append("ok=").append(r.json.optBoolean("ok")).append("\n");
            if (r.json.has("text")) sb.append("回答:\n").append(r.json.optString("text")).append("\n\n");
            if (r.json.has("tokens")) sb.append("tokens: ").append(r.json.optJSONArray("tokens")).append("\n");
            if (r.json.has("finish_reason")) sb.append("finish_reason=").append(r.json.optString("finish_reason")).append("\n");
            if (r.json.has("ms_prefill")) sb.append("ms_prefill=").append(r.json.optDouble("ms_prefill")).append("  ms_decode=").append(r.json.optDouble("ms_decode")).append("  ms_total=").append(r.json.optDouble("ms_total")).append("\n");
            if (r.json.has("model_file_sha256")) sb.append("model_file_sha256=").append(r.json.optString("model_file_sha256")).append("\n");
            if (r.json.has("retrieval") && r.json.optJSONObject("retrieval") != null) {
              org.json.JSONArray hits = r.json.optJSONObject("retrieval").optJSONArray("hits");
              sb.append("retrieval hits=").append(hits != null ? hits.length() : 0).append("\n");
            }
            if (r.json.has("image") && r.json.optJSONObject("image") != null) {
              JSONObject im = r.json.optJSONObject("image");
              sb.append("image ok=").append(im.optBoolean("ok")).append(" png_bytes=").append(im.optLong("png_bytes")).append(" png_sha256=").append(im.optString("png_sha256")).append("\n");
            }
            if (r.json.has("error")) sb.append("error=").append(r.json.optString("error")).append("\n");
            txt = sb.toString();
          }
        } catch (Exception e) { txt = r.text; }
        output.setText(txt);
        File img = new File(baseDir, "h2_image.png");
        if (wantImage && img.exists()) {
          Bitmap bm = BitmapFactory.decodeFile(img.getAbsolutePath());
          if (bm != null) image.setImageBitmap(bm);
        }
      }
    });
  }

  // ------------------------------------------------------------------ autorun (automated evidence)
  void runAutorun(String mode, String tag, String prompt, int maxNew, boolean useCtx, boolean codeRename) throws Exception {
    CliResult r;
    if ("selfcheck".equals(mode)) r = runSelfcheck();
    else r = runMode(mode, prompt, maxNew, useCtx, codeRename);
    writeEvidence(tag, mode, prompt, r);
    Log.i(TAG, "autorun done tag=" + tag + " exit=" + r.exit + " ms=" + r.ms);
    showCli(r, !"selfcheck".equals(mode) && !"llm".equals(mode));
  }

  String sha256(File f) throws Exception {
    MessageDigest md = MessageDigest.getInstance("SHA-256");
    InputStream in = new FileInputStream(f);
    byte[] buf = new byte[1 << 20]; int n;
    while ((n = in.read(buf)) > 0) md.update(buf, 0, n);
    in.close();
    StringBuilder sb = new StringBuilder();
    for (byte b : md.digest()) sb.append(String.format("%02x", b));
    return sb.toString();
  }

  void writeEvidence(String tag, String mode, String prompt, CliResult r) {
    try {
      if (extDir == null) extDir = new File(baseDir, "ext");
      if (!extDir.exists()) extDir.mkdirs();
      JSONObject rec = new JSONObject();
      rec.put("tag", tag); rec.put("mode", mode); rec.put("prompt", prompt);
      rec.put("exit", r.exit); rec.put("ms_wall_java", r.ms);
      rec.put("nativeDir", nativeDir); rec.put("filesDir", baseDir.getAbsolutePath());
      rec.put("result", r.json != null ? r.json : JSONObject.NULL);
      FileOutputStream fo = new FileOutputStream(new File(extDir, "result_" + tag + ".json"));
      fo.write(rec.toString(2).getBytes(StandardCharsets.UTF_8)); fo.close();
      File raw = new File(extDir, "raw_" + tag + ".txt");
      FileOutputStream ro = new FileOutputStream(raw);
      ro.write(r.text.getBytes(StandardCharsets.UTF_8)); ro.close();
      File img = new File(baseDir, "h2_image.png");
      if (img.exists() && r.json != null && r.json.optJSONObject("image") != null) {
        File dst = new File(extDir, "image_" + tag + ".png");
        FileInputStream fi = new FileInputStream(img); FileOutputStream fo2 = new FileOutputStream(dst);
        byte[] buf = new byte[1 << 20]; int n; while ((n = fi.read(buf)) > 0) fo2.write(buf, 0, n);
        fi.close(); fo2.close();
        rec.put("image_ext_sha256", sha256(dst));
        rec.put("image_ext_bytes", dst.length());
        FileOutputStream fo3 = new FileOutputStream(new File(extDir, "result_" + tag + ".json"));
        fo3.write(rec.toString(2).getBytes(StandardCharsets.UTF_8)); fo3.close();
      }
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
