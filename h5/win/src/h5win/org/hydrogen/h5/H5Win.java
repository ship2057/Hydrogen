package org.hydrogen.h5;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileDescriptor;
import java.io.FileInputStream;
import java.io.FileNotFoundException;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.BufferedReader;
import java.io.OutputStream;
import java.io.PrintStream;
import java.io.UnsupportedEncodingException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.TimeUnit;

/**
 * Hydrogen H5 narrow-task Windows entry point (H5-Win 1.0.0).
 *
 * Narrow policy (enforced here, in addition to the unchanged H5-R/H5-S classes):
 *   1. H5-R (pure Java) routes the prompt to count_char or register. It never answers.
 *   2. Route gate: count_char requires whole-word text + letter target + count cue;
 *      register requires arithmetic/mod-16 cues. Anything else is rejected.
 *   3. H5-S (pure Java) computes the state only for accepted routes and the local exact
 *      verifier must agree with H5-S; otherwise the request is rejected.
 *   4. H5-O (Go h2cli.exe + h5_o.h2m) is invoked ONLY for an accepted, verified state,
 *      with a [STATE]...[/STATE] prompt and -no-mem-context. Never for chat, never for
 *      an abstain/refused prompt, never for a bare question.
 *   5. Every refusal/failure returns the local string '不知道' without invoking H5-O.
 *
 * No Android, no org.json, no network APIs; Java 8 bytecode only.
 */
public final class H5Win {
  static final String APP = "H5Win-narrow";
  static final String VERSION = "1.0.0-win7";
  static final String SCHEMA = "hydrogen_h5_win_narrow_v1";
  static final String LOCAL_UNKNOWN = "不知道";
  static final int MAX_NEW_DEFAULT = 96;
  static final int H5O_TIMEOUT_SEC = 240;
  static final String[] OP_NAMES = {"set", "add", "xor", "sub"};

  final File home, h5sFile, h5rFile, itosFile, h5oFile, h2cliFile;
  H5S h5s;
  H5R h5r;

  H5Win(File home, File h5sFile, File h5rFile, File itosFile, File h5oFile, File h2cliFile) {
    this.home = home; this.h5sFile = h5sFile; this.h5rFile = h5rFile; this.itosFile = itosFile;
    this.h5oFile = h5oFile; this.h2cliFile = h2cliFile;
  }

  void ensureLoaded() throws Exception {
    if (h5s != null && h5r != null) return;
    requireFile(h5sFile, "H5-S bundle");
    requireFile(h5rFile, "H5-R bundle");
    requireFile(itosFile, "H5-R itos table");
    h5s = H5S.load(h5sFile.getPath());
    h5r = H5R.load(h5rFile.getPath(), itosFile.getPath());
  }

  static void requireFile(File f, String what) throws FileNotFoundException {
    if (f == null || !f.isFile()) throw new FileNotFoundException("missing " + what + ": " + f);
  }

  // ------------------------------------------------------------------ entry point
  public static void main(String[] args) {
    int rc;
    try { rc = run(args); } catch (Throwable t) {
      PrintStream err = utf8(System.err);
      err.println("H5Win error: " + t.getClass().getSimpleName() + ": " + t.getMessage());
      t.printStackTrace(err);
      rc = 1;
    }
    System.exit(rc);
  }

  static int run(String[] args) throws Exception {
    String prompt = null, homeOpt = null, h2cliOpt = null, h5sOpt = null, h5rOpt = null, itosOpt = null, h5oOpt = null;
    boolean json = false, selfcheck = false, interactive = false;
    int maxNew = MAX_NEW_DEFAULT;
    for (int i = 0; i < args.length; i++) {
      String a = args[i];
      if (a.equals("--help") || a.equals("-h")) { usage(utf8(System.out)); return 0; }
      else if (a.equals("--version")) { jsonOut(System.out, versionMap()); return 0; }
      else if (a.equals("--selfcheck")) selfcheck = true;
      else if (a.equals("--json")) json = true;
      else if (a.equals("--interactive")) interactive = true;
      else if (a.equals("--prompt")) { if (i + 1 >= args.length) throw new IllegalArgumentException("--prompt needs a value"); prompt = args[++i]; }
      else if (a.startsWith("--prompt=")) prompt = a.substring("--prompt=".length());
      else if (a.equals("--max-new")) { if (i + 1 >= args.length) throw new IllegalArgumentException("--max-new needs a value"); maxNew = Integer.parseInt(args[++i]); }
      else if (a.startsWith("--max-new=")) maxNew = Integer.parseInt(a.substring("--max-new=".length()));
      else if (a.equals("--home")) homeOpt = args[++i];
      else if (a.startsWith("--home=")) homeOpt = a.substring("--home=".length());
      else if (a.equals("--h2cli")) h2cliOpt = args[++i];
      else if (a.startsWith("--h2cli=")) h2cliOpt = a.substring("--h2cli=".length());
      else if (a.equals("--h5s")) h5sOpt = args[++i];
      else if (a.equals("--h5r")) h5rOpt = args[++i];
      else if (a.equals("--itos")) itosOpt = args[++i];
      else if (a.equals("--h5o")) h5oOpt = args[++i];
      else throw new IllegalArgumentException("unknown argument: " + a + " (use --help)");
    }
    if (maxNew < 1 || maxNew > 512) throw new IllegalArgumentException("--max-new must be in 1..512");
    if (selfcheck) {
      H5Win w = build(homeOpt, h2cliOpt, h5sOpt, h5rOpt, itosOpt, h5oOpt);
      Map<String, Object> sc = w.selfcheck();
      jsonOut(System.out, sc);
      return Boolean.TRUE.equals(sc.get("ok")) ? 0 : 1;
    }
    if (prompt == null && !interactive) interactive = true;
    H5Win w = build(homeOpt, h2cliOpt, h5sOpt, h5rOpt, itosOpt, h5oOpt);
    if (interactive) { w.interactive(maxNew); return 0; }
    w.ensureLoaded();
    Result r = w.runPrompt(prompt, maxNew);
    if (json) jsonOut(System.out, w.resultMap(r));
    else { PrintStream out = utf8(System.out); out.println(r.finalText); }
    return 0;
  }

  static H5Win build(String homeOpt, String h2cliOpt, String h5sOpt, String h5rOpt, String itosOpt, String h5oOpt) {
    File home = resolveHome(homeOpt);
    File h5s = optFile(h5sOpt, findFile(home, "h5_s_v2.bin"));
    File h5r = optFile(h5rOpt, findFile(home, "h5_r_v2.bin"));
    File itos = optFile(itosOpt, findFile(home, "h5_r_itos.txt"));
    File h5o = optFile(h5oOpt, findFile(home, "h5_o.h2m"));
    File h2cli = optFile(h2cliOpt, findH2Cli(home));
    return new H5Win(home, h5s, h5r, itos, h5o, h2cli);
  }

  static File resolveHome(String opt) {
    String h = opt;
    if (h == null || h.isEmpty()) h = System.getProperty("h5win.home");
    if (h == null || h.isEmpty()) h = System.getenv("H5WIN_HOME");
    if (h == null || h.isEmpty()) h = System.getProperty("user.dir");
    return new File(h).getAbsoluteFile();
  }

  static File optFile(String opt, File dflt) { return (opt == null || opt.isEmpty()) ? dflt : new File(opt).getAbsoluteFile(); }

  static File findFile(File home, String name) {
    File a = new File(home, "app/models/" + name);
    if (a.isFile()) return a.getAbsoluteFile();
    File b = new File(home, "app/assets/models/" + name);
    if (b.isFile()) return b.getAbsoluteFile();
    File c = new File(home, "models/" + name);
    if (c.isFile()) return c.getAbsoluteFile();
    return a.getAbsoluteFile();
  }

  static File findH2Cli(File home) {
    String env = System.getenv("H5WIN_H2CLI");
    if (env != null && !env.isEmpty()) return new File(env).getAbsoluteFile();
    String[] names = {"runtime/h2cli.exe", "runtime/h2cli-linux-amd64", "h2cli.exe", "h2cli"};
    for (String n : names) { File f = new File(home, n); if (f.isFile()) return f.getAbsoluteFile(); }
    return new File(home, "runtime/h2cli.exe").getAbsoluteFile();
  }

  static void usage(PrintStream out) {
    out.println("H5Win " + VERSION + " - Hydrogen H5 narrow-task Windows delivery");
    out.println("Usage:");
    out.println("  H5Win.exe                         interactive mode");
    out.println("  H5Win.exe --prompt <text>        answer one prompt");
    out.println("  H5Win.exe --prompt <text> --json JSON record (state, gate, H5-O call, text)");
    out.println("  H5Win.exe --selfcheck            run built-in checks (JSON, exit 0/1)");
    out.println("  H5Win.exe --version | --help");
    out.println("Options: --max-new N (default 96), --h2cli PATH, --home DIR, --h5s/--h5r/--itos/--h5o PATH");
  }

  static Map<String, Object> versionMap() {
    Map<String, Object> m = new LinkedHashMap<String, Object>();
    m.put("app", APP); m.put("version", VERSION); m.put("schema", SCHEMA);
    m.put("policy", "narrow: count_char + mod16 register/arith only; rejection => local 不知道; H5-O only formats verified [STATE]");
    return m;
  }

  // ------------------------------------------------------------------ one prompt
  void interactive(int maxNew) throws Exception {
    ensureLoaded();
    BufferedReader br = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
    PrintStream out = utf8(System.out);
    out.println("H5 窄任务版 (Windows) - 只做字符计数与模 16 寄存器/算术；其余一律回答“不知道”。");
    out.println("输入问题回车提交；:quit 退出。");
    while (true) {
      out.print("> "); out.flush();
      String line = br.readLine();
      if (line == null) break;
      String q = line.trim();
      if (q.isEmpty()) continue;
      if (q.equals(":quit") || q.equals(":q") || q.equals("exit") || q.equals("quit")) break;
      Result r = runPrompt(q, maxNew);
      out.println(r.finalText);
      out.flush();
    }
  }

  Result runPrompt(String question, int maxNew) throws Exception {
    return runPromptInternal(question, maxNew);
  }

  Result runPromptInternal(String question, int maxNew) throws Exception {
    ensureLoaded();
    long tAll = System.currentTimeMillis();
    Result r = new Result();
    r.prompt = question == null ? "" : question;
    r.maxNew = maxNew;
    // ---- 1) H5-R router (pure Java) + route gate
    long t0 = System.currentTimeMillis();
    r.srcIds = h5r.tokenize(r.prompt);
    r.routeTokens = h5r.generate(r.srcIds);
    H5R.Route route = H5R.decodeRoute(r.routeTokens);
    r.h5rMs = System.currentTimeMillis() - t0;
    r.routeStr = route != null ? route.toStr() : null;
    r.routeTask = route != null ? route.task : null;
    if (route != null) {
      if ("count_char".equals(route.task)) {
        String reason = countRouteRejectReason(route, r.prompt);
        r.onDomain = reason == null;
        r.gate = r.onDomain ? "count_char: valid route (whole-word text + letter target + count cue)" : "count_char: rejected (" + reason + ")";
        if (!r.onDomain) r.abstainReason = reason;
      } else if ("register".equals(route.task)) {
        r.onDomain = looksArithmetic(r.prompt);
        r.gate = r.onDomain ? "register: arithmetic/mod-16 prompt" : "register: rejected (not an arithmetic/mod-16 prompt)";
        if (!r.onDomain) r.abstainReason = "not_arithmetic_or_register_prompt";
      } else {
        r.gate = "route: unsupported task";
        r.abstainReason = "unsupported_route_task";
      }
    } else {
      r.gate = "route decode failed";
      r.abstainReason = "route_decode_failed";
    }
    // ---- 2) H5-S state computation + local exact verifier (ONLY when gate accepts)
    if (r.onDomain) {
      long ts = System.currentTimeMillis();
      boolean verified;
      if ("count_char".equals(route.task)) {
        r.countAnswer = h5s.countChar(route.text, route.target, H5S.MODE_FULL);
        r.countTruth = countExact(route.text, route.target);
        verified = r.countAnswer == r.countTruth;
        r.stateTask = "count_char";
        r.stateJson = countState(route.text, route.target, r.countAnswer, verified);
        r.h5sOutput.put("count_answer", r.countAnswer);
        r.h5sOutput.put("count_truth", r.countTruth);
      } else {
        r.regs = h5s.register(route.init, route.program, H5S.MODE_FULL);
        r.truthRegs = simulateRegister(route.init, route.program);
        verified = Arrays.equals(r.regs, r.truthRegs);
        r.stateTask = looksArithmetic(r.prompt) ? "arith" : "register";
        r.stateJson = registerState(r.stateTask, route.init, route.program, r.regs, verified);
        r.h5sOutput.put("registers", intList(r.regs));
        r.h5sOutput.put("truth_registers", intList(r.truthRegs));
      }
      r.h5sRan = true;
      r.verified = verified;
      r.h5sMs = System.currentTimeMillis() - ts;
      if (!verified) {
        r.onDomain = false;
        r.abstainReason = "h5s_verification_failed";
        r.gate = r.gate + " -> H5-S verification failed";
      }
    }
    // ---- 3) H5-O formatter: ONLY accepted, verified [STATE]; never on reject, never chat/abstain
    if (r.onDomain) {
      r.h5oQuestion = normalizeQuestion(r.prompt);
      r.h5oPrompt = "[STATE]" + r.stateJson + "[/STATE]\n" + r.h5oQuestion;
      long to = System.currentTimeMillis();
      ProcOut po = runH5OCli(this, r.h5oPrompt, maxNew);
      r.h5oMs = System.currentTimeMillis() - to;
      r.h5oRan = true;
      r.h2cliCalls++;
      Map<String, Object> j = parseObjectLoose(po.stdout);
      boolean ok = po.exit == 0 && j != null && bool(j.get("ok"), false);
      String text = ok && j.get("text") instanceof String ? (String) j.get("text") : "";
      r.h5oOk = ok;
      r.h5oText = text;
      r.h5oSummary = summarizeH5O(j, po);
      if (!ok || looksDegenerate(text)) {
        r.guard = ok ? "degenerate_output_detected" : "h5o_failed";
        r.fallback = true;
        r.finalText = LOCAL_UNKNOWN;
        if (!ok) r.error = "h5o failed exit=" + po.exit + (po.timedOut ? " (timeout)" : "") + (j != null && j.get("error") != null ? " " + j.get("error") : "");
      } else {
        r.guard = "none";
        r.finalText = text;
      }
    } else {
      r.onDomain = false;
      r.stateTask = "abstain";
      if (r.abstainReason == null || r.abstainReason.isEmpty()) r.abstainReason = "gate_rejected";
      r.stateJson = "{\"task\":\"abstain\",\"reason\":\"" + esc(r.abstainReason) + "\",\"verified\":false}";
      r.finalText = LOCAL_UNKNOWN;
      r.guard = "none";
      r.fallback = false;
      r.h5oRan = false;
      r.h5oPrompt = "";
      r.h2cliCalls = 0;
    }
    r.totalMs = System.currentTimeMillis() - tAll;
    return r;
  }

  static String normalizeQuestion(String q) {
    if (q == null) return "";
    StringBuilder sb = new StringBuilder(q.length());
    for (int i = 0; i < q.length(); i++) {
      char c = q.charAt(i);
      if (c == '\r' || c == '\n' || c == '\t') sb.append(' '); else sb.append(c);
    }
    return sb.toString();
  }

  static final class Result {
    String prompt = ""; int maxNew = MAX_NEW_DEFAULT;
    int[] srcIds; int[] routeTokens;
    String routeStr; String routeTask;
    boolean onDomain; String gate = ""; String abstainReason = "";
    String stateTask = ""; String stateJson = ""; boolean verified;
    int countAnswer = -1, countTruth = -1; int[] regs; int[] truthRegs;
    boolean h5sRan, h5oRan, h5oOk;
    String h5oQuestion = ""; String h5oPrompt = ""; String h5oText = "";
    Map<String, Object> h5oSummary; Map<String, Object> h5sOutput = new LinkedHashMap<String, Object>();
    String guard = "none"; boolean fallback;
    String finalText = ""; String error = "";
    long h5rMs, h5sMs, h5oMs, totalMs; int h2cliCalls;
  }

  Map<String, Object> resultMap(Result r) {
    Map<String, Object> m = new LinkedHashMap<String, Object>();
    m.put("ok", true);
    m.put("app", APP); m.put("version", VERSION); m.put("schema", SCHEMA);
    m.put("prompt", r.prompt);
    m.put("on_domain", r.onDomain);
    m.put("route", r.routeStr);
    m.put("route_task", r.routeTask);
    m.put("gate", r.gate);
    m.put("abstain_reason", r.abstainReason);
    m.put("state_task", r.stateTask);
    m.put("state_json", r.stateJson);
    m.put("verified", r.verified);
    m.put("h5s_ran", r.h5sRan);
    m.put("h5s_output", r.h5sOutput);
    m.put("h5o_ran", r.h5oRan);
    m.put("h5o_prompt", r.h5oPrompt);
    m.put("h5o", r.h5oSummary);
    m.put("guard", r.guard);
    m.put("fallback", r.fallback);
    m.put("final_text", r.finalText);
    m.put("local_unknown", LOCAL_UNKNOWN.equals(r.finalText));
    m.put("h2cli_calls", r.h2cliCalls);
    Map<String, Object> t = new LinkedHashMap<String, Object>();
    t.put("h5r", r.h5rMs); t.put("h5s", r.h5sMs); t.put("h5o", r.h5oMs); t.put("total", r.totalMs);
    m.put("timings_ms", t);
    m.put("error", r.error);
    return m;
  }

  // ------------------------------------------------------------------ selfcheck
  Map<String, Object> selfcheck() throws Exception {
    List<Map<String, Object>> checks = new ArrayList<Map<String, Object>>();
    ensureLoaded();
    int ans = h5s.countChar("strawberry", 'r', H5S.MODE_FULL);
    addCheck(checks, "h5s_count_strawberry_r", ans == 3, "H5-S count(strawberry,r)=" + ans + " expected 3");

    String q1 = "How many r are in strawberry?";
    H5R.Route r1 = H5R.decodeRoute(h5r.generate(h5r.tokenize(q1)));
    String s1 = r1 != null ? r1.toStr() : "null";
    addCheck(checks, "h5r_route_strawberry", "count_char|strawberry|r".equals(s1), "route(\"" + q1 + "\")=" + s1 + " expected count_char|strawberry|r");

    int[] regs = h5s.register(new int[]{0, 0, 0, 0, 0, 0, 0, 0}, new int[][]{{0, 0, 7}, {1, 0, 5}}, H5S.MODE_FULL);
    addCheck(checks, "h5s_register_7plus5_mod16", regs != null && regs[0] == 12, "H5-S regs=" + Arrays.toString(regs) + " expected r0=12");

    String q2 = "初始时 R0=3，其他寄存器都是 0。依次执行：加上 4。求 R0 的值（模 16）。";
    H5R.Route r2 = H5R.decodeRoute(h5r.generate(h5r.tokenize(q2)));
    String s2 = r2 != null ? r2.toStr() : "null";
    boolean c4 = r2 != null && "register".equals(r2.task) && looksArithmetic(q2);
    addCheck(checks, "h5r_route_arith_mod16", c4, "route(\"" + q2 + "\")=" + s2);

    ProcOut p5 = runH2Cli(this, Arrays.asList("-selfcheck", "-json"));
    Map<String, Object> j5 = parseObjectLoose(p5.stdout);
    boolean c5 = p5.exit == 0 && j5 != null && bool(j5.get("ok"), false);
    addCheck(checks, "h2cli_runtime_selfcheck", c5, "exit=" + p5.exit + " ok=" + (j5 != null ? j5.get("ok") : null) + " checks=" + (j5 != null ? j5.get("checks_passed") + "/" + j5.get("checks_total") : "?") + " go=" + (j5 != null ? j5.get("go_version") : null) + " platform=" + (j5 != null ? j5.get("platform") : null));

    ProcOut p6 = runH2Cli(this, Arrays.asList("-selfcheck", "-llm-model", h5oFile.getAbsolutePath(), "-json"));
    Map<String, Object> j6 = parseObjectLoose(p6.stdout);
    boolean c6 = p6.exit == 0 && j6 != null && bool(j6.get("ok"), false);
    addCheck(checks, "h2cli_h5o_model_selfcheck", c6, "exit=" + p6.exit + " ok=" + (j6 != null ? j6.get("ok") : null) + " checks=" + (j6 != null ? j6.get("checks_passed") + "/" + j6.get("checks_total") : "?") + " sha256=" + (j6 != null && j6.get("model") instanceof Map ? ((Map<?, ?>) j6.get("model")).get("model_file_sha256") : null));

    String st = countState("strawberry", 'r', 3, true);
    ProcOut p7 = runH5OCli(this, "[STATE]" + st + "[/STATE]\n草莓里有几个字母 r？", 96);
    Map<String, Object> j7 = parseObjectLoose(p7.stdout);
    String t7 = j7 != null && j7.get("text") instanceof String ? (String) j7.get("text") : "";
    boolean c7 = p7.exit == 0 && j7 != null && bool(j7.get("ok"), false) && t7.contains("3") && !looksDegenerate(t7);
    addCheck(checks, "h5o_formats_state_strawberry_3", c7, "H5-O text=" + t7);

    Result rc = runPromptInternal("How many r are in strawberry?", 96);
    boolean c8 = rc.onDomain && rc.h5oRan && rc.finalText != null && rc.finalText.contains("3") && !looksDegenerate(rc.finalText);
    addCheck(checks, "pipeline_count_strawberry", c8, "route=" + rc.routeStr + " state=" + rc.stateJson + " h5o_ran=" + rc.h5oRan + " text=" + rc.finalText);

    Result ra = runPromptInternal(q2, 96);
    boolean c9 = ra.onDomain && ra.h5oRan && ra.finalText != null && ra.finalText.contains("7") && !looksDegenerate(ra.finalText);
    addCheck(checks, "pipeline_arith_3plus4_mod16", c9, "route=" + ra.routeStr + " state=" + ra.stateJson + " h5o_ran=" + ra.h5oRan + " text=" + ra.finalText);

    String[] rejected = {"你好", "讲个笑话", "展示你的能力", "编写GO语言微服务", "1+13有几个数字", "1+1等于几？"};
    boolean allRejected = true; boolean noneCalled = true; StringBuilder detail = new StringBuilder();
    List<String> rejectionRecords = new ArrayList<String>();
    for (String q : rejected) {
      Result rr = runPromptInternal(q, 96);
      boolean rejectedOk = !rr.onDomain && !rr.h5oRan && LOCAL_UNKNOWN.equals(rr.finalText) && rr.h2cliCalls == 0 && (rr.h5oPrompt == null || rr.h5oPrompt.isEmpty());
      allRejected = allRejected && rejectedOk;
      noneCalled = noneCalled && rr.h2cliCalls == 0 && !rr.h5oRan;
      detail.append(q).append(" -> route=").append(rr.routeStr).append(" reason=").append(rr.abstainReason).append(" text=").append(rr.finalText).append("; ");
      Map<String, Object> o = new LinkedHashMap<String, Object>();
      o.put("prompt", q); o.put("route", rr.routeStr); o.put("gate", rr.gate); o.put("abstain_reason", rr.abstainReason); o.put("on_domain", rr.onDomain); o.put("h5o_ran", rr.h5oRan); o.put("h2cli_calls", rr.h2cliCalls); o.put("final_text", rr.finalText);
      rejectionRecords.add(Json.write(o));
    }
    addCheck(checks, "gate_rejects_non_narrow_prompts", allRejected, detail.toString());
    addCheck(checks, "rejections_never_invoke_h5o", noneCalled, "all rejected prompts: h5o_ran=false, h2cli_calls=0, final_text=不知道");

    int pass = 0; for (Map<String, Object> c : checks) if (Boolean.TRUE.equals(c.get("ok"))) pass++;
    Map<String, Object> out = new LinkedHashMap<String, Object>();
    out.put("ok", pass == checks.size());
    out.put("app", APP); out.put("version", VERSION); out.put("schema", "hydrogen_h5_win_selfcheck_v1");
    out.put("checks_passed", pass); out.put("checks_total", checks.size());
    out.put("checks", checks);
    Map<String, Object> env = new LinkedHashMap<String, Object>();
    env.put("java_version", System.getProperty("java.version"));
    env.put("java_vendor", System.getProperty("java.vendor"));
    env.put("java_vm", System.getProperty("java.vm.name"));
    env.put("os_name", System.getProperty("os.name"));
    env.put("os_arch", System.getProperty("os.arch"));
    env.put("os_version", System.getProperty("os.version"));
    env.put("file_encoding", System.getProperty("file.encoding"));
    env.put("home", home.getPath());
    out.put("environment", env);
    out.put("policy", "narrow: count_char + mod16 register/arith only; route/gate/H5-S-verifier rejection => local 不知道 without calling H5-O; H5-O only formats verified [STATE]; no chat, no H5-M, no network");
    out.put("h2cli", h2cliFile.getPath());
    List<Map<String, Object>> models = new ArrayList<Map<String, Object>>();
    models.add(modelInfo(h5sFile)); models.add(modelInfo(h5rFile)); models.add(modelInfo(itosFile)); models.add(modelInfo(h5oFile));
    out.put("models", models);
    out.put("rejections", rejectionRecords);
    return out;
  }

  static Map<String, Object> modelInfo(File f) {
    Map<String, Object> m = new LinkedHashMap<String, Object>();
    m.put("path", f.getPath()); m.put("bytes", f.isFile() ? f.length() : -1);
    String sha = ""; try { if (f.isFile()) sha = sha256(f); } catch (Exception ignored) {}
    m.put("sha256", sha);
    return m;
  }

  static void addCheck(List<Map<String, Object>> checks, String name, boolean ok, String detail) {
    Map<String, Object> c = new LinkedHashMap<String, Object>();
    c.put("name", name); c.put("ok", ok); c.put("detail", detail); checks.add(c);
  }

  // ------------------------------------------------------------------ H5-O bridge (h2cli.exe)
  static final class ProcOut { int exit; String stdout = ""; String stderr = ""; long ms; boolean timedOut; }

  /**
   * H5-O call via h2cli batch JSONL mode. The [STATE] prompt is written to a UTF-8 file, never passed
   * as a command-line argument: Java 8 ProcessBuilder on Windows does not preserve embedded double
   * quotes in argv, which would strip the JSON quotes from the state and corrupt H5-O output.
   */
  static ProcOut runH5OCli(H5Win w, String prompt, int maxNew) throws Exception {
    File tmpDir = new File(System.getProperty("java.io.tmpdir", "."));
    String tmpEnv = System.getenv("H5WIN_TMP");
    if (tmpEnv != null && !tmpEnv.isEmpty()) tmpDir = new File(tmpEnv);
    String tag = "h5win_" + Long.toHexString(System.nanoTime()) + "_" + Integer.toHexString((int) (Math.random() * 0x7fffffff));
    File inF = new File(tmpDir, tag + "_in.jsonl");
    File outF = new File(tmpDir, tag + "_out.jsonl");
    try {
      Map<String, Object> row = new LinkedHashMap<String, Object>();
      row.put("id", "req"); row.put("prompt", prompt);
      writeUtf8(inF, Json.write(row) + "\n");
      List<String> args = new ArrayList<String>();
      args.add("-llm-model"); args.add(w.h5oFile.getPath());
      args.add("-no-mem-context");
      args.add("-max-new"); args.add(String.valueOf(maxNew));
      args.add("-temperature"); args.add("0");
      args.add("-top-k"); args.add("0");
      args.add("-in"); args.add(inF.getAbsolutePath());
      args.add("-jsonl-out"); args.add(outF.getAbsolutePath());
      args.add("-json");
      ProcOut po = runH2Cli(w, args);
      String batchOut = "";
      try { if (outF.isFile()) batchOut = new String(Files.readAllBytes(outF.toPath()), StandardCharsets.UTF_8).trim(); } catch (IOException ignored) {}
      if (!batchOut.isEmpty()) po.stdout = batchOut;
      return po;
    } finally {
      try { inF.delete(); } catch (Exception ignored) {}
      try { outF.delete(); } catch (Exception ignored) {}
    }
  }

  static void writeUtf8(File f, String s) throws IOException {
    FileOutputStream fo = new FileOutputStream(f);
    try { fo.write(s.getBytes(StandardCharsets.UTF_8)); } finally { fo.close(); }
  }

  static ProcOut runH2Cli(H5Win w, List<String> args) throws Exception {
    File exe = w.h2cliFile;
    if (exe == null || !exe.isFile()) throw new FileNotFoundException("missing h2cli runtime: " + exe);
    if (w.h5oFile == null || !w.h5oFile.isFile()) throw new FileNotFoundException("missing H5-O model: " + w.h5oFile);
    List<String> cmd = new ArrayList<String>();
    cmd.add(exe.getPath()); cmd.addAll(args);
    ProcessBuilder pb = new ProcessBuilder(cmd);
    pb.directory(w.home);
    pb.redirectErrorStream(false);
    long t0 = System.currentTimeMillis();
    final Process p = pb.start();
    final ByteArrayOutputStream outBuf = new ByteArrayOutputStream();
    final ByteArrayOutputStream errBuf = new ByteArrayOutputStream();
    Thread tOut = new Thread(new Runnable() { public void run() { pump(p.getInputStream(), outBuf); } });
    Thread tErr = new Thread(new Runnable() { public void run() { pump(p.getErrorStream(), errBuf); } });
    tOut.setDaemon(true); tErr.setDaemon(true);
    tOut.start(); tErr.start();
    boolean done = p.waitFor(H5O_TIMEOUT_SEC, TimeUnit.SECONDS);
    ProcOut po = new ProcOut();
    if (!done) { po.timedOut = true; p.destroy(); if (!p.waitFor(5, TimeUnit.SECONDS)) p.destroyForcibly(); }
    tOut.join(3000); tErr.join(3000);
    po.exit = done ? p.exitValue() : -1;
    po.stdout = new String(outBuf.toByteArray(), StandardCharsets.UTF_8);
    po.stderr = new String(errBuf.toByteArray(), StandardCharsets.UTF_8);
    po.ms = System.currentTimeMillis() - t0;
    return po;
  }

  static void pump(InputStream in, ByteArrayOutputStream out) {
    byte[] buf = new byte[8192]; int n;
    try { while ((n = in.read(buf)) > 0) out.write(buf, 0, n); } catch (IOException ignored) {} finally { try { in.close(); } catch (IOException ignored) {} }
  }

  static Map<String, Object> summarizeH5O(Map<String, Object> j, ProcOut po) {
    Map<String, Object> m = new LinkedHashMap<String, Object>();
    if (j != null) {
      String[] keys = {"ok", "text", "prompt", "n_prompt", "prompt_token_ids", "finish_reason", "n_generated", "ms_prefill", "ms_decode", "ms_total", "model", "model_file_sha256", "model_sha256", "model_weights_sha256", "params", "max_new", "error"};
      for (String k : keys) if (j.containsKey(k)) m.put(k, j.get(k));
    } else {
      m.put("ok", false);
    }
    m.put("exit", po.exit);
    m.put("timed_out", po.timedOut);
    m.put("wall_ms", po.ms);
    if (po.stderr != null && !po.stderr.trim().isEmpty()) m.put("stderr_tail", tail(po.stderr, 400));
    return m;
  }

  static String tail(String s, int n) { return s.length() <= n ? s : s.substring(s.length() - n); }

  // ------------------------------------------------------------------ narrow task helpers (same rules as H5-Chat preview)
  static boolean hasDigit(String s) { for (int i = 0; i < s.length(); i++) { char c = s.charAt(i); if (c >= '0' && c <= '9') return true; } return false; }

  static boolean looksArithmetic(String prompt) {
    if (prompt == null || !hasDigit(prompt)) return false;
    String low = prompt.toLowerCase(Locale.ROOT);
    String[] cues = {"r0", "r1", "r2", "register", "寄存器", "模 16", "模16", "mod 16", "mod16", "modulo 16",
        "加上", "减去", "异或", "add ", "subtract", "xor", "初值", "初始", "执行", "apply"};
    for (String c : cues) if (low.contains(c)) return true;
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

  static boolean isAsciiAlnum(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'); }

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

  static String esc(String s) {
    if (s == null) return "";
    StringBuilder sb = new StringBuilder();
    for (int i = 0; i < s.length(); i++) {
      char c = s.charAt(i);
      if (c == '"' || c == '\\') sb.append('\\').append(c);
      else if (c == '\n') sb.append("\\n");
      else if (c < 32) sb.append(' ');
      else sb.append(c);
    }
    return sb.toString();
  }

  static String jarr(int[] a) {
    if (a == null) return "null";
    StringBuilder sb = new StringBuilder("[");
    for (int i = 0; i < a.length; i++) { if (i > 0) sb.append(','); sb.append(a[i]); }
    return sb.append(']').toString();
  }

  static String countState(String text, char target, int answer, boolean verified) {
    return "{\"task\":\"count_char\",\"text\":\"" + esc(text) + "\",\"target\":\"" + esc(String.valueOf(target)) + "\",\"answer\":" + answer + ",\"verified\":" + verified + "}";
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

  static List<Integer> intList(int[] a) { List<Integer> l = new ArrayList<Integer>(); if (a != null) for (int v : a) l.add(v); return l; }

  // ------------------------------------------------------------------ small utilities
  static PrintStream utf8(OutputStream os) {
    try { return new PrintStream(os, true, "UTF-8"); } catch (UnsupportedEncodingException e) { throw new RuntimeException(e); }
  }

  static void jsonOut(OutputStream os, Object o) {
    PrintStream out = utf8(os); out.println(Json.write(o)); out.flush();
  }

  static String sha256(File f) throws Exception {
    MessageDigest md = MessageDigest.getInstance("SHA-256");
    InputStream in = new FileInputStream(f);
    try { byte[] buf = new byte[1 << 16]; int n; while ((n = in.read(buf)) > 0) md.update(buf, 0, n); } finally { in.close(); }
    byte[] d = md.digest();
    StringBuilder sb = new StringBuilder(); for (byte b : d) sb.append(String.format("%02x", b & 0xff));
    return sb.toString();
  }

  static boolean bool(Object o, boolean dflt) { return o instanceof Boolean ? (Boolean) o : dflt; }

  @SuppressWarnings("unchecked")
  static Map<String, Object> parseObjectLoose(String out) {
    if (out == null) return null;
    String s = out.trim();
    try { Object o = Json.parse(s); if (o instanceof Map) return (Map<String, Object>) o; } catch (Exception ignored) {}
    String[] lines = s.split("\\r?\\n");
    for (int i = lines.length - 1; i >= 0; i--) {
      String l = lines[i].trim();
      if (!l.startsWith("{")) continue;
      try { Object o = Json.parse(l); if (o instanceof Map) return (Map<String, Object>) o; } catch (Exception ignored) {}
    }
    return null;
  }

  // ------------------------------------------------------------------ minimal JSON (no external deps)
  static final class Json {
    static Object parse(String s) { P p = new P(s); Object v = p.value(); p.ws(); if (p.i != s.length()) throw p.err("trailing data"); return v; }

    static final class P {
      final String s; int i;
      P(String s) { this.s = s; }
      IllegalArgumentException err(String m) { return new IllegalArgumentException("JSON " + m + " at " + i); }
      void ws() { while (i < s.length() && Character.isWhitespace(s.charAt(i))) i++; }
      Object value() {
        ws(); if (i >= s.length()) throw err("eof");
        char c = s.charAt(i);
        if (c == '{') return object();
        if (c == '[') return array();
        if (c == '"') return string();
        if (c == 't') { lit("true"); return Boolean.TRUE; }
        if (c == 'f') { lit("false"); return Boolean.FALSE; }
        if (c == 'n') { lit("null"); return null; }
        if (c == '-' || (c >= '0' && c <= '9')) return number();
        throw err("unexpected char '" + c + "'");
      }
      void lit(String w) { if (!s.startsWith(w, i)) throw err("expected " + w); i += w.length(); }
      Map<String, Object> object() {
        Map<String, Object> m = new LinkedHashMap<String, Object>();
        i++; ws(); if (i < s.length() && s.charAt(i) == '}') { i++; return m; }
        while (true) {
          ws(); if (i >= s.length() || s.charAt(i) != '"') throw err("expected key");
          String k = string(); ws(); if (i >= s.length() || s.charAt(i) != ':') throw err("expected ':'"); i++;
          Object v = value(); m.put(k, v); ws();
          if (i >= s.length()) throw err("eof in object");
          char c = s.charAt(i++);
          if (c == '}') return m;
          if (c != ',') throw err("expected ',' or '}'");
        }
      }
      List<Object> array() {
        List<Object> a = new ArrayList<Object>();
        i++; ws(); if (i < s.length() && s.charAt(i) == ']') { i++; return a; }
        while (true) {
          a.add(value()); ws();
          if (i >= s.length()) throw err("eof in array");
          char c = s.charAt(i++);
          if (c == ']') return a;
          if (c != ',') throw err("expected ',' or ']'");
        }
      }
      String string() {
        i++; StringBuilder sb = new StringBuilder();
        while (true) {
          if (i >= s.length()) throw err("eof in string");
          char c = s.charAt(i++);
          if (c == '"') return sb.toString();
          if (c == '\\') {
            if (i >= s.length()) throw err("eof in escape");
            char e = s.charAt(i++);
            if (e == '"') sb.append('"');
            else if (e == '\\') sb.append('\\');
            else if (e == '/') sb.append('/');
            else if (e == 'b') sb.append('\b');
            else if (e == 'f') sb.append('\f');
            else if (e == 'n') sb.append('\n');
            else if (e == 'r') sb.append('\r');
            else if (e == 't') sb.append('\t');
            else if (e == 'u') {
              if (i + 4 > s.length()) throw err("bad \\u");
              sb.append((char) Integer.parseInt(s.substring(i, i + 4), 16)); i += 4;
            } else throw err("bad escape");
          } else sb.append(c);
        }
      }
      Object number() {
        int st = i;
        if (s.charAt(i) == '-') i++;
        while (i < s.length() && Character.isDigit(s.charAt(i))) i++;
        boolean flt = false;
        if (i < s.length() && s.charAt(i) == '.') { flt = true; i++; while (i < s.length() && Character.isDigit(s.charAt(i))) i++; }
        if (i < s.length() && (s.charAt(i) == 'e' || s.charAt(i) == 'E')) { flt = true; i++; if (i < s.length() && (s.charAt(i) == '+' || s.charAt(i) == '-')) i++; while (i < s.length() && Character.isDigit(s.charAt(i))) i++; }
        String n = s.substring(st, i);
        if (!flt) { try { return Long.valueOf(Long.parseLong(n)); } catch (NumberFormatException ignored) {} }
        return Double.valueOf(Double.parseDouble(n));
      }
    }

    static String write(Object o) { StringBuilder sb = new StringBuilder(); w(o, sb); return sb.toString(); }

    static void w(Object o, StringBuilder sb) {
      if (o == null) { sb.append("null"); return; }
      if (o instanceof Boolean) { sb.append(o.toString()); return; }
      if (o instanceof Number) {
        if (o instanceof Double || o instanceof Float) { double d = ((Number) o).doubleValue(); if (d == Math.rint(d) && !Double.isInfinite(d) && Math.abs(d) < 1e15) sb.append((long) d); else sb.append(d); }
        else sb.append(o.toString());
        return;
      }
      if (o instanceof String) { ws((String) o, sb); return; }
      if (o instanceof Map) {
        sb.append('{'); boolean first = true;
        for (Object e0 : ((Map<?, ?>) o).entrySet()) {
          Map.Entry<?, ?> e = (Map.Entry<?, ?>) e0;
          if (!first) sb.append(','); first = false;
          ws(String.valueOf(e.getKey()), sb); sb.append(':'); w(e.getValue(), sb);
        }
        sb.append('}'); return;
      }
      if (o instanceof Iterable) {
        sb.append('['); boolean first = true;
        for (Object v : (Iterable<?>) o) { if (!first) sb.append(','); first = false; w(v, sb); }
        sb.append(']'); return;
      }
      if (o instanceof int[]) { int[] a = (int[]) o; sb.append('['); for (int i = 0; i < a.length; i++) { if (i > 0) sb.append(','); sb.append(a[i]); } sb.append(']'); return; }
      ws(String.valueOf(o), sb);
    }

    static void ws(String s, StringBuilder sb) {
      sb.append('"');
      for (int i = 0; i < s.length(); i++) {
        char c = s.charAt(i);
        if (c == '"') sb.append("\\\"");
        else if (c == '\\') sb.append("\\\\");
        else if (c == '\n') sb.append("\\n");
        else if (c == '\r') sb.append("\\r");
        else if (c == '\t') sb.append("\\t");
        else if (c == '\b') sb.append("\\b");
        else if (c == '\f') sb.append("\\f");
        else if (c < 0x20) sb.append(String.format("\\u%04x", (int) c));
        else sb.append(c);
      }
      sb.append('"');
    }
  }
}
