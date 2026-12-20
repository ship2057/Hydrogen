import org.hydrogen.h5.H5S;
import org.hydrogen.h5.H5R;
import java.util.Arrays;

/** Host-side reference runner using the exact pure-Java H5-R/H5-S classes bundled in the APK (narrow-preview policy). */
public class HostPipeline {
  static final String[] OP_NAMES = {"set", "add", "xor", "sub"};
  static final String LOCAL_UNKNOWN = "我不知道。这个问题不在 H5-Chat narrow-preview 的能力范围内：它只做字符计数和模 16 寄存器/算术计算，其他问题不作答、不猜测。";
  static String esc(String s) {
    if (s == null) return "";
    StringBuilder sb = new StringBuilder();
    for (int i = 0; i < s.length(); i++) { char c = s.charAt(i); if (c == '"' || c == '\\') sb.append('\\').append(c); else if (c == '\n') sb.append("\\n"); else if (c < 32) sb.append(' '); else sb.append(c); }
    return sb.toString();
  }
  static String jarr(int[] a) {
    if (a == null) return "null";
    StringBuilder sb = new StringBuilder("["); for (int i = 0; i < a.length; i++) { if (i > 0) sb.append(','); sb.append(a[i]); } return sb.append(']').toString();
  }
  static boolean hasDigit(String s) { for (int i = 0; i < s.length(); i++) { char c = s.charAt(i); if (c >= '0' && c <= '9') return true; } return false; }
  static boolean looksArithmetic(String prompt) {
    if (prompt == null || !hasDigit(prompt)) return false;
    String low = prompt.toLowerCase(java.util.Locale.ROOT);
    String[] cues = {"r0", "r1", "r2", "register", "寄存器", "模 16", "模16", "mod 16", "mod16", "modulo 16", "加上", "减去", "异或", "add ", "subtract", "xor", "初值", "初始", "执行", "apply"};
    for (String c : cues) if (low.contains(c)) return true;
    return false;
  }
  static boolean hasCountCue(String prompt) {
    String low = prompt.toLowerCase(java.util.Locale.ROOT);
    String[] cues = {"how many", "how often", "count", "number of", "occurrences", "frequency", "how many times", "几个", "多少", "几次", "次数", "统计", "数一数", "数出", "数一下", "数量", "频率", "一共出现", "出现了", "共有"};
    for (String c : cues) if (low.contains(c)) return true;
    return false;
  }
  static boolean hasDigitCue(String prompt) {
    String low = prompt.toLowerCase(java.util.Locale.ROOT);
    String[] cues = {"数字", "digit", "digits", "numeric", "number of digits", "numbers in"};
    for (String c : cues) if (low.contains(c)) return true;
    return false;
  }
  static boolean isAsciiAlnum(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'); }
  static boolean wordBounded(String prompt, String text) {
    if (prompt == null || text == null || text.isEmpty()) return false;
    int from = 0;
    while (true) {
      int idx = prompt.indexOf(text, from); if (idx < 0) return false;
      boolean leftOk = idx == 0 || !isAsciiAlnum(prompt.charAt(idx - 1));
      int end = idx + text.length();
      boolean rightOk = end >= prompt.length() || !isAsciiAlnum(prompt.charAt(end));
      if (leftOk && rightOk) return true;
      from = idx + 1;
    }
  }
  static String countRouteRejectReason(H5R.Route r, String prompt) {
    if (r == null || !"count_char".equals(r.task) || r.text == null) return "invalid_count_route";
    String t = r.text; if (t.length() < 2 || t.length() > 32) return "invalid_text_length";
    boolean alnum = false; for (int i = 0; i < t.length(); i++) { char c = t.charAt(i); if (c < 32 || c > 126) return "invalid_text_chars"; if (Character.isLetterOrDigit(c)) alnum = true; }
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
    int[] r = new int[8]; for (int i = 0; i < 8; i++) r[i] = init[i] & 15;
    for (int[] p : prog) { int op = p[0], tg = p[1], ag = p[2] & 15; if (op == 0) r[tg] = ag; else if (op == 1) r[tg] = (r[tg] + ag) & 15; else if (op == 2) r[tg] = (r[tg] ^ ag) & 15; else if (op == 3) r[tg] = (r[tg] - ag) & 15; }
    return r;
  }
  static int countExact(String text, char target) { int c = 0; for (int i = 0; i < text.length(); i++) if (text.charAt(i) == target) c++; return c; }
  static boolean looksDegenerate(String t) {
    if (t == null) return true; String s = t.trim(); if (s.isEmpty()) return true;
    int n = s.length(), maxRun = 1, run = 1; boolean hasContent = false; boolean[] seen = new boolean[65536]; int distinct = 0;
    for (int i = 0; i < n; i++) { char c = s.charAt(i); if (Character.isLetterOrDigit(c) || (c >= 0x4e00 && c <= 0x9fff)) hasContent = true; if (!seen[c]) { seen[c] = true; distinct++; } if (i > 0 && c == s.charAt(i - 1)) { run++; if (run > maxRun) maxRun = run; } else run = 1; }
    if (!hasContent) return true; if (maxRun >= 8) return true; if (n >= 24 && distinct <= 5) return true; return false;
  }
  static String countState(String text, char target, int answer, boolean verified) {
    return "{\"task\":\"count_char\",\"text\":\"" + esc(text) + "\",\"target\":\"" + esc(String.valueOf(target)) + "\",\"answer\":" + answer + ",\"verified\":" + verified + "}";
  }
  static String registerState(String task, int[] init, int[][] prog, int[] regs, boolean verified) {
    StringBuilder sb = new StringBuilder(); sb.append("{\"task\":\"").append(task).append("\",\"init\":[");
    for (int i = 0; i < init.length; i++) { if (i > 0) sb.append(','); sb.append(init[i]); }
    sb.append("],\"program\":[");
    for (int i = 0; i < prog.length; i++) { if (i > 0) sb.append(','); sb.append("[\"").append(OP_NAMES[prog[i][0]]).append("\",").append(prog[i][1]).append(',').append(prog[i][2]).append(']'); }
    sb.append("],\"registers\":["); for (int i = 0; i < regs.length; i++) { if (i > 0) sb.append(','); sb.append(regs[i]); }
    sb.append("],\"answer\":").append(regs[0]).append(",\"verified\":").append(verified).append('}'); return sb.toString();
  }
  public static void main(String[] args) throws Exception {
    String sBin = args[0], rBin = args[1], itos = args[2], prompt = args[3], ablation = args.length > 4 ? args[4] : "none";
    if (!"h5s_off".equals(ablation) && !"route_off".equals(ablation)) ablation = "none";
    H5S h5s = H5S.load(sBin); H5R h5r = H5R.load(rBin, itos);
    H5R.Route route = null; int[] toks = null; int[] src = null; boolean onDomain = false; String gate = ""; boolean routeOff = "route_off".equals(ablation); String abstainReason = "";
    int h5rMs = 0, h5sMs = 0;
    if (!routeOff) {
      long t0 = System.currentTimeMillis(); src = h5r.tokenize(prompt); toks = h5r.generate(src); route = H5R.decodeRoute(toks); h5rMs = (int)(System.currentTimeMillis() - t0);
      if (route != null) {
        if ("count_char".equals(route.task)) { String reason = countRouteRejectReason(route, prompt); onDomain = reason == null; gate = onDomain ? "count_char: valid route (whole-word text + letter target + count cue)" : "count_char: rejected (" + reason + ")"; if (!onDomain) abstainReason = reason; }
        else if ("register".equals(route.task)) { onDomain = looksArithmetic(prompt); gate = onDomain ? "register: arithmetic/mod-16 prompt" : "register: rejected (not an arithmetic/mod-16 prompt)"; if (!onDomain) abstainReason = "not_arithmetic_or_register_prompt"; }
        else { gate = "route: unsupported task"; abstainReason = "unsupported_route_task"; }
      } else { gate = "route decode failed"; abstainReason = "route_decode_failed"; }
    } else { gate = "route_off ablation"; abstainReason = "route_off"; }
    String stateTask = "", stateJson = ""; int countAns = -1, countTruth = -1; int[] regs = null, truth = null; boolean h5sRan = false, h5oRan = false; String guard = "none"; boolean fallback = false; String finalText = ""; String h5oQuestion = ""; String error = "";
    boolean domain = onDomain && !routeOff;
    if (domain) {
      long t0 = System.currentTimeMillis(); int mode = "h5s_off".equals(ablation) ? H5S.MODE_STATE_ZERO : H5S.MODE_FULL; boolean verified;
      if ("count_char".equals(route.task)) { countAns = h5s.countChar(route.text, route.target, mode); countTruth = countExact(route.text, route.target); verified = countAns == countTruth; stateTask = "count_char"; stateJson = countState(route.text, route.target, countAns, verified); }
      else { regs = h5s.register(route.init, route.program, mode); truth = simulateRegister(route.init, route.program); verified = Arrays.equals(regs, truth); stateTask = looksArithmetic(prompt) ? "arith" : "register"; stateJson = registerState(stateTask, route.init, route.program, regs, verified); }
      h5sRan = true; h5sMs = (int)(System.currentTimeMillis() - t0);
      if (!verified && !"h5s_off".equals(ablation)) { domain = false; abstainReason = "h5s_verification_failed"; gate = gate + " -> H5-S verification failed"; }
    }
    String h5oPrompt = "";
    if (domain) {
      onDomain = true; h5oQuestion = prompt; h5oPrompt = "[STATE]" + stateJson + "[/STATE]\n" + prompt; h5oRan = true;
      // Host runner returns the [STATE] prompt; host_reference_v2.py invokes host h2cli for it.
    } else {
      onDomain = false; stateTask = "abstain"; if (abstainReason == null || abstainReason.isEmpty()) abstainReason = routeOff ? "route_off" : "gate_rejected";
      stateJson = "{\"task\":\"abstain\",\"reason\":\"" + esc(abstainReason) + "\",\"verified\":false}";
      finalText = LOCAL_UNKNOWN; h5oRan = false; h5oQuestion = ""; h5oPrompt = "";
    }
    StringBuilder sb = new StringBuilder();
    sb.append("{\"prompt\":\"").append(esc(prompt)).append("\",\"ablation\":\"").append(esc(ablation)).append("\",\"routeOff\":").append(routeOff);
    sb.append(",\"src_ids\":").append(jarr(src)).append(",\"route_tokens\":").append(jarr(toks));
    sb.append(",\"route\":").append(route != null ? "\"" + esc(route.toStr()) + "\"" : "null");
    sb.append(",\"route_task\":").append(route != null ? "\"" + route.task + "\"" : "null");
    sb.append(",\"gate\":\"").append(esc(gate)).append("\",\"on_domain\":").append(onDomain);
    sb.append(",\"state_task\":\"").append(stateTask).append("\",\"state_json\":\"").append(esc(stateJson)).append("\"");
    sb.append(",\"h5s_count_answer\":").append(countAns).append(",\"h5s_count_truth\":").append(countTruth);
    sb.append(",\"h5s_registers\":").append(jarr(regs)).append(",\"h5s_truth_registers\":").append(jarr(truth));
    sb.append(",\"h5s_ms\":").append(h5sMs).append(",\"h5r_ms\":").append(h5rMs);
    sb.append(",\"h5s_ran\":").append(h5sRan).append(",\"h5o_called\":").append(h5oRan);
    sb.append(",\"abstain_reason\":\"").append(esc(abstainReason)).append("\"");
    sb.append(",\"local_safe_text\":\"").append(esc(LOCAL_UNKNOWN)).append("\"");
    sb.append(",\"h5o_question\":\"").append(esc(h5oQuestion)).append("\",\"final_text\":\"").append(esc(finalText)).append("\"");
    sb.append(",\"guard\":\"").append(guard).append("\",\"fallback\":").append(fallback).append(",\"error\":\"").append(esc(error)).append("\"");
    sb.append(",\"h5o_prompt\":\"").append(esc(h5oPrompt)).append("\"}");
    System.out.println(sb.toString());
  }
}