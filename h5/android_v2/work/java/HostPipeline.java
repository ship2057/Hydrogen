import org.hydrogen.h5.H5S;
import org.hydrogen.h5.H5R;
import java.util.Arrays;

/** Host-side reference runner using the exact pure-Java H5-R/H5-S classes bundled in the APK. */
public class HostPipeline {
  static final String[] OP_NAMES = {"set", "add", "xor", "sub"};
  static final boolean H5O_QUESTION_ADAPTER = false;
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
    String[] cues = {"r0", "r1", "register", "寄存器", "模 16", "模16", "mod 16", "mod16", "加上", "减去", "异或", "加 ", "减 ", "add ", "subtract", "xor", "初值", "初始", "开始", "start", "begin", "执行", "apply", "increase", "decrease", "compute", "calculate", "计算", "求 "};
    for (String c : cues) if (low.contains(c)) return true;
    return false;
  }
  static boolean hasCountCue(String prompt) {
    String low = prompt.toLowerCase(java.util.Locale.ROOT);
    String[] cues = {"how many", "how often", "count", "number of", "occurrences", "frequency", "how many times", "几个", "多少", "几次", "次数", "统计", "数一数", "数出", "数一下", "数量", "频率", "一共出现", "出现了", "共有"};
    for (String c : cues) if (low.contains(c)) return true;
    return false;
  }
  static boolean validCountRoute(H5R.Route r, String prompt) {
    if (r == null || !"count_char".equals(r.task) || r.text == null) return false;
    String t = r.text; if (t.length() < 2 || t.length() > 32) return false;
    boolean alnum = false; for (int i = 0; i < t.length(); i++) { char c = t.charAt(i); if (c < 32 || c > 126) return false; if (Character.isLetterOrDigit(c)) alnum = true; }
    if (!alnum || !Character.isLetterOrDigit(r.target)) return false;
    return prompt.contains(t) && prompt.contains(String.valueOf(r.target)) && hasCountCue(prompt);
  }
  static String h5oQuestion(String question, H5R.Route route) {
    if (!H5O_QUESTION_ADAPTER || route == null || !"register".equals(route.task) || route.program == null) return question;
    int k = route.program.length;
    if (k >= 4) return "执行这段寄存器程序后，结果是什么？";
    if (k >= 2 && route.program[0][0] == 0 && route.program[0][1] == 0 && route.program[1][1] == 0) {
      int a = route.program[0][2], op = route.program[1][0], b = route.program[1][2];
      if (op == 1) return "请计算：" + a + " + " + b + "。";
      if (op == 3) return "请计算：" + a + " - " + b + "。";
    }
    return "执行这段寄存器程序后，结果是什么？";
  }
  static int[] simulateRegister(int[] init, int[][] prog) {
    int[] r = new int[8]; for (int i = 0; i < 8; i++) r[i] = init[i] & 15;
    for (int[] p : prog) { int op = p[0], tg = p[1], ag = p[2] & 15; if (op == 0) r[tg] = ag; else if (op == 1) r[tg] = (r[tg] + ag) & 15; else if (op == 2) r[tg] = (r[tg] ^ ag) & 15; else if (op == 3) r[tg] = (r[tg] - ag) & 15; }
    return r;
  }
  static int countExact(String text, char target) { int c = 0; for (int i = 0; i < text.length(); i++) if (text.charAt(i) == target) c++; return c; }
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
    H5S h5s = H5S.load(sBin); H5R h5r = H5R.load(rBin, itos);
    H5R.Route route = null; int[] toks = null; int[] src = null; boolean onDomain = false; String gate = ""; boolean routeOff = "route_off".equals(ablation);
    if (!routeOff) {
      src = h5r.tokenize(prompt); toks = h5r.generate(src); route = H5R.decodeRoute(toks);
      if (route != null) {
        if ("count_char".equals(route.task)) { onDomain = validCountRoute(route, prompt); gate = onDomain ? "count_char: valid route (text+target in prompt + count cue)" : "count_char: rejected (invalid route/text/target/cue)"; }
        else if ("register".equals(route.task)) { onDomain = looksArithmetic(prompt); gate = onDomain ? "register: arithmetic/mod-16 prompt" : "register: rejected (not an arithmetic/mod-16 prompt)"; }
      } else gate = "route decode failed";
    } else gate = "route_off ablation";
    String stateTask = "", stateJson = ""; int countAns = -1, countTruth = -1; int[] regs = null, truth = null;
    if (onDomain && !routeOff) {
      int mode = "h5s_off".equals(ablation) ? H5S.MODE_STATE_ZERO : H5S.MODE_FULL;
      if ("count_char".equals(route.task)) { countAns = h5s.countChar(route.text, route.target, mode); countTruth = countExact(route.text, route.target); stateTask = "count_char"; stateJson = countState(route.text, route.target, countAns, countAns == countTruth); }
      else { regs = h5s.register(route.init, route.program, mode); truth = simulateRegister(route.init, route.program); stateTask = looksArithmetic(prompt) ? "arith" : "register"; stateJson = registerState(stateTask, route.init, route.program, regs, Arrays.equals(regs, truth)); }
    } else { if (routeOff) { stateTask = "abstain"; stateJson = "{\"task\":\"abstain\",\"reason\":\"invalid_route\",\"verified\":false}"; } else { stateTask = "chat"; stateJson = "{\"task\":\"chat\"}"; } }
    String h5oQ = "state_drop".equals(ablation) ? prompt : h5oQuestion(prompt, onDomain ? route : null);
    String h5oPrompt = "state_drop".equals(ablation) ? prompt : "[STATE]" + stateJson + "[/STATE]\n" + h5oQ;
    System.out.println("{\"prompt\":\"" + esc(prompt) + "\",\"ablation\":\"" + asc(ablation) + "\",\"src_ids\":" + jarr(src) + ",\"route_tokens\":" + jarr(toks) + ",\"route\":" + (route != null ? "\"" + esc(route.toStr()) + "\"" : "null") + ",\"route_task\":" + (route != null ? "\"" + asc(route.task) + "\"" : "null") + ",\"gate\":\"" + esc(gate) + "\",\"on_domain\":" + onDomain + ",\"state_task\":\"" + asc(stateTask) + "\",\"state_json\":\"" + esc(stateJson) + "\",\"h5o_question\":\"" + esc(h5oQ) + "\",\"h5s_count_answer\":" + countAns + ",\"h5s_count_truth\":" + countTruth + ",\"h5s_registers\":" + jarr(regs) + ",\"h5s_truth_registers\":" + jarr(truth) + ",\"h5o_prompt\":\"" + esc(h5oPrompt) + "\"}");
  }
  static String asc(String s) { return s == null ? "" : s; }
}
