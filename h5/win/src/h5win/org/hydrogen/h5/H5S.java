package org.hydrogen.h5;

import java.io.IOException;
import java.util.Map;

/**
 * Hydrogen H5-S v2 state core, pure-Java port (no attention, no KV cache).
 * 128 cells x d=128; task-addressed ring regions: count_char = 32 tape + 33 counter cells,
 * register = 8 cells, IR = 4 stack cells. Each step updates cells from
 * (h, neighbor mean, broadcast u, cell embedding, 4 flags) via 2-layer MLP + gated residual.
 * Weights are new H5-S v2 weights (645,249 params); never H3/H4.
 */
public final class H5S {
  public static final int D = 128, HID = 256, N = 128;
  public static final int MAXT = 32, V = 16, R_REGS = 8;
  public static final int TAPE0 = 0, TAPE_N = 32, CNT0 = 32, CNT_N = 33, STK_N = 4;
  public static final String MAGIC = "H5S2";

  // ablation modes (match h5s_v2_core.forward_* mode strings)
  public static final int MODE_FULL = 0, MODE_STATE_ZERO = 1, MODE_INIT_ZERO = 2, MODE_ANSWER_ZERO = 3,
      MODE_INPUT_ZERO = 4, MODE_TAPE_ZERO = 5, MODE_NO_NEIGHBOR = 6;

  // embeddings
  float[] charEmb, targetEmb, taskEmb, ropEmb, regEmb, argEmb, irOpEmb, irArgEmb, regValEmb;
  float[] cellTypeEmb, stackPos, startVec;
  // input projections
  float[] charInW, charInB, targetInW, targetInB, instInW0, instInB0, instInW2, instInB2;
  float[] irInW0, irInB0, irInW2, irInB2, tapeInW, tapeInB;
  // cell update
  float[] fc1W, fc1B, fc2W, fc2B, lnW, lnB, candW, candB, gateW, gateB, skipHW, skipHB, skipMW, skipMB, skipUW, skipUB;
  // heads
  float[] countHeadW, countHeadB, regHeadW, regHeadB, stackHeadW, stackHeadB, tapeHeadW, tapeHeadB;

  // fixed region geometry
  final int[] cntPrev = new int[65], cntNext = new int[65];
  final float[] cntPm = new float[65], cntNm = new float[65];
  final int[] regPrev = new int[8], regNext = new int[8];
  final float[] regPm = new float[8], regNm = new float[8];
  final int[] irPrev = new int[4], irNext = new int[4];
  final float[] irPm = new float[4], irNm = new float[4];
  final float[] eCount = new float[65 * D];
  final float[] eReg = new float[8 * D];
  final float[] eIr = new float[4 * D];

  // scratch
  final float[] u = new float[D], tmpD = new float[D], targetPart = new float[D];
  final float[] x = new float[4 * D + 4], hidden = new float[HID], lnOut = new float[HID];
  final float[] msg = new float[N * D], hNew = new float[N * D];
  final float[] skipU = new float[D];
  final float[] buf3D = new float[3 * D], buf2D = new float[2 * D];
  // last debug/outputs
  public float[] lastLogits;
  public float[] lastState;

  private H5S() {
    for (int i = 0; i < TAPE_N; i++) { cntPrev[i] = i > 0 ? i - 1 : i; cntPm[i] = i > 0 ? 1f : 0f; cntNext[i] = i < TAPE_N - 1 ? i + 1 : i; cntNm[i] = i < TAPE_N - 1 ? 1f : 0f; }
    for (int j = 0; j < CNT_N; j++) { int i = TAPE_N + j; cntPrev[i] = j > 0 ? i - 1 : i; cntPm[i] = j > 0 ? 1f : 0f; cntNext[i] = j < CNT_N - 1 ? i + 1 : i; cntNm[i] = j < CNT_N - 1 ? 1f : 0f; }
    for (int i = 0; i < 8; i++) { regPrev[i] = i > 0 ? i - 1 : i; regPm[i] = i > 0 ? 1f : 0f; regNext[i] = i < 7 ? i + 1 : i; regNm[i] = i < 7 ? 1f : 0f; }
    for (int i = 0; i < 4; i++) { irPrev[i] = i > 0 ? i - 1 : i; irPm[i] = i > 0 ? 1f : 0f; irNext[i] = i < 3 ? i + 1 : i; irNm[i] = i < 3 ? 1f : 0f; }
  }

  private static float[] need(Map<String, float[]> t, String name) {
    float[] a = t.get(name);
    if (a == null) throw new IllegalStateException("H5-S weight missing: " + name);
    return a;
  }

  public static H5S load(String path) throws IOException {
    return from(H5Bundle.load(path));
  }

  public static H5S from(H5Bundle b) {
    if (!MAGIC.equals(b.magic)) throw new IllegalStateException("not an H5S2 bundle: " + b.magic);
    Map<String, float[]> t = b.tensors;
    H5S m = new H5S();
    m.charEmb = need(t, "char_emb.weight"); m.targetEmb = need(t, "target_emb.weight"); m.taskEmb = need(t, "task_emb.weight");
    m.ropEmb = need(t, "rop_emb.weight"); m.regEmb = need(t, "reg_emb.weight"); m.argEmb = need(t, "arg_emb.weight");
    m.irOpEmb = need(t, "ir_op_emb.weight"); m.irArgEmb = need(t, "ir_arg_emb.weight"); m.regValEmb = need(t, "reg_val_emb.weight");
    m.cellTypeEmb = need(t, "cell_type_emb"); m.stackPos = need(t, "stack_pos"); m.startVec = need(t, "start_vec");
    m.charInW = need(t, "char_in.weight"); m.charInB = need(t, "char_in.bias");
    m.targetInW = need(t, "target_in.weight"); m.targetInB = need(t, "target_in.bias");
    m.instInW0 = need(t, "inst_in.0.weight"); m.instInB0 = need(t, "inst_in.0.bias");
    m.instInW2 = need(t, "inst_in.2.weight"); m.instInB2 = need(t, "inst_in.2.bias");
    m.irInW0 = need(t, "ir_in.0.weight"); m.irInB0 = need(t, "ir_in.0.bias");
    m.irInW2 = need(t, "ir_in.2.weight"); m.irInB2 = need(t, "ir_in.2.bias");
    m.tapeInW = need(t, "tape_in.weight"); m.tapeInB = need(t, "tape_in.bias");
    m.fc1W = need(t, "fc1.weight"); m.fc1B = need(t, "fc1.bias");
    m.fc2W = need(t, "fc2.weight"); m.fc2B = need(t, "fc2.bias");
    m.lnW = need(t, "ln.weight"); m.lnB = need(t, "ln.bias");
    m.candW = need(t, "cand.weight"); m.candB = need(t, "cand.bias");
    m.gateW = need(t, "gate.weight"); m.gateB = need(t, "gate.bias");
    m.skipHW = need(t, "skip_h.weight"); m.skipHB = need(t, "skip_h.bias");
    m.skipMW = need(t, "skip_m.weight"); m.skipMB = need(t, "skip_m.bias");
    m.skipUW = need(t, "skip_u.weight"); m.skipUB = need(t, "skip_u.bias");
    m.countHeadW = need(t, "count_head.weight"); m.countHeadB = need(t, "count_head.bias");
    m.regHeadW = need(t, "reg_head.weight"); m.regHeadB = need(t, "reg_head.bias");
    m.stackHeadW = need(t, "stack_head.weight"); m.stackHeadB = need(t, "stack_head.bias");
    m.tapeHeadW = t.get("tape_head.weight"); m.tapeHeadB = t.get("tape_head.bias");
    // precompute region cell embeddings (type_idx: tape=0, counter=1, reg=2, stack=3)
    for (int i = 0; i < 65; i++) {
      int ty = i < TAPE_N ? 0 : 1;
      System.arraycopy(m.cellTypeEmb, ty * D, m.eCount, i * D, D);
    }
    for (int i = 0; i < 8; i++) System.arraycopy(m.cellTypeEmb, 2 * D, m.eReg, i * D, D);
    for (int i = 0; i < 4; i++) {
      for (int k = 0; k < D; k++) m.eIr[i * D + k] = m.cellTypeEmb[3 * D + k] + m.stackPos[i * D + k];
    }
    return m;
  }

  // ---------------------------------------------------------------- math helpers
  static float gelu(float v) {
    // exact GELU: 0.5*x*(1+erf(x/sqrt(2))), erf via Abramowitz-Stegun 7.1.26 (|err|<1.5e-7)
    float x = v * 0.7071067811865476f;
    float ax = Math.abs(x);
    float t = 1f / (1f + 0.3275911f * ax);
    float y = 1f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * (float) Math.exp(-ax * ax);
    float erf = x >= 0 ? y : -y;
    return 0.5f * v * (1f + erf);
  }

  static float sigmoid(float v) { return 1f / (1f + (float) Math.exp(-v)); }

  /** y[out] = W[out][in] * x + b (W row-major). */
  static void linear(float[] W, float[] b, int out, int in, float[] x, float[] y, int yOff) {
    for (int o = 0; o < out; o++) {
      int wo = o * in;
      float s = 0f;
      for (int i = 0; i < in; i++) s += W[wo + i] * x[i];
      y[yOff + o] = s + (b != null ? b[o] : 0f);
    }
  }

  static void linear3(float[] W, float[] b, int out, int in, float[] x, int xOff, float[] y, int yOff) {
    for (int o = 0; o < out; o++) {
      int wo = o * in;
      float s = 0f;
      for (int i = 0; i < in; i++) s += W[wo + i] * x[xOff + i];
      y[yOff + o] = s + (b != null ? b[o] : 0f);
    }
  }

  static void layernorm(float[] v, float[] w, float[] b, int n) {
    float mean = 0f;
    for (int i = 0; i < n; i++) mean += v[i];
    mean /= n;
    float var = 0f;
    for (int i = 0; i < n; i++) { float d = v[i] - mean; var += d * d; }
    var /= n;
    float inv = 1f / (float) Math.sqrt(var + 1e-5f);
    for (int i = 0; i < n; i++) v[i] = (v[i] - mean) * inv * w[i] + b[i];
  }

  static int argmax(float[] a, int off, int n) {
    int best = 0; float bv = a[off];
    for (int i = 1; i < n; i++) if (a[off + i] > bv) { bv = a[off + i]; best = i; }
    return best;
  }

  static void embed(float[] table, int idx, float[] dst, int dstOff) {
    System.arraycopy(table, idx * D, dst, dstOff, D);
  }

  /** One cell update over n cells. flags: n*4 (may be null -> zeros). g: prev/next/pm/nm arrays or nulls for full-ring semantics. */
  void step(float[] h, int n, float[] u, float[] e, float[] flags, int[] prev, int[] next, float[] pm, float[] nm, int mode) {
    boolean noNb = mode == MODE_NO_NEIGHBOR;
    if (mode == MODE_INPUT_ZERO) java.util.Arrays.fill(u, 0f);
    // neighbor mean
    if (noNb) {
      java.util.Arrays.fill(msg, 0, n * D, 0f);
    } else {
      for (int i = 0; i < n; i++) {
        int p = prev[i], nx = next[i]; float fp = pm[i], fn = nm[i];
        int io = i * D, po = p * D, no = nx * D;
        for (int k = 0; k < D; k++) msg[io + k] = 0.5f * (fp * h[po + k] + fn * h[no + k]);
      }
    }
    // skip_u once
    linear(skipUW, skipUB, D, D, u, skipU, 0);
    for (int i = 0; i < n; i++) {
      int io = i * D;
      System.arraycopy(h, io, x, 0, D);
      System.arraycopy(msg, io, x, D, D);
      System.arraycopy(u, 0, x, 2 * D, D);
      System.arraycopy(e, io, x, 3 * D, D);
      if (flags != null) System.arraycopy(flags, i * 4, x, 4 * D, 4); else { x[4 * D] = 0f; x[4 * D + 1] = 0f; x[4 * D + 2] = 0f; x[4 * D + 3] = 0f; }
      linear3(fc1W, fc1B, HID, 4 * D + 4, x, 0, hidden, 0);
      for (int k = 0; k < HID; k++) hidden[k] = gelu(hidden[k]);
      layernorm(hidden, lnW, lnB, HID);
      linear3(fc2W, fc2B, HID, HID, hidden, 0, lnOut, 0);
      for (int k = 0; k < HID; k++) lnOut[k] = gelu(lnOut[k]);
      // cand pre = cand*lnOut + skip_h*h_i + skip_m*msg_i + skip_u
      int ho = io;
      for (int o = 0; o < D; o++) {
        float s = candB[o] + skipU[o];
        int wo = o * HID, wh = o * D;
        for (int k = 0; k < HID; k++) s += candW[wo + k] * lnOut[k];
        for (int k = 0; k < D; k++) s += skipHW[wh + k] * h[ho + k] + skipMW[wh + k] * msg[io + k];
        float cand = (float) Math.tanh(s + skipHB[o] + skipMB[o]);
        float g = sigmoid(gateB[o] + (float) dot(gateW, o * HID, lnOut, HID));
        hNew[io + o] = (1f - g) * h[io + o] + g * cand;
      }
    }
    System.arraycopy(hNew, 0, h, 0, n * D);
  }

  static double dot(float[] w, int wOff, float[] x, int n) {
    double s = 0;
    for (int i = 0; i < n; i++) s += w[wOff + i] * x[i];
    return s;
  }

  static int ch2id(char c) {
    if (c >= 32 && c < 127) return c - 32;
    return -1;
  }

  // ---------------------------------------------------------------- public tasks
  /** Count occurrences of target in text. Returns answer 0..32 (or -1 on invalid input). */
  public int countChar(String text, char target, int mode) {
    int T = text.length();
    if (T < 1 || T > MAXT) return -1;
    int tid = ch2id(target);
    if (tid < 0) return -1;
    int n = TAPE_N + CNT_N;
    float[] h = new float[n * D];
    float[] flags = null;
    if (mode == MODE_STATE_ZERO) {
      // count_head on zero counter state
      lastLogits = new float[CNT_N];
      for (int k = 0; k < CNT_N; k++) lastLogits[k] = countHeadB[0];
      return 0; // argmax of constant logits = 0
    }
    if (mode != MODE_INIT_ZERO) System.arraycopy(startVec, 0, h, TAPE_N * D, D);
    // targetPart = target_in(target_emb[target]) + task_emb[0]
    embed(targetEmb, tid, tmpD, 0);
    linear(targetInW, targetInB, D, D, tmpD, targetPart, 0);
    for (int k = 0; k < D; k++) targetPart[k] += taskEmb[k];
    float[] tapeH = new float[D];
    for (int t = 0; t < T; t++) {
      int cid = ch2id(text.charAt(t));
      if (cid < 0) return -1;
      embed(charEmb, cid, tmpD, 0);
      linear(charInW, charInB, D, D, tmpD, u, 0);
      for (int k = 0; k < D; k++) u[k] += targetPart[k];
      if (mode != MODE_TAPE_ZERO && mode != MODE_INPUT_ZERO) {
        embed(charEmb, cid, tmpD, 0);
        linear(tapeInW, tapeInB, D, D, tmpD, tapeH, 0);
        System.arraycopy(tapeH, 0, h, t * D, D);
      }
      step(h, n, u, eCount, flags, cntPrev, cntNext, cntPm, cntNm, mode);
    }
    lastState = h;
    if (mode == MODE_ANSWER_ZERO) {
      lastLogits = new float[CNT_N];
      for (int k = 0; k < CNT_N; k++) lastLogits[k] = countHeadB[0];
      return 0;
    }
    lastLogits = new float[CNT_N];
    for (int k = 0; k < CNT_N; k++) {
      int off = (TAPE_N + k) * D;
      float s = countHeadB[0];
      for (int j = 0; j < D; j++) s += countHeadW[j] * h[off + j];
      lastLogits[k] = s;
    }
    return argmax(lastLogits, 0, CNT_N);
  }

  /** Execute register program. init 8 vals, prog [K][3] (op 0..3, reg 0..7, arg 0..15). Returns 8 final registers. */
  public int[] register(int[] init, int[][] prog, int mode) {
    int T = prog.length;
    int[] out = new int[8];
    if (mode == MODE_STATE_ZERO || mode == MODE_ANSWER_ZERO) {
      lastLogits = new float[8 * V];
      for (int i = 0; i < 8; i++) for (int v = 0; v < V; v++) lastLogits[i * V + v] = regHeadB[v];
      for (int i = 0; i < 8; i++) out[i] = argmax(lastLogits, i * V, V);
      return out;
    }
    float[] h = new float[8 * D];
    if (mode != MODE_INIT_ZERO) {
      for (int i = 0; i < 8; i++) embed(regValEmb, init[i] & 15, h, i * D);
    }
    float[] flags = new float[8 * 4];
    for (int t = 0; t < T; t++) {
      int op = prog[t][0], tg = prog[t][1], ag = prog[t][2];
      embed(ropEmb, op, buf3D, 0);
      embed(regEmb, tg, buf3D, D);
      embed(argEmb, ag, buf3D, 2 * D);
      linear(instInW0, instInB0, HID, 3 * D, buf3D, hidden, 0);
      for (int k = 0; k < HID; k++) hidden[k] = gelu(hidden[k]);
      linear(instInW2, instInB2, D, HID, hidden, u, 0);
      for (int k = 0; k < D; k++) u[k] += taskEmb[D + k]; // task_emb[1]
      java.util.Arrays.fill(flags, 0f);
      flags[tg * 4] = 1f;
      step(h, 8, u, eReg, flags, regPrev, regNext, regPm, regNm, mode);
    }
    lastState = h;
    lastLogits = new float[8 * V];
    for (int i = 0; i < 8; i++) {
      for (int v = 0; v < V; v++) {
        float s = regHeadB[v];
        int off = i * D, woff = v * D;
        for (int j = 0; j < D; j++) s += regHeadW[woff + j] * h[off + j];
        lastLogits[i * V + v] = s;
      }
      out[i] = argmax(lastLogits, i * V, V);
    }
    return out;
  }

  /** Execute IR stack program (7 ops: push,pop,add,sub,xor,dup,swap). Returns 4 stack values (top first). */
  public int[] ir(int[] ops, int[] args, int mode) {
    int T = ops.length;
    int[] out = new int[4];
    if (mode == MODE_STATE_ZERO || mode == MODE_ANSWER_ZERO) {
      lastLogits = new float[4 * V];
      for (int i = 0; i < 4; i++) for (int v = 0; v < V; v++) lastLogits[i * V + v] = stackHeadB[v];
      for (int i = 0; i < 4; i++) out[i] = argmax(lastLogits, i * V, V);
      return out;
    }
    float[] h = new float[4 * D];
    float[] flags = null;
    for (int t = 0; t < T; t++) {
      embed(irOpEmb, ops[t], buf2D, 0);
      embed(irArgEmb, args[t], buf2D, D);
      linear(irInW0, irInB0, HID, 2 * D, buf2D, hidden, 0);
      for (int k = 0; k < HID; k++) hidden[k] = gelu(hidden[k]);
      linear(irInW2, irInB2, D, HID, hidden, u, 0);
      for (int k = 0; k < D; k++) u[k] += taskEmb[2 * D + k];
      step(h, 4, u, eIr, flags, irPrev, irNext, irPm, irNm, mode);
    }
    lastState = h;
    lastLogits = new float[4 * V];
    for (int i = 0; i < 4; i++) {
      for (int v = 0; v < V; v++) {
        float s = stackHeadB[v];
        int off = i * D, woff = v * D;
        for (int j = 0; j < D; j++) s += stackHeadW[woff + j] * h[off + j];
        lastLogits[i * V + v] = s;
      }
      out[i] = argmax(lastLogits, i * V, V);
    }
    return out;
  }
}
