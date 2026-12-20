package org.hydrogen.h5;

import java.io.BufferedReader;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;

/**
 * Hydrogen H5-R v2 router, pure-Java port: small Transformer seq2seq (2+2 layers, d=128, 4 heads, FFN 256)
 * with pointer/copy head. Maps a natural-language prompt to an H5-S v2 task route (count_char or register);
 * it never emits an answer. Weights are new H5-R v2 weights; no H3/H4 weights.
 */
public final class H5R {
  public static final int D = 128, NHEAD = 4, HEAD_DIM = 32, FFN = 256, OUT_VOCAB = 128, OUT_BOS = 1, OUT_EOS = 2;
  public static final int OUT_T_COUNT = 3, OUT_T_REG = 4, OUT_SEP = 5, OUT_CHAR_BASE = 6, OUT_VALUE_BASE = 100,
      OUT_OP_BASE = 116, OUT_REG_BASE = 120, MAX_ROUTE_TOKENS = 64, MAX_TEXT_OUT = 32, KMAX = 16;
  public static final String MAGIC = "H5R2";
  public static final String UNK = "\u0000UNK";

  int encLayers = 2, decLayers = 2, srcVocab, maxSrc = 256, maxTgt = 64, copyD = 128;
  boolean hasCopy = false;

  // embeddings
  float[] srcEmb, srcPos, tgtEmb, tgtPos;
  // encoder layers
  static final class EncLayer { float[] qkvW, qkvB, oW, oB, l1W, l1B, l2W, l2B, n1W, n1B, n2W, n2B; }
  static final class DecLayer { float[] sqkvW, sqkvB, soW, soB, cqkvW, cqkvB, coW, coB, l1W, l1B, l2W, l2B, n1W, n1B, n2W, n2B, n3W, n3B; }
  EncLayer[] enc; DecLayer[] dec;
  float[] normW, normB, headW, headB;
  // copy head
  float[] copyQW, copyQB, copyKW, copyKB, genGateW, genGateB;
  // tokenizer
  final Map<String, Integer> stoi = new HashMap<String, Integer>();
  final HashSet<String> words = new HashSet<String>();
  String[] itos;
  int[] copyMap;

  // scratch for generation
  float[] lastEncMemory;

  private H5R() {}

  static float[] need(Map<String, float[]> t, String name) {
    float[] a = t.get(name);
    if (a == null) throw new IllegalStateException("H5-R weight missing: " + name);
    return a;
  }

  public static H5R load(String binPath, String itosPath) throws IOException {
    H5Bundle b = H5Bundle.load(binPath);
    if (!MAGIC.equals(b.magic)) throw new IllegalStateException("not an H5R2 bundle: " + b.magic);
    List<String> lines = new ArrayList<String>();
    BufferedReader br = new BufferedReader(new InputStreamReader(new FileInputStream(itosPath), StandardCharsets.UTF_8));
    try { String l; while ((l = br.readLine()) != null) lines.add(l); } finally { br.close(); }
    return from(b, lines.toArray(new String[0]));
  }

  public static H5R from(H5Bundle b, String[] itos) {
    H5R m = new H5R();
    Map<String, float[]> t = b.tensors;
    m.itos = itos;
    m.srcEmb = need(t, "src_emb.weight");
    m.srcVocab = m.srcEmb.length / D;
    m.srcPos = need(t, "src_pos.weight");
    m.tgtEmb = need(t, "tgt_emb.weight");
    m.tgtPos = need(t, "tgt_pos.weight");
    int[] sp = b.shapes.get("src_pos.weight"); m.maxSrc = sp[0];
    int[] tp = b.shapes.get("tgt_pos.weight"); m.maxTgt = tp[0];
    // count layers
    while (t.containsKey("encoder.layers." + m.encLayers + ".self_attn.in_proj_weight")) m.encLayers++;
    while (t.containsKey("decoder.layers." + m.decLayers + ".self_attn.in_proj_weight")) m.decLayers++;
    m.enc = new EncLayer[m.encLayers];
    for (int i = 0; i < m.encLayers; i++) {
      String p = "encoder.layers." + i + ".";
      EncLayer l = new EncLayer();
      l.qkvW = need(t, p + "self_attn.in_proj_weight"); l.qkvB = need(t, p + "self_attn.in_proj_bias");
      l.oW = need(t, p + "self_attn.out_proj.weight"); l.oB = need(t, p + "self_attn.out_proj.bias");
      l.l1W = need(t, p + "linear1.weight"); l.l1B = need(t, p + "linear1.bias");
      l.l2W = need(t, p + "linear2.weight"); l.l2B = need(t, p + "linear2.bias");
      l.n1W = need(t, p + "norm1.weight"); l.n1B = need(t, p + "norm1.bias");
      l.n2W = need(t, p + "norm2.weight"); l.n2B = need(t, p + "norm2.bias");
      m.enc[i] = l;
    }
    m.dec = new DecLayer[m.decLayers];
    for (int i = 0; i < m.decLayers; i++) {
      String p = "decoder.layers." + i + ".";
      DecLayer l = new DecLayer();
      l.sqkvW = need(t, p + "self_attn.in_proj_weight"); l.sqkvB = need(t, p + "self_attn.in_proj_bias");
      l.soW = need(t, p + "self_attn.out_proj.weight"); l.soB = need(t, p + "self_attn.out_proj.bias");
      l.cqkvW = need(t, p + "multihead_attn.in_proj_weight"); l.cqkvB = need(t, p + "multihead_attn.in_proj_bias");
      l.coW = need(t, p + "multihead_attn.out_proj.weight"); l.coB = need(t, p + "multihead_attn.out_proj.bias");
      l.l1W = need(t, p + "linear1.weight"); l.l1B = need(t, p + "linear1.bias");
      l.l2W = need(t, p + "linear2.weight"); l.l2B = need(t, p + "linear2.bias");
      l.n1W = need(t, p + "norm1.weight"); l.n1B = need(t, p + "norm1.bias");
      l.n2W = need(t, p + "norm2.weight"); l.n2B = need(t, p + "norm2.bias");
      l.n3W = need(t, p + "norm3.weight"); l.n3B = need(t, p + "norm3.bias");
      m.dec[i] = l;
    }
    m.normW = need(t, "norm.weight"); m.normB = need(t, "norm.bias");
    m.headW = need(t, "head.weight"); m.headB = need(t, "head.bias");
    if (t.containsKey("copy_q.weight")) {
      m.hasCopy = true;
      m.copyQW = need(t, "copy_q.weight"); m.copyQB = need(t, "copy_q.bias");
      m.copyKW = need(t, "copy_k.weight"); m.copyKB = need(t, "copy_k.bias");
      m.genGateW = need(t, "gen_gate.weight"); m.genGateB = need(t, "gen_gate.bias");
      int[] cq = b.shapes.get("copy_q.weight"); m.copyD = cq[0];
    }
    // tokenizer maps
    for (int i = 0; i < itos.length; i++) {
      String tok = itos[i];
      m.stoi.put(tok, i);
      if (tok.startsWith("w:")) m.words.add(tok.substring(2));
    }
    // copy map: c:x -> char output id; n:k (0..15) -> value output id; else -1
    m.copyMap = new int[itos.length];
    for (int i = 0; i < itos.length; i++) {
      String tok = itos[i];
      int v = -1;
      if (tok.startsWith("c:") && tok.length() == 3) {
        char ch = tok.charAt(2);
        if (ch >= 32 && ch < 127 && ch != '|') v = OUT_CHAR_BASE + (ch - 32) - (ch > '|' ? 1 : 0);
      } else if (tok.startsWith("n:")) {
        try { int n = Integer.parseInt(tok.substring(2)); if (n >= 0 && n < 16) v = OUT_VALUE_BASE + n; } catch (Exception ignored) {}
      }
      m.copyMap[i] = v;
    }
    return m;
  }

  // ---------------------------------------------------------------- tokenizer (mirror data_gen_v2.tokenize_prompt / encode_prompt)
  public int[] tokenize(String prompt) {
    List<Integer> ids = new ArrayList<Integer>();
    ids.add(0, 1); // BOS
    int n = prompt.length(), i = 0, quote = -1;
    while (i < n) {
      char ch = prompt.charAt(i);
      if (ch == '"' || ch == '\'') {
        quote = (quote == ch) ? -1 : (quote == -1 ? ch : quote);
        ids.add(tokId("c:" + ch));
        i++; continue;
      }
      if (Character.isWhitespace(ch)) {
        if (quote != -1) {
          int j = i; while (j < n && Character.isWhitespace(prompt.charAt(j))) j++;
          ids.add(tokId("c: ")); i = j; continue;
        }
        i++; continue;
      }
      if (ch >= 128 || (ch >= 0x4e00 && ch <= 0x9fff)) {
        ids.add(tokIdOrUnk("h:" + ch)); i++; continue;
      }
      if (((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z'))) {
        int j = i;
        while (j < n) { char c2 = prompt.charAt(j); if ((c2 >= 'a' && c2 <= 'z') || (c2 >= 'A' && c2 <= 'Z')) j++; else break; }
        String run = prompt.substring(i, j);
        if (quote == -1 && run.length() >= 2 && words.contains(run.toLowerCase())) {
          ids.add(tokId("w:" + run.toLowerCase()));
        } else {
          for (int k = 0; k < run.length(); k++) ids.add(tokId("c:" + run.charAt(k)));
        }
        i = j; continue;
      }
      if (ch >= '0' && ch <= '9') {
        int j = i;
        while (j < n && prompt.charAt(j) >= '0' && prompt.charAt(j) <= '9') j++;
        String run = prompt.substring(i, j);
        boolean ok = false;
        if (quote == -1) {
          try { long v = Long.parseLong(run); if (v < 100) { ids.add(tokId("n:" + v)); ok = true; } } catch (Exception ignored) {}
        }
        if (!ok) for (int k = 0; k < run.length(); k++) ids.add(tokId("c:" + run.charAt(k)));
        i = j; continue;
      }
      ids.add(tokIdOrUnk("c:" + ch));
      i++;
    }
    ids.add(2); // EOS
    int[] arr = new int[ids.size()];
    for (int k = 0; k < arr.length; k++) arr[k] = ids.get(k);
    if (arr.length > maxSrc) {
      int[] tr = new int[maxSrc];
      System.arraycopy(arr, 0, tr, 0, maxSrc - 1);
      tr[maxSrc - 1] = 2;
      return tr;
    }
    return arr;
  }

  int tokId(String s) {
    Integer v = stoi.get(s);
    if (v == null) throw new IllegalStateException("tokenizer missing token: " + s);
    return v;
  }

  int tokIdOrUnk(String s) {
    Integer v = stoi.get(s);
    return v == null ? 3 : v;
  }

  // ---------------------------------------------------------------- math
  static float gelu(float v) {
    float x = v * 0.7071067811865476f;
    float ax = Math.abs(x);
    float t = 1f / (1f + 0.3275911f * ax);
    float y = 1f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * (float) Math.exp(-ax * ax);
    float erf = x >= 0 ? y : -y;
    return 0.5f * v * (1f + erf);
  }

  static float sigmoid(float v) { return 1f / (1f + (float) Math.exp(-v)); }

  static void linear(float[] W, float[] b, int out, int in, float[] x, int xOff, float[] y, int yOff) {
    for (int o = 0; o < out; o++) {
      int wo = o * in;
      float s = 0f;
      for (int i = 0; i < in; i++) s += W[wo + i] * x[xOff + i];
      y[yOff + o] = s + (b != null ? b[o] : 0f);
    }
  }

  static void layernorm(float[] x, int off, int n, float[] w, float[] b) {
    float mean = 0f;
    for (int i = 0; i < n; i++) mean += x[off + i];
    mean /= n;
    float var = 0f;
    for (int i = 0; i < n; i++) { float d = x[off + i] - mean; var += d * d; }
    var /= n;
    float inv = 1f / (float) Math.sqrt(var + 1e-5f);
    for (int i = 0; i < n; i++) x[off + i] = (x[off + i] - mean) * inv * w[i] + b[i];
  }

  /** Multi-head attention. x: query source [T,D]; memory: key/value source [L,D] (if null, self-attention on x). causal: mask future. Returns out [T,D]. */
  void attention(float[] x, int T, float[] memory, int L, boolean causal,
                 float[] qkvW, float[] qkvB, float[] oW, float[] oB, float[] out) {
    boolean self = memory == null;
    if (self) { memory = x; L = T; }
    float[] q = new float[T * D], k = new float[L * D], v = new float[L * D];
    float[] qkv = new float[3 * D];
    // q from x
    for (int t = 0; t < T; t++) {
      linear(qkvW, qkvB, 3 * D, D, x, t * D, qkv, 0);
      System.arraycopy(qkv, 0, q, t * D, D);
      if (!self) {
        // k,v from memory computed below once
      }
    }
    if (self) {
      for (int l = 0; l < L; l++) {
        linear(qkvW, qkvB, 3 * D, D, x, l * D, qkv, 0);
        System.arraycopy(qkv, D, k, l * D, D);
        System.arraycopy(qkv, 2 * D, v, l * D, D);
      }
    } else {
      for (int l = 0; l < L; l++) {
        linear(qkvW, qkvB, 3 * D, D, memory, l * D, qkv, 0);
        System.arraycopy(qkv, D, k, l * D, D);
        System.arraycopy(qkv, 2 * D, v, l * D, D);
      }
    }
    float[] ctx = new float[T * D];
    float scale = 1f / (float) Math.sqrt(HEAD_DIM);
    float[] scores = new float[L];
    for (int h = 0; h < NHEAD; h++) {
      int ho = h * HEAD_DIM;
      for (int t = 0; t < T; t++) {
        float max = Float.NEGATIVE_INFINITY;
        int qo = t * D + ho;
        for (int l = 0; l < L; l++) {
          if (causal && l > t) { scores[l] = Float.NEGATIVE_INFINITY; continue; }
          int ko = l * D + ho;
          float s = 0f;
          for (int d = 0; d < HEAD_DIM; d++) s += q[qo + d] * k[ko + d];
          s *= scale;
          scores[l] = s;
          if (s > max) max = s;
        }
        float sum = 0f;
        for (int l = 0; l < L; l++) {
          float e = (scores[l] == Float.NEGATIVE_INFINITY) ? 0f : (float) Math.exp(scores[l] - max);
          scores[l] = e; sum += e;
        }
        if (sum == 0f) sum = 1f;
        int co = t * D + ho;
        for (int l = 0; l < L; l++) {
          float a = scores[l] / sum;
          if (a == 0f) continue;
          int vo = l * D + ho;
          for (int d = 0; d < HEAD_DIM; d++) ctx[co + d] += a * v[vo + d];
        }
      }
    }
    for (int t = 0; t < T; t++) linear(oW, oB, D, D, ctx, t * D, out, t * D);
  }

  void ff(float[] x, int T, float[] l1W, float[] l1B, float[] l2W, float[] l2B, float[] out) {
    float[] hidden = new float[FFN], tmp = new float[FFN];
    for (int t = 0; t < T; t++) {
      linear(l1W, l1B, FFN, D, x, t * D, hidden, 0);
      for (int k = 0; k < FFN; k++) hidden[k] = gelu(hidden[k]);
      linear(l2W, l2B, D, FFN, hidden, 0, out, t * D);
    }
  }

  public float[] encode(int[] srcIds) {
    int L = srcIds.length;
    float[] x = new float[L * D];
    for (int l = 0; l < L; l++) {
      int eo = srcIds[l] * D, po = (l < maxSrc ? l : maxSrc - 1) * D;
      for (int d = 0; d < D; d++) x[l * D + d] = srcEmb[eo + d] + srcPos[po + d];
    }
    float[] norm = new float[L * D], a = new float[L * D], f = new float[L * D];
    for (int li = 0; li < encLayers; li++) {
      EncLayer l = enc[li];
      System.arraycopy(x, 0, norm, 0, L * D);
      for (int t = 0; t < L; t++) layernorm(norm, t * D, D, l.n1W, l.n1B);
      attention(norm, L, null, L, false, l.qkvW, l.qkvB, l.oW, l.oB, a);
      for (int i = 0; i < L * D; i++) x[i] += a[i];
      System.arraycopy(x, 0, norm, 0, L * D);
      for (int t = 0; t < L; t++) layernorm(norm, t * D, D, l.n2W, l.n2B);
      ff(norm, L, l.l1W, l.l1B, l.l2W, l.l2B, f);
      for (int i = 0; i < L * D; i++) x[i] += f[i];
    }
    return x;
  }

  /** Decode with target tokens (BOS first). Returns final log-probs [T,OUT_VOCAB] after copy head (if present) and hidden h [T,D]. */
  float[][] decode(int[] tgt, float[] memory, int L) {
    int T = tgt.length;
    float[] y = new float[T * D];
    for (int t = 0; t < T; t++) {
      int eo = tgt[t] * D, po = (t < maxTgt ? t : maxTgt - 1) * D;
      for (int d = 0; d < D; d++) y[t * D + d] = tgtEmb[eo + d] + tgtPos[po + d];
    }
    float[] norm = new float[T * D], a = new float[T * D], f = new float[T * D];
    for (int li = 0; li < decLayers; li++) {
      DecLayer l = dec[li];
      System.arraycopy(y, 0, norm, 0, T * D);
      for (int t = 0; t < T; t++) layernorm(norm, t * D, D, l.n1W, l.n1B);
      attention(norm, T, null, T, true, l.sqkvW, l.sqkvB, l.soW, l.soB, a);
      for (int i = 0; i < T * D; i++) y[i] += a[i];
      System.arraycopy(y, 0, norm, 0, T * D);
      for (int t = 0; t < T; t++) layernorm(norm, t * D, D, l.n2W, l.n2B);
      attention(norm, T, memory, L, false, l.cqkvW, l.cqkvB, l.coW, l.coB, a);
      for (int i = 0; i < T * D; i++) y[i] += a[i];
      System.arraycopy(y, 0, norm, 0, T * D);
      for (int t = 0; t < T; t++) layernorm(norm, t * D, D, l.n3W, l.n3B);
      ff(norm, T, l.l1W, l.l1B, l.l2W, l.l2B, f);
      for (int i = 0; i < T * D; i++) y[i] += f[i];
    }
    // model norm (TransformerEncoder/Decoder have no separate final norm in this checkpoint: only "norm.*" exists)
    for (int t = 0; t < T; t++) layernorm(y, t * D, D, normW, normB);
    // head logits
    float[][] logits = new float[T][OUT_VOCAB];
    for (int t = 0; t < T; t++) linear(headW, headB, OUT_VOCAB, D, y, t * D, logits[t], 0);
    // copy head
    if (hasCopy) {
      float[] q = new float[T * copyD], k = new float[L * copyD], ctx = new float[T * D];
      for (int t = 0; t < T; t++) linear(copyQW, copyQB, copyD, D, y, t * D, q, t * copyD);
      for (int l = 0; l < L; l++) linear(copyKW, copyKB, copyD, D, memory, l * D, k, l * copyD);
      float scale = 1f / (float) Math.sqrt(copyD);
      float[] attn = new float[L];
      float[] gateIn = new float[2 * D];
      for (int t = 0; t < T; t++) {
        float max = Float.NEGATIVE_INFINITY;
        for (int l = 0; l < L; l++) {
          float s = 0f;
          for (int d = 0; d < copyD; d++) s += q[t * copyD + d] * k[l * copyD + d];
          s *= scale;
          attn[l] = s; if (s > max) max = s;
        }
        float sum = 0f;
        for (int l = 0; l < L; l++) { attn[l] = (float) Math.exp(attn[l] - max); sum += attn[l]; }
        for (int l = 0; l < L; l++) attn[l] /= sum;
        // ctx[t] = sum_l attn[l] * memory[l]
        for (int d = 0; d < D; d++) {
          float s = 0f;
          for (int l = 0; l < L; l++) s += attn[l] * memory[l * D + d];
          ctx[t * D + d] = s;
        }
        System.arraycopy(y, t * D, gateIn, 0, D);
        System.arraycopy(ctx, t * D, gateIn, D, D);
        float gate = sigmoid(genGateB[0] + (float) dotS(genGateW, 0, gateIn, 2 * D));
        if (gate < 1e-4f) gate = 1e-4f; else if (gate > 1f - 1e-4f) gate = 1f - 1e-4f;
        // log_softmax gen
        float[] gl = logits[t];
        float gm = Float.NEGATIVE_INFINITY;
        for (int v = 0; v < OUT_VOCAB; v++) if (gl[v] > gm) gm = gl[v];
        double gsum = 0;
        for (int v = 0; v < OUT_VOCAB; v++) gsum += Math.exp(gl[v] - gm);
        double logG = Math.log(gsum) + gm;
        double[] copyP = new double[OUT_VOCAB];
        for (int l = 0; l < L; l++) {
          int cm = copyMap[srcIdsCache[l]];
          if (cm >= 0) copyP[cm] += attn[l];
        }
        double lg = Math.log(gate), lc = Math.log(1.0 - gate);
        for (int v = 0; v < OUT_VOCAB; v++) {
          double gen = (gl[v] - logG) + lg;
          double cp = Math.log(copyP[v] + 1e-12) + lc;
          double m = gen > cp ? gen : cp;
          logits[t][v] = (float) (m + Math.log(Math.exp(gen - m) + Math.exp(cp - m)));
        }
      }
    }
    lastHidden = y;
    return logits;
  }

  float[] lastHidden;
  int[] srcIdsCache;

  static double dotS(float[] w, int wOff, float[] x, int n) {
    double s = 0;
    for (int i = 0; i < n; i++) s += w[wOff + i] * x[i];
    return s;
  }

  // ---------------------------------------------------------------- constrained greedy decoding
  public int[] generate(int[] srcIds) {
    int L = srcIds.length;
    srcIdsCache = srcIds;
    float[] memory = encode(srcIds);
    lastEncMemory = memory;
    List<Integer> hist = new ArrayList<Integer>();
    List<Integer> decIn = new ArrayList<Integer>();
    decIn.add(OUT_BOS);
    for (int step = 0; step < MAX_ROUTE_TOKENS; step++) {
      int[] tgt = new int[decIn.size()];
      for (int i = 0; i < tgt.length; i++) tgt[i] = decIn.get(i);
      float[][] logits = decode(tgt, memory, L);
      float[] last = logits[tgt.length - 1];
      int[] allowed = allowedNext(hist);
      int best = allowed[0]; float bv = Float.NEGATIVE_INFINITY;
      for (int a : allowed) if (last[a] > bv) { bv = last[a]; best = a; }
      hist.add(best);
      if (best == OUT_EOS) break;
      if (step < MAX_ROUTE_TOKENS - 1) decIn.add(best);
    }
    int[] out = new int[hist.size()];
    for (int i = 0; i < out.length; i++) out[i] = hist.get(i);
    return out;
  }

  static int[] CHAR_IDS, VALUE_IDS, OP_IDS, REG_IDS;
  static {
    CHAR_IDS = new int[94];
    for (int i = 0; i < 94; i++) CHAR_IDS[i] = OUT_CHAR_BASE + i;
    VALUE_IDS = new int[16];
    for (int i = 0; i < 16; i++) VALUE_IDS[i] = OUT_VALUE_BASE + i;
    OP_IDS = new int[]{OUT_OP_BASE, OUT_OP_BASE + 1, OUT_OP_BASE + 2, OUT_OP_BASE + 3};
    REG_IDS = new int[8];
    for (int i = 0; i < 8; i++) REG_IDS[i] = OUT_REG_BASE + i;
  }

  static int[] allowedNext(List<Integer> prefix) {
    if (prefix.isEmpty()) return new int[]{OUT_T_COUNT, OUT_T_REG};
    int t0 = prefix.get(0);
    if (t0 == OUT_T_COUNT) {
      if (prefix.size() == 1) return new int[]{OUT_SEP};
      int j = -1;
      for (int i = 2; i < prefix.size(); i++) if (prefix.get(i) == OUT_SEP) { j = i; break; }
      if (j < 0) {
        int tl = prefix.size() - 2;
        if (tl == 0) return CHAR_IDS;
        if (tl < MAX_TEXT_OUT) return concat(CHAR_IDS, OUT_SEP);
        return new int[]{OUT_SEP};
      }
      int after = prefix.size() - (j + 1);
      if (after == 0) return CHAR_IDS;
      return new int[]{OUT_EOS};
    }
    if (t0 == OUT_T_REG) {
      int n = prefix.size() - 1;
      if (n < 8) return VALUE_IDS;
      if (n == 8) return new int[]{OUT_SEP};
      int m = prefix.size() - 10;
      int k = m / 3, rem = m % 3;
      if (rem == 0) {
        if (k >= KMAX) return new int[]{OUT_EOS};
        if (k >= 1) return concat(OP_IDS, OUT_EOS);
        return OP_IDS;
      }
      if (rem == 1) return REG_IDS;
      return VALUE_IDS;
    }
    return new int[]{OUT_EOS};
  }

  static int[] concat(int[] a, int x) {
    int[] r = new int[a.length + 1];
    System.arraycopy(a, 0, r, 0, a.length);
    r[a.length] = x;
    return r;
  }

  // ---------------------------------------------------------------- route decoding
  public static final class Route {
    public String task;
    public String text;
    public char target;
    public int[] init;
    public int[][] program;
    public int[] tokens;

    public String toStr() {
      if ("count_char".equals(task)) return "count_char|" + text + "|" + target;
      if ("register".equals(task)) {
        StringBuilder sb = new StringBuilder("register|init=");
        for (int i = 0; i < init.length; i++) { if (i > 0) sb.append(','); sb.append(init[i]); }
        sb.append("|program=[");
        for (int i = 0; i < program.length; i++) {
          if (i > 0) sb.append(';');
          sb.append(program[i][0]).append(',').append(program[i][1]).append(',').append(program[i][2]);
        }
        return sb.append(']').toString();
      }
      return null;
    }
  }

  static final char[] PRINT_CHARS;
  static {
    StringBuilder sb = new StringBuilder();
    for (int c = 32; c < 127; c++) if (c != '|') sb.append((char) c);
    PRINT_CHARS = sb.toString().toCharArray();
  }

  public static Route decodeRoute(int[] toks) {
    if (toks == null || toks.length == 0) return null;
    if (toks[0] == OUT_T_COUNT) {
      if (toks.length < 5 || toks[1] != OUT_SEP) return null;
      StringBuilder sb = new StringBuilder();
      int i = 2;
      while (i < toks.length && toks[i] != OUT_SEP) {
        int v = toks[i];
        if (v < OUT_CHAR_BASE || v >= OUT_CHAR_BASE + PRINT_CHARS.length) return null;
        sb.append(PRINT_CHARS[v - OUT_CHAR_BASE]); i++;
      }
      if (i >= toks.length - 1 || toks[i] != OUT_SEP) return null;
      String text = sb.toString();
      if (text.length() < 1 || text.length() > 40) return null;
      i++;
      if (i >= toks.length) return null;
      int tv = toks[i];
      if (tv < OUT_CHAR_BASE || tv >= OUT_CHAR_BASE + PRINT_CHARS.length) return null;
      char target = PRINT_CHARS[tv - OUT_CHAR_BASE]; i++;
      if (i >= toks.length || toks[i] != OUT_EOS) return null;
      Route r = new Route(); r.task = "count_char"; r.text = text; r.target = target; r.tokens = toks;
      return r;
    }
    if (toks[0] == OUT_T_REG) {
      if (toks.length < 1 + 8 + 1 + 3 + 1) return null;
      int[] init = new int[8];
      for (int i = 0; i < 8; i++) {
        int t = toks[1 + i];
        if (t < OUT_VALUE_BASE || t >= OUT_VALUE_BASE + 16) return null;
        init[i] = t - OUT_VALUE_BASE;
      }
      if (toks[9] != OUT_SEP) return null;
      int i = 10;
      List<int[]> prog = new ArrayList<int[]>();
      while (i < toks.length && toks[i] != OUT_EOS) {
        if (i + 2 >= toks.length) return null;
        int a = toks[i], b = toks[i + 1], c = toks[i + 2];
        if (a < OUT_OP_BASE || a >= OUT_OP_BASE + 4) return null;
        if (b < OUT_REG_BASE || b >= OUT_REG_BASE + 8) return null;
        if (c < OUT_VALUE_BASE || c >= OUT_VALUE_BASE + 16) return null;
        prog.add(new int[]{a - OUT_OP_BASE, b - OUT_REG_BASE, c - OUT_VALUE_BASE});
        i += 3;
      }
      if (i >= toks.length || toks[i] != OUT_EOS) return null;
      if (prog.size() < 1 || prog.size() > KMAX) return null;
      Route r = new Route(); r.task = "register"; r.init = init;
      r.program = prog.toArray(new int[prog.size()][]);
      r.tokens = toks;
      return r;
    }
    return null;
  }
}
