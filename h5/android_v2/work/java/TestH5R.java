import org.hydrogen.h5.H5R;
import java.nio.file.*;
import java.util.*;

public class TestH5R {
  public static void main(String[] args) throws Exception {
    String bin = "H5/android_v2/work/export/h5_r_v2.bin";
    H5R m = H5R.load(bin, "H5/android_v2/work/export/h5_r_itos.txt");
    String[] prompts = {
      "草莓里有几个字母 r？",
      "How many r are in strawberry?",
      "字符串 mississippi 里，s 出现了多少次？",
      "从 7 开始，加上 5，所有操作按模 16 计算。",
      "初始时 R0=3，其他寄存器都是 0。依次执行：加上 4。求 R0 的值（模 16）。",
      "Initial R0=2 and R1=9; add 3 to R0.",
      "你好"
    };
    for (String p : prompts) {
      long t0 = System.nanoTime();
      int[] ids = m.tokenize(p);
      int[] toks = m.generate(ids);
      long ms = (System.nanoTime() - t0) / 1000000;
      H5R.Route r = H5R.decodeRoute(toks);
      StringBuilder sb = new StringBuilder(); for (int t : toks) sb.append(t).append(',');
      System.out.println("PROMPT " + p);
      System.out.println("  IDS " + Arrays.toString(ids));
      System.out.println("  TOKS " + sb);
      System.out.println("  ROUTE " + (r != null ? r.toStr() : "null") + " (" + ms + " ms)");
    }
  }
}