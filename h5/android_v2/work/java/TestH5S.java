import org.hydrogen.h5.H5S;
import java.util.Arrays;

public class TestH5S {
  public static void main(String[] args) throws Exception {
    String bin = args.length > 0 ? args[0] : "H5/android_v2/work/export/h5_s_v2.bin";
    H5S m = H5S.load(bin);
    System.out.println("loaded H5S " + bin);
    String[] texts = {"strawberry", "mississippi", "abracadabra", "banana", "abcdefghijklmnopqrst"};
    char[] targets = {'r', 's', 'z', 'a', 'a'};
    for (int i = 0; i < texts.length; i++) {
      long t0 = System.nanoTime();
      int ans = m.countChar(texts[i], targets[i], H5S.MODE_FULL);
      long ms = (System.nanoTime() - t0) / 1000000;
      StringBuilder lg = new StringBuilder();
      for (float v : m.lastLogits) { if (lg.length() > 0) lg.append(','); lg.append(String.format("%.4f", v)); }
      System.out.println("COUNT " + texts[i] + "|" + targets[i] + " -> " + ans + " (" + ms + " ms) logits=" + lg);
      if (i == 0) {
        StringBuilder sb = new StringBuilder();
        for (int k = 0; k < m.lastState.length; k++) { if (k > 0) sb.append(','); sb.append(Float.toString(m.lastState[k])); }
        java.nio.file.Files.write(java.nio.file.Paths.get("H5/android_v2/work/java/h5s_state_java.csv"), sb.toString().getBytes());
      }
    }
    int[] init = {0,0,0,0,0,0,0,0};
    int[][] prog = {{0,0,7},{1,0,5}};
    System.out.println("REG1 " + Arrays.toString(m.register(init, prog, H5S.MODE_FULL)));
    int[] init2 = {1,2,3,4,5,6,7,8};
    int[][] prog2 = {{1,0,3},{2,1,5},{3,2,1},{0,3,9}};
    System.out.println("REG2 " + Arrays.toString(m.register(init2, prog2, H5S.MODE_FULL)));
    System.out.println("IR1 " + Arrays.toString(m.ir(new int[]{0,5,1}, new int[]{7,0,0}, H5S.MODE_FULL)));
    for (int mode : new int[]{H5S.MODE_FULL, H5S.MODE_STATE_ZERO, H5S.MODE_INIT_ZERO, H5S.MODE_ANSWER_ZERO, H5S.MODE_INPUT_ZERO, H5S.MODE_TAPE_ZERO, H5S.MODE_NO_NEIGHBOR}) {
      System.out.println("ABL " + mode + " -> " + m.countChar("strawberry", 'r', mode));
    }
  }
}