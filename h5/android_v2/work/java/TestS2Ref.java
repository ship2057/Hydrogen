import org.hydrogen.h5.H5S;
import java.nio.file.*;
import java.util.*;
public class TestS2Ref {
  static int parseOp(String s) { if (s.equals("set")) return 0; if (s.equals("add")) return 1; if (s.equals("xor")) return 2; if (s.equals("sub")) return 3; return Integer.parseInt(s); }

  public static void main(String[] a) throws Exception {
    H5S m = H5S.load(a[0]);
    int ok = 0, n = 0;
    for (String line : Files.readAllLines(Paths.get(a[1]))) {
      if (line.trim().isEmpty()) continue;
      String[] f = line.split("\t", -1); n++;
      if (f[0].equals("count")) {
        int ans = m.countChar(f[1], f[2].charAt(0), H5S.MODE_FULL);
        boolean good = ans == Integer.parseInt(f[3]); ok += good ? 1 : 0;
        System.out.println((good ? "PASS" : "FAIL") + " count " + f[1] + "|" + f[2] + " -> " + ans + " expected " + f[3]);
      } else if (f[0].equals("reg")) {
        String[] is = f[1].split(","); int[] init = new int[8]; for (int i = 0; i < 8; i++) init[i] = Integer.parseInt(is[i]);
        String[] ps = f[2].split(";"); int[][] prog = new int[ps.length][]; for (int i = 0; i < ps.length; i++) { String[] q = ps[i].split(","); prog[i] = new int[]{parseOp(q[0]), Integer.parseInt(q[1]), Integer.parseInt(q[2])}; }
        int[] regs = m.register(init, prog, H5S.MODE_FULL);
        String got = Arrays.toString(regs); String exp = "[" + f[3].replace(",", ", ") + "]";
        boolean good = got.equals(exp); ok += good ? 1 : 0;
        System.out.println((good ? "PASS" : "FAIL") + " reg K=" + prog.length + " -> " + got + " expected " + exp);
      } else if (f[0].equals("ir")) {
        String[] os = f[1].split(","); String[] as = f[2].split(","); int[] ops = new int[os.length], args = new int[as.length];
        for (int i = 0; i < os.length; i++) { ops[i] = Integer.parseInt(os[i]); args[i] = Integer.parseInt(as[i]); }
        int[] st = m.ir(ops, args, H5S.MODE_FULL);
        String got = Arrays.toString(st); String exp = "[" + f[3].replace(",", ", ") + "]";
        boolean good = got.equals(exp); ok += good ? 1 : 0;
        System.out.println((good ? "PASS" : "FAIL") + " ir K=" + ops.length + " -> " + got + " expected " + exp);
      }
    }
    System.out.println("H5S_REF_PARITY " + ok + "/" + n);
  }
}
