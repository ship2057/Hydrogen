import org.hydrogen.h5.H5R;
import java.nio.file.*;
import java.util.*;
public class TestH5REarly {
  public static void main(String[] a) throws Exception {
    H5R m = H5R.load(a[0], a[1]);
    String refs = new String(Files.readAllBytes(Paths.get(a[2])));
    // crude: use python-provided prompts file lines
    List<String> lines = Files.readAllLines(Paths.get(a[3]));
    for (String p : lines) {
      if (p.isEmpty()) continue;
      int[] ids = m.tokenize(p); int[] toks = m.generate(ids);
      H5R.Route r = H5R.decodeRoute(toks);
      StringBuilder ib = new StringBuilder(); for (int x : ids) ib.append(x).append(',');
      StringBuilder tb = new StringBuilder(); for (int x : toks) tb.append(x).append(',');
      System.out.println("PROMPT\t" + p); System.out.println("IDS\t" + ib); System.out.println("TOKS\t" + tb); System.out.println("ROUTE\t" + (r != null ? r.toStr() : "null"));
    }
  }
}
