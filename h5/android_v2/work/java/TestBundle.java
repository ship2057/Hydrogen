import org.hydrogen.h5.*;
import java.util.*;
public class TestBundle {
  public static void main(String[] a) throws Exception {
    H5Bundle b = H5Bundle.load("H5/android_v2/work/export/h5_s_v2.bin");
    System.out.println("n=" + b.tensors.size());
    float[] ce = b.tensors.get("char_emb.weight");
    System.out.println("char_emb[0..4]=" + ce[0] + "," + ce[1] + "," + ce[2] + "," + ce[3] + "," + ce[4]);
    float[] fc = b.tensors.get("fc1.weight");
    System.out.println("fc1[0..4]=" + fc[0] + "," + fc[1] + "," + fc[2] + "," + fc[3] + "," + fc[4]);
    float[] st = b.tensors.get("start_vec");
    System.out.println("start[0..4]=" + st[0] + "," + st[1] + "," + st[2] + "," + st[3] + "," + st[4]);
    float[] le = b.tensors.get("ln.weight");
    System.out.println("ln[0..4]=" + le[0] + "," + le[1] + "," + le[2] + "," + le[3] + "," + le[4]);
  }
}