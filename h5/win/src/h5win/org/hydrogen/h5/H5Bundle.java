package org.hydrogen.h5;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;

/** Loads the H5 fixed-order little-endian float32 tensor bundle (H5S2 / H5R2 v1). */
public final class H5Bundle {
  public final String magic;
  public final Map<String, float[]> tensors = new HashMap<String, float[]>();
  public final Map<String, int[]> shapes = new HashMap<String, int[]>();

  private H5Bundle(String magic) { this.magic = magic; }

  public static H5Bundle load(String path) throws IOException {
    return load(new FileInputStream(path));
  }

  public static H5Bundle load(InputStream in) throws IOException {
    try {
      ByteArrayOutputStream bos = new ByteArrayOutputStream();
      byte[] buf = new byte[1 << 20];
      int n;
      while ((n = in.read(buf)) > 0) bos.write(buf, 0, n);
      return parse(bos.toByteArray());
    } finally {
      in.close();
    }
  }

  public static H5Bundle parse(byte[] data) {
    ByteBuffer bb = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN);
    byte[] mb = new byte[4];
    bb.get(mb);
    String magic = new String(mb, StandardCharsets.US_ASCII);
    H5Bundle b = new H5Bundle(magic);
    int version = bb.getInt();
    int nt = bb.getInt();
    bb.getInt(); // reserved
    if (version != 1) throw new IllegalStateException("unsupported bundle version " + version);
    for (int t = 0; t < nt; t++) {
      int nl = bb.getInt();
      byte[] nb = new byte[nl];
      bb.get(nb);
      String name = new String(nb, StandardCharsets.UTF_8);
      int nd = bb.getInt();
      int[] dims = new int[nd];
      for (int i = 0; i < nd; i++) dims[i] = bb.getInt();
      int count = bb.getInt();
      int total = 1;
      for (int i = 0; i < nd; i++) total *= dims[i];
      if (total != count) throw new IllegalStateException("shape/count mismatch for " + name);
      float[] arr = new float[count];
      bb.asFloatBuffer().get(arr);
      // advance position past the float data
      bb.position(bb.position() + count * 4);
      b.tensors.put(name, arr);
      b.shapes.put(name, dims);
    }
    return b;
  }
}
