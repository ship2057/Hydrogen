package org.hydrogen.h4;

import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;

/** Pure-Java inference for the H4 neural hypercube (N=64, K=64, V=64, T=6, d=64). */
public final class H4Model {
    public final int N, K, V, T, k, d = 64;
    float[][] keyEmb, valEmb, posEmb, dstEmb;
    float[][] qW; float[] qb;
    float[][] s0W, s2W, s4W, r0W, r2W;
    float[] s0b, s2b, s4b, r0b, r2b;

    private H4Model(int N, int K, int V, int T, int k) {
        this.N=N; this.K=K; this.V=V; this.T=T; this.k=k;
    }

    static float[][] mat(DataInputStream in, int rows, int cols) throws IOException {
        float[][] m = new float[rows][cols];
        for (int r=0;r<rows;r++) for (int c=0;c<cols;c++) m[r][c]=in.readFloat();
        return m;
    }
    static float[] vec(DataInputStream in, int n) throws IOException {
        float[] v = new float[n];
        for (int i=0;i<n;i++) v[i]=in.readFloat();
        return v;
    }

    public static H4Model load(InputStream raw) throws IOException {
        DataInputStream in = new DataInputStream(raw);
        byte[] magic = new byte[4]; in.readFully(magic);
        if (magic[0]!='H'||magic[1]!='4'||magic[2]!='B'||magic[3]!='1') throw new IOException("bad H4 model magic");
        int N=in.readInt(), K=in.readInt(), V=in.readInt(), T=in.readInt(), k=in.readInt();
        H4Model m = new H4Model(N,K,V,T,k);
        m.keyEmb=mat(in,K+1,64); m.valEmb=mat(in,V+1,64); m.posEmb=mat(in,N,64); m.dstEmb=mat(in,N,64);
        m.qW=mat(in,64,64); m.qb=vec(in,64);
        m.s0W=mat(in,128,5*64+1+2*k); m.s0b=vec(in,128);
        m.s2W=mat(in,128,128); m.s2b=vec(in,128);
        m.s4W=mat(in,k,128); m.s4b=vec(in,k);
        m.r0W=mat(in,128,64); m.r0b=vec(in,128);
        m.r2W=mat(in,V,128); m.r2b=vec(in,V);
        return m;
    }

    static float gelu(float x) {
        // exact GELU: 0.5*x*(1+erf(x/sqrt(2))); erf via Abramowitz & Stegun 7.1.26 (|err|<1.5e-7)
        double z = x / 1.4142135623730951;
        double t = 1.0 / (1.0 + 0.3275911 * Math.abs(z));
        double y = 1.0 - (((((1.061405429*t - 1.453152027)*t + 1.421413741)*t - 0.284496736)*t + 0.254829592)*t) * Math.exp(-z*z);
        double erf = (z >= 0 ? 1.0 : -1.0) * y;
        return (float)(0.5 * x * (1.0 + erf));
    }

    public int predict(int[] keys, int[] vals, int q, int dst) {
        int n=N;
        float[] qRaw = keyEmb[q];
        float[] qe = new float[64];
        for (int o=0;o<64;o++) {
            float s=qb[o];
            for (int i=0;i<64;i++) s += qW[o][i]*qRaw[i];
            qe[o]=s;
        }
        float[][] keyE = new float[n][64];
        float[][] valE = new float[n][64];
        for (int i=0;i<n;i++) { keyE[i]=keyEmb[keys[i]]; valE[i]=valEmb[vals[i]]; }
        float[] match = new float[n];
        float mx = -1e30f;
        for (int i=0;i<n;i++) {
            if (keys[i]==K) { match[i] = -1e30f; continue; }
            float s=0; for (int j=0;j<64;j++) s += keyE[i][j]*qRaw[j];
            match[i] = s / 8.0f; if (match[i]>mx) mx=match[i];
        }
        float sum=0;
        for (int i=0;i<n;i++) { match[i] = (float)Math.exp(match[i]-mx); sum += match[i]; }
        for (int i=0;i<n;i++) match[i] /= sum;
        float[][] payload = new float[n][64];
        for (int i=0;i<n;i++) for (int j=0;j<64;j++) payload[i][j]=valE[i][j]*match[i];
        float[] dstE = dstEmb[dst];
        int[] posBits = new int[k]; int[] dstBits = new int[k];
        for (int b=0;b<k;b++) dstBits[b] = ((dst>>b)&1)==1 ? 1 : -1;
        float[][] recv = new float[n][64];
        int xdim = 5*64 + 1 + 2*k;
        float[] x = new float[xdim];
        for (int t=0;t<T;t++) {
            for (int i=0;i<n;i++) {
                for (int b=0;b<k;b++) posBits[b] = ((i>>b)&1)==1 ? 1 : -1;
                int p=0;
                System.arraycopy(payload[i],0,x,p,64); p+=64;
                System.arraycopy(keyE[i],0,x,p,64); p+=64;
                System.arraycopy(qe,0,x,p,64); p+=64;
                System.arraycopy(posEmb[i],0,x,p,64); p+=64;
                System.arraycopy(dstE,0,x,p,64); p+=64;
                x[p++]=match[i];
                for (int b=0;b<k;b++) x[p++]=posBits[b];
                for (int b=0;b<k;b++) x[p++]=dstBits[b];
                // signpost MLP: 333 -> 128 -> 128 -> k
                float[] h1=new float[128];
                for (int o=0;o<128;o++) { float s=s0b[o]; float[] w=s0W[o]; for (int j=0;j<xdim;j++) s+=w[j]*x[j]; h1[o]=gelu(s); }
                float[] h2=new float[128];
                for (int o=0;o<128;o++) { float s=s2b[o]; float[] w=s2W[o]; for (int j=0;j<128;j++) s+=w[j]*h1[j]; h2[o]=gelu(s); }
                int best=0; float bv=-1e30f;
                for (int o=0;o<k;o++) { float s=s4b[o]; float[] w=s4W[o]; for (int j=0;j<128;j++) s+=w[j]*h2[j]; if (s>bv){bv=s;best=o;} }
                int nb = i ^ (1<<best);
                for (int j=0;j<64;j++) recv[nb][j] += payload[i][j];
            }
            for (int i=0;i<n;i++) for (int j=0;j<64;j++) { payload[i][j] += recv[i][j]; recv[i][j]=0f; }
        }
        float[] h = payload[dst];
        float[] h1=new float[128];
        for (int o=0;o<128;o++) { float s=r0b[o]; float[] w=r0W[o]; for (int j=0;j<64;j++) s+=w[j]*h[j]; h1[o]=gelu(s); }
        int best=0; float bv=-1e30f;
        for (int o=0;o<V;o++) { float s=r2b[o]; float[] w=r2W[o]; for (int j=0;j<128;j++) s+=w[j]*h1[j]; if (s>bv){bv=s;best=o;} }
        return best;
    }
}
