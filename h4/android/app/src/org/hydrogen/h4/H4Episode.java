package org.hydrogen.h4;

import java.util.Random;

/** Random H4 episodes: pair-map-in-context copy and key-value parameter recall. */
public final class H4Episode {
    public final int task; // 0=pairmap, 1=kv
    public final int[] keys, vals;
    public final int q, dst, y, source;
    public H4Episode(int task, int[] keys, int[] vals, int q, int dst, int y, int source) {
        this.task=task; this.keys=keys; this.vals=vals; this.q=q; this.dst=dst; this.y=y; this.source=source;
    }
    public static H4Episode pairmap(Random rng, int N, int M) {
        int[] keys=new int[N]; int[] vals=new int[N];
        for (int i=0;i<N;i++){ keys[i]=N; vals[i]=N; }
        int[] perm=new int[N]; for (int i=0;i<N;i++) perm[i]=i;
        for (int i=N-1;i>0;i--){ int j=rng.nextInt(i+1); int t=perm[i]; perm[i]=perm[j]; perm[j]=t; }
        int[] src=new int[M], tgt=new int[M], tok=new int[M];
        for (int i=0;i<M;i++){ src[i]=perm[i]; tgt[i]=perm[M+i]; tok[i]=rng.nextInt(N); keys[src[i]]=tgt[i]; vals[src[i]]=tok[i]; }
        int j=rng.nextInt(M);
        return new H4Episode(0, keys, vals, tgt[j], tgt[j], tok[j], src[j]);
    }
    public static H4Episode kv(Random rng, int N, int M, int K, int V) {
        // Unique-key dataset-as-context recall (demo variant): M rows with distinct keys; query key; random destination.
        int[] keys=new int[N]; int[] vals=new int[N];
        for (int i=0;i<N;i++){ keys[i]=K; vals[i]=V; }
        int[] perm=new int[N]; for (int i=0;i<N;i++) perm[i]=i;
        for (int i=N-1;i>0;i--){ int j=rng.nextInt(i+1); int t=perm[i]; perm[i]=perm[j]; perm[j]=t; }
        int[] all=new int[K]; for (int i=0;i<K;i++) all[i]=i;
        for (int i=K-1;i>0;i--){ int j=rng.nextInt(i+1); int t=all[i]; all[i]=all[j]; all[j]=t; }
        int[] cells=new int[M]; int[] kk=new int[M]; int[] vv=new int[M];
        for (int i=0;i<M;i++){ cells[i]=perm[i]; kk[i]=all[i]; vv[i]=rng.nextInt(V); keys[cells[i]]=kk[i]; vals[cells[i]]=vv[i]; }
        int j=rng.nextInt(M);
        return new H4Episode(1, keys, vals, kk[j], rng.nextInt(N), vv[j], cells[j]);
    }
}