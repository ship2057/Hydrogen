package org.hydrogen.h4;

import android.app.Activity;
import android.graphics.Color;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import java.io.InputStream;
import java.util.Locale;
import java.util.Random;

public class MainActivity extends Activity {
    H4Model pm, kv;
    H4Episode ep;
    int task = 0; // 0 pairmap, 1 kv
    Random rng = new Random();
    TextView info, episodeView, resultView, accView;
    Button btnPair, btnKv;

    int dp(int v) { return Math.round(getResources().getDisplayMetrics().density * v); }
    TextView tv(String s, int size, int color, boolean bold) {
        TextView v = new TextView(this); v.setText(s); v.setTextSize(size); v.setTextColor(color);
        if (bold) v.setTypeface(v.getTypeface(), android.graphics.Typeface.BOLD);
        v.setPadding(0, dp(2), 0, dp(2)); return v;
    }
    Button btn(String s) {
        Button b = new Button(this); b.setText(s); b.setAllCaps(false); b.setTextSize(14);
        b.setTextColor(Color.rgb(15, 23, 42)); b.setBackgroundColor(Color.rgb(226, 232, 240));
        b.setPadding(dp(6), dp(2), dp(6), dp(2)); return b;
    }

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        ScrollView scroll = new ScrollView(this);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(dp(18), dp(22), dp(18), dp(22));
        root.setBackgroundColor(Color.rgb(15, 23, 42));
        scroll.addView(root);
        root.addView(tv("Hydrogen H4", 27, Color.rgb(248, 250, 252), true));
        root.addView(tv("Neural hypercube · generated signpost · dataset as context · no KV cache", 12, Color.rgb(148, 163, 184), false));
        root.addView(tv("64 Q6 cells · T=6 local routing steps · 97,286 parameters · state 16 KB", 12, Color.rgb(148, 163, 184), false));
        root.addView(tv("No attention over history. No key–value cache. No RAG / LLM.", 12, Color.rgb(148, 163, 184), false));
        info = tv("Loading H4 weights...", 13, Color.rgb(226, 232, 240), false); root.addView(info);
        btnPair = btn("Pair-map copy (R1-style)"); btnKv = btn("KV recall (unique keys)");
        LinearLayout row = new LinearLayout(this); row.setOrientation(LinearLayout.HORIZONTAL);
        row.addView(btnPair, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        row.addView(btnKv, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        root.addView(row);
        Button bNew = btn("New episode"); root.addView(bNew);
        Button bRun = btn("Run 50 episodes"); root.addView(bRun);
        episodeView = tv("", 13, Color.rgb(226, 232, 240), false); episodeView.setTypeface(android.graphics.Typeface.MONOSPACE); root.addView(episodeView);
        resultView = tv("", 14, Color.rgb(134, 239, 172), true); root.addView(resultView);
        accView = tv("", 13, Color.rgb(191, 219, 254), false); root.addView(accView);
        root.addView(tv("Host reference (3 seeds, H4-v2): pair-map in context 99.96% ± 0.06%; key–value recall 89.23% ± 0.11% on the original duplicate-key task, 99.5% on this unique-key demo. Transformer baseline and full controls are in h4/README. The app is pure local Java inference: no INTERNET, no native runtime.", 11, Color.rgb(148, 163, 184), false));
        setContentView(scroll);

        try {
            try (InputStream in = getAssets().open("h4_pairmap.bin")) { pm = H4Model.load(in); }
            try (InputStream in = getAssets().open("h4_kv.bin")) { kv = H4Model.load(in); }
            info.setText("Models loaded locally from assets. No network permission is requested.");
            task = 0; newEpisode();
        } catch (Exception e) {
            info.setText("Model load failed: " + e.getMessage());
        }

        btnPair.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { task = 0; newEpisode(); }});
        btnKv.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { task = 1; newEpisode(); }});
        bNew.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { newEpisode(); }});
        bRun.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { runTrials(50); }});
    }

    void newEpisode() {
        if (pm == null || kv == null) return;
        ep = task == 0 ? H4Episode.pairmap(rng, 64, 16) : H4Episode.kv(rng, 64, 16, 64, 64);
        H4Model m = task == 0 ? pm : kv;
        long t0 = System.nanoTime();
        int pred = m.predict(ep.keys, ep.vals, ep.q, ep.dst);
        double ms = (System.nanoTime() - t0) / 1e6;
        boolean ok = pred == ep.y;
        StringBuilder s = new StringBuilder();
        s.append("Task: ").append(task == 0 ? "Pair-map copy (R1-style)" : "Dataset-as-context KV recall (unique keys)").append("\n");
        s.append("Context: 16 rows stored in 64 hypercube cells\n");
        if (task == 0) {
            s.append(String.format(Locale.US, "Pair map: target c%02d <- source c%02d (token %d)\n", ep.dst, ep.source, ep.y));
            s.append(String.format(Locale.US, "Query: target c%02d   Destination: c%02d\n", ep.q, ep.dst));
            s.append(String.format(Locale.US, "H4 predicted token: %d   expected: %d   %s\n", pred, ep.y, ok ? "CORRECT" : "WRONG"));
        } else {
            s.append(String.format(Locale.US, "Dataset row: key %d -> value %d at c%02d\n", ep.q, ep.y, ep.source));
            s.append(String.format(Locale.US, "Query: key %d   Destination: c%02d\n", ep.q, ep.dst));
            s.append(String.format(Locale.US, "H4 predicted value: %d   expected: %d   %s\n", pred, ep.y, ok ? "CORRECT" : "WRONG"));
        }
        s.append(String.format(Locale.US, "Generated-signpost route source c%02d -> destination c%02d via 6 local steps\n", ep.source, ep.dst));
        s.append(String.format(Locale.US, "Latency: %.1f ms (Java, this device) · state 16,384 B · no KV cache", ms));
        episodeView.setText(s.toString());
        resultView.setText(ok ? "✓ Correct" : "✗ Incorrect");
        resultView.setTextColor(ok ? Color.rgb(134, 239, 172) : Color.rgb(252, 165, 165));
    }

    void runTrials(final int n) {
        if (pm == null || kv == null) return;
        final H4Model m = task == 0 ? pm : kv;
        final int tt = task;
        accView.setText("Running " + n + " episodes...");
        new Thread(new Runnable() { public void run() {
            final int ok; long t0 = System.nanoTime(); int good = 0;
            Random r = new Random();
            for (int i = 0; i < n; i++) {
                H4Episode e = tt == 0 ? H4Episode.pairmap(r, 64, 16) : H4Episode.kv(r, 64, 16, 64, 64);
                if (m.predict(e.keys, e.vals, e.q, e.dst) == e.y) good++;
            }
            ok = good; final double ms = (System.nanoTime() - t0) / 1e6 / n;
            runOnUiThread(new Runnable() { public void run() {
                accView.setText(String.format(Locale.US, "%d episodes: %d/%d correct (%.1f%%) · avg %.1f ms/episode · no KV", n, ok, n, 100.0 * ok / n, ms));
            }});
        }}).start();
    }
}