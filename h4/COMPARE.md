# H4 vs Transformer — tests, stability, actual performance, and the honest verdict

**Hardware/toolchain note**: the remote compute host (192.168.2.198) is unreachable now (No route to host). All Transformer baselines, host latencies, APK build/emulator tests were run on the local i5-10210U / MX250 laptop, CPU-only (PyTorch does not support the MX250 sm_61 build). H4 accuracy numbers are the frozen R9700 H4-v2 numbers (same tasks); APK is pure Java on the local Android-34 emulator. This is a CPU/emulator comparison, not a GPU benchmark.

## 1. Task / baselines
- **H4**: 64 Q6 cells, T=6, generated signpost, no attention/KV; 97,286 params; state 16,384 B; batch=1 latency measured on CPU (PyTorch) and Android emulator (Java).
- **Transformer-R**: 2-layer cross-attention over dataset rows, d=64, 4 heads, ffn=128; 80,320 params; standard K/V cache over 16 rows = 16,384 B (also reported); trained 6,000 steps on both tasks (H4 trained 12,000; H4 had 2x budget).
- Tasks: (a) **pair-map-in-context copy** (R1-style, 16 rows, 64 cells); (b) **key-value recall** (16 rows; K=V=64) — both the original **duplicate-key** task and the **unique-key** demo.
- A causal-decoder Transformer baseline was started but did not converge in the available CPU budget (3k steps); it is **not** used for any claim. Transformer-R is the primary attention baseline.

## 2. Accuracy (3 seeds unless noted)
| task | H4-v2 | Transformer-R | verdict |
|---|---|---|---|
| pair-map in context | **99.96% ± 0.06** | **100.00% ± 0.00** | tie at ceiling; Transformer 100% on all 3 seeds |
| KV recall, duplicate keys (original) | **89.23% ± 0.11** | **89.22% ± 0.58** | same mean; H4 lower variance; both fail 11% |
| KV recall, unique keys (demo) | **99.5%** (Java/host; 2 seeds) | **100.00% ± 0.00** | Transformer slightly better |
| M=32 / M=64 | 79.2% / 62.9% | **UNRUN** | H4 degrades with context size; Transformer not trained there |

→ **H4 does not beat Transformer. It ties at the copy ceiling and is slightly worse at unique-key recall; both share the same ~89% duplicate-key behavior.**

## 3. Stability
- H4 3 seeds: pair-map std **0.06pp**, KV duplicate std **0.11pp**; Transformer-R: pair-map std 0.00pp, KV duplicate std **0.58pp**. H4 is slightly less seed-sensitive, but Transformer is perfect on unique keys.
- Both are **key-uniqueness sensitive**: H4 89.2% duplicate → 99.5% unique; Transformer 89.2% → 100%.
- H4 ablations (frozen): random route 37.81%, route-none 1.31%, match-random 8.69%, context-off 1.54%, chance 1.56% (pair-map task). These are real controls, but they do **not** establish superiority over attention.
- H4's duplicate-key 89.2% is not seed variance; it is a systematic failure mode shared with Transformer-R.

## 4. Parameters / state / KV
| | H4 | Transformer-R |
|---|---|---|
| params | 97,286 | **80,320** |
| state at M=16 | 16,384 B (payload N×d) | 16,384 B K/V cache (2 layers × 2 × 16 × 64 × 4) |
| total params+state M=16 | 113,670 B | **96,704 B** |
| state M=32 | 16,384 B (constant) | 32,768 B K/V |
| state M=64 | 16,384 B | 65,536 B K/V |
| attention / KV | none | cross-attention / K/V cache |

→ At M=16 the "no KV" H4 has **the same 16 KB state** and **more parameters** than Transformer-R; H4 only has a state advantage at M≥32, where its accuracy falls to 79%/63%.

## 5. Actual performance (host + APK)
- H4 PyTorch CPU batch=1: pair-map **3.94 ms**, KV **4.40 ms**; Transformer-R CPU batch=1: **0.93 ms / 0.93 ms** → **H4 ~4.2× slower**.
- H4 APK (pure Java, Android-34 emulator): **62.3 ms/episode** (pair-map, 50/50) and **70.5 ms/episode** (unique-key KV, 50/50); host JVM ~55–67 ms. Transformer-R is not ported to Android; host Transformer is 0.93 ms. We do **not** claim an on-device Transformer comparison.
- APK: 817 KB, 'org.hydrogen.h4', versionName '1.0-h4', zero permissions, no INTERNET; model weights 2×389,168 B; assets local; screenshots 'android/h4_emulator_pairmap50.png', 'android/h4_emulator_kv2.png'.
- H4 on-device **works** and is usable (50/50 on both demos), but it is not faster than the host Transformer; its Java loops are the bottleneck. No KV cache is not the same as faster.

## 6. Verdict (what the tests prove)
1. **Generated-signpost H4 is real and works**: pair-map 99.96%, unique-key KV 99.5%, no attention/KV, 16 KB state, on-device APK; route/match/context ablations collapse to near chance. This confirms the "generated signpost" mechanism vs the leaked fixed-pair baseline.
2. **H4 is NOT better than Transformer-R** on these tasks: equal at pair-map, slightly worse unique-key, equal duplicate-key; Transformer-R has fewer params, is ~4× faster on host, and its M=16 KV is the same 16 KB. The tests do **not** justify a claim of superiority or a "new architecture breakthrough".
3. **H4's only structural advantage is constant O(N·d) state without a growing KV cache**; it becomes visible only at large M, where H4's accuracy is currently poor. It needs better scaling and faster implementation before that advantage matters.
4. **NMI cover letter caution**: the current NMI cover letter was drafted from the H4-v2 pilot; these new tests show that it should **not** be submitted as a claim of superiority over Transformers. Either reposition as a controlled mechanistic/no-KV exploration (with negative baseline results) or wait for a stronger scaling result.

## 7. Reproduce
    cd /home/ship-2057/dsh-space/tai/tesseract_h4
    python3 h4_transformer_row.py --cpu --steps 6000 --batch 128 --seed 20261219 --out results/rowtransformer/row_m16.json
    python3 h4_compare.py
    # APK: android/scripts/build_h4_apk.sh; adb install -r android/dist/hydrogen-h4-debug.apk
