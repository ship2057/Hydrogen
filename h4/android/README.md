# H4 Android APK (pure Java, no native libs, no permissions)

- APK: 'dist/hydrogen-h4-debug.apk' — **817 KB**, package 'org.hydrogen.h4', version '1.0-h4', debug-signed, minSdk 26 / targetSdk 34, **zero permissions, no INTERNET**.
- Source: 'app/src/org/hydrogen/h4/{H4Model,H4Episode,MainActivity}.java'; pure Java inference (no PyTorch, no native libs, no RAG/LLM).
- Assets: 'h4_pairmap.bin' (389,168 B), 'h4_kv.bin' (389,168 B); 97,286 params; 16 KB state; T=6.
- Host reference: pair-map **99.96% ± 0.06** (3 seeds); KV duplicate-key **89.23% ± 0.11**; unique-key demo **99.5%**.
- Emulator (Android-34, offline): pair-map **50/50**, avg **62.3 ms/episode**; unique-key KV **50/50**, avg **70.5 ms/episode**; no KV.
- Screenshots: 'h4_emulator_pairmap50.png', 'h4_emulator_kv2.png'. Host JVM parity: pairmap 20/20, KV 20/20.
- Build: './scripts/build_h4_apk.sh'; install: 'adb install -r dist/hydrogen-h4-debug.apk'.
- Comparison caveat: Transformer-R (80,320 params) is equal/better and 4.2× faster on host; H4's no-KV state is 16 KB at M=16 (same as Transformer KV there), 16 KB vs 32 KB at M=32 but accuracy drops to 79%. The app is an H4 demo, not a claim of superiority. See '../COMPARE.md'.
