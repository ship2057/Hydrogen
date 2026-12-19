# Hydrogen H2-hotfixed2 v0.2.2 (Experimental, PARTIAL PASS)

> Dual release: v4 hc_rand identity-target (strict 87.69 / Go 87.69) + v3 hc_rand balanced fallback (82.46 / Go 82.46). **v4 is identity-specialized; IR/code/memory/dialogue regress — not an overall upgrade.**

## P0 strict identity

- Frozen official eval_lib (identity 268, max_new=96, K=3/C=600, index 75949175): **v4 hc_rand 87.69%** (must_refuse 81.48, nonref 91.87), **v4 base 82.84%** (70.37/91.25), **v4 hc 78.73%** (FAIL), v4 nomem 70.52%; **v3 hc_rand 82.46%** retained as balanced fallback.
- Go h2cli strict@96 = v4 hc_rand **87.69%**, v4 base 82.84%, v3 hc_rand 82.46% (Python/Go exact). Official max_new=96; strict@96 == strict@160 for v3; rp/stop OFF (rp1.15 no benefit).
- v3 failure was refusal phrasing/loops, not 96-token truncation; v4 used canonical strict-compatible short-refusal SFT + identity oversample 3.0 + 2200 steps (early_stop off).

## P1 data

- Teacher data **5,199** (train 4,488 / val 363 / test 348): identity 2,662, IR 1,081, code 935, memory 401, long 120; lead 47; code_fd_train 562 (0 overlap); code_train_synth 1,587; eval sets byte-identical to round1.
- **Containment 0** raw-all-incl-short + normalized/compact/token3 + Q-line/ids/answers + val/test + code_fd; 13 teacher +2 lead rows dropped; 289+18 guard drops; old 2,438 baseline preserved.

## P2 FAIL / regression (v4 identity-specialized)

- **IR**: v4 hc_rand valid 80.45% / intent 48.04% / field 50.90% (v3 84.92/46.93; H2 92.18/65.92/67.55) → below v3/H2.
- **Code**: PH unit-test pass **0/200** all v4 (compile base 17.0 / hc 22.0 / hc_rand 9.5 / nomem 31.5%; tested 34/44/19/63); FD 0%; v3 hc_rand PH pass-all 17.0% (compile 86.5%).
- **memory_eval 0%** all v4/v3; **dialogue** v4 base 58.04 / hc 61.61 / hc_rand 70.54 / nomem 62.50% (v3 75.0%); paraphrase/perturb regress.
- v4 mix identity 44% / IR 35% / code 17% / memory+long 4%; 2200 steps ~3.1 epochs; identity oversample + nameaug hurt complex tasks.

## P3 / P4

- **122 real trials = 108 LLM + 14 image** (117 completed + 5 early_stop; OOM 0); 8-child evolution from top-4 elites; best LLM `llm_g2_cro_0120` val 5.0703 on hotfixed1-val (not comparable to v4); image canonical remains H2 r2 18.2107; final v4 = pre-registered reference config, not trial-best.
- **APK** `hydrogen-h2-hotfix2-debug.apk` 106,440,105 B sha `fd6d7ffa0b0930c4556dfdab03ebc67c72de7d26ca217a9ffc99b37ea62e2975`; `org.hydrogen.h2.hotfix2`; zero permissions/no INTERNET; embeds v4 hc_rand `0cfd5fe1…` + index `75949175…` + h1_128 `fb015840…`.
- Go 87.69%; emulator offline 7/7 + selfcheck 25/25; Orange Pi AIPro arm64 PASS (29.59 ms/tok t4 / 44.04 t1, RSS 179,692KB, image PNG equal); **NPU UNRUN** (no sudo/CANN/torch; npu-smi 310B4 Alarm).

## Verification & UNRUN

- Independent verify: **PARTIAL PASS (dual release)**; P0 PASS, P1 PASS, **P2 FAIL/regressions**, P3 PASS (122), P4 PASS/NPU UNRUN, protected PASS; REPORT sha `572be57459059dd82f8bf7bf6560f035ef75930d31be233ef59e93fd4ee319e4`.
- UNRUN: 100k+ data, 350 t/s, MTP, >2048 ctx, real Android/arm64/API26–33, Orange Pi NPU, energy/thermal, human blind eval, LPIPS/CLIP, trial held-out eval, full teacher refs, general chat/code SOTA; IR/FD/memory not fixed in v4; v4 regressions.

## License

- **AGPL-3.0**; closed-source commercial use requires a commercial license. Teacher Qwen4-35B only as data source; no teacher weights packaged/fine-tuned; end side no PyTorch/Python/online API.

## Publish status

- **main pushed:** commit `9613e8e83bbf378299b2af35e57ee75c1af0e55ea810a327ba802e41700e5fe4` (`feat: Hydrogen H2-hotfixed2 experimental dual-release...`); **tag pushed:** `v0.2.2-h2-hotfixed2` → `9613e8e` (verified with `git ls-remote`).
- **GitHub Release/Prerelease NOT created:** no `gh`, no `GH_TOKEN`/`GITHUB_TOKEN`, no HTTPS credentials. Unauthenticated `POST /repos/ship2057/Hydrogen/releases` at 2026-12-19T07:23:36Z returned **401 Requires authentication**; `GET /releases/tags/v0.2.2-h2-hotfixed2` returned **404**; existing releases remain `v0.2.0-h2` and `v0.1.0-h1`.
- **APK not uploaded** (sha `fd6d7ffa…`, 106,440,105 B; local `h2-hotfixed2/android/dist/hydrogen-h2-hotfix2-debug.apk`, excluded from Git). Maintainer: create Pre-release in GitHub web for tag `v0.2.2-h2-hotfixed2`, title `Hydrogen H2-hotfixed2 v0.2.2 (Experimental, PARTIAL PASS)`, paste this body, upload APK; or provide token to retry API.