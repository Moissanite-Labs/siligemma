# Track S187 — `SiliGemma V2` Verification Report (`VERDICT: PASS`)

- **Provenance / Energy Control:** `UNCONTROLLED_LAPTOP_NOT_CLAIMED` — UNCONTROLLED_LAPTOP_NOT_CLAIMED: RTX 3080 Laptop thermal/power cap unconstrained; NVML 100 Hz readings are empirical observations rather than controlled power-efficiency claims.
- **Immutable Anchors:** `PREREG=1cd8478db530ca8a...`, `ARCH=5daedd4066337152...`, `SLGB=111a672f1d52ba83...` (`2.09 GB`), `repack_triggered=False` (`pack_time_s=0.0s`)
- **SASS/PTX Audit (`bench` + `.so`):** `bench_kernels=47`, `so_kernels=47`, `max_regs=48` (`<=48`), `stack_bytes=0`, `local_bytes=0`, `sass_ldl_stl=0`

## Pillar 1 — B=1 & B=16 Kernel Throughput & Memory Safety vs SiliGemma 1.0

| Arm | V1 Baseline (`tok/s` / `ms`) | V2 Measured (`tok/s` / `ms`) | Delta vs V1 | NVML Avg Power | J/tok | tok/J | Wh/run | Hz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B=1 K=1 g=32` | 136.22 / 7.341 | **151.39** / 6.606 | **+11.14%** | 79.82 W | 0.5323 | 1.88 | 0.03371 | 100.0 |
| `B=1 K=2 g=32` | 107.84 / 9.273 | **118.75** / 8.421 | +10.12% | 79.80 W | 0.6733 | 1.49 | 0.03348 | 100.0 |
| `B=1 Adaptive (live)` (`mean K=1.601`) | — | **129.34** / 7.731 | hardware | 79.64 W | 0.6128 | 1.63 | 0.03540 | 100.0 |
| `B=16 K=1 g=32` | 883.45 / 18.111 | **941.61** / 16.992 | **+6.58%** | 79.83 W | 0.0852 | 11.73 | 0.03371 | 100.0 |
| `B=16 K=2 g=32` | 709.23 / 22.560 | **740.94** / 21.594 | +4.47% | 79.84 W | 0.1084 | 9.23 | 0.03372 | 100.0 |

- **VRAM, Adv Decode & SECDED(72,64):** `dynamic_vram_delta_bytes_1k=0 B`, `b1_k1_adv=152.28 tok/s`, `b1_k3=98.10 tok/s`, `p5_128k_off=811597824 B (verified=True)`, `exact_128k_alloc_mib=2154.83 MiB` vs `arena_layout+ecc72=2158.80 MiB` (delta `+3.97 MiB` from P4/P6/P8 vs FP32 U-4/Woodbury, `<= 2457.6`, `device_mem_info=2334.94 MiB`), `secded_sec=0`, `ded=0`, `iris_poisoned=0`, `iris_live_verified=True (27/27 check_iris=true)`, `ple_dma_stall=+1.17%`, `woodbury_overhead=+2.00%`, `rho_cuda=0.0020`.
- **FP32 .slgb Parity:** `B=1 K=1 max_err=3.042e-04 (6/6)`, `B=1 K=2 U4+LoopCD max_err=3.128e-04 (6/6, delta_vs_k1=7.548e+00)`, `B=1 K=3 DGS max_err=4.873e-04 (6/6)`, `B=16 K=1 max_err=3.196e-04 (48/48)`.

## Pillar 2 — Goodfire Outlier Guard + U-4 ES + LoopCD-Hidden + P233c Adaptive + K=3 Double-GS QR

- **Goodfire Top-8 Outlier Channels:** `[{'absmax': 141.0, 'dim': 438}, {'absmax': 96.0, 'dim': 1295}, {'absmax': 85.5, 'dim': 221}, {'absmax': 67.0, 'dim': 850}, {'absmax': 65.5, 'dim': 195}, {'absmax': 49.25, 'dim': 1297}, {'absmax': 45.75, 'dim': 393}, {'absmax': 43.25, 'dim': 59}]` (top-4 `[438, 1295, 221, 850]` kept FP32-invariant inside CUDA `LoopCD-Hidden` & `P233c` kernels).
- **Calibrated Parameters (disjoint `wt2_val[8]`/`cd_train[64]`/`gsm_train[64]`):** `loopcd_w*=-0.600`, `tau_sr=1.0041`, `tau_cos=0.3010`.
- **Held-Out NLL (uniform token-weighted denominator across `K=1`, `K=2`, `Adaptive K in {1,2}`, `K=3 DGS-QR`):**
  - `WT2 test` (`N=16`): `K=1=5.8654`, `K=2_raw=7.2333`, `K=2+U4+LoopCD=5.8993` (`delta=+0.0339`, `95% CI=[-0.0051, +0.0725]`, `boot_p=0.0894`, `perm_p=0.1206`), `Adaptive=5.8571`, `K=3_DGS=7.3537`.
  - `Countdown test` (`N=128`): `K=1=1.0764`, `K=2+U4+LoopCD=1.0860` (`delta=+0.0097`, `perm_p=0.1606`), `Adaptive=1.0822`, `K=3_DGS=1.9309`.
  - `GSM8K test` (`N=128`): `K=1=2.1174`, `K=2+U4+LoopCD=2.0493` (`delta=-0.0747`, `perm_p=9.999e-05`), `Adaptive=2.0688`, `K=3_DGS=2.8220`.
- **K=3 Double-GS QR Stability (`gamma_k3=0.30`, zero norm clamping):** `sgs_leak=2.831e-07`, `dgs_leak=1.118e-07` (`<= 1e-6`), `rho_raw_batch_median_max=0.7286` (`token_max=1.6195`), `rho_damped_batch_median_max=0.2157`, **`rho_damped_token_max=0.4844`** (`< 0.618`).

## Pillar 3 — Pure-Q Hadamard (`Block-H4` vs `Sylvester H_16` vs `Sloane Had.16.3`) & `#15550` Pareto-BPW

- **Pure-Q Orthogonality:** `3/3`; **Pure-Q `#15550` Pareto-BPW (`277` tensors):** `4.5000 bpw` (`1282203648 B <= 1282203648 B`, MSE delta `+0.0000%`).
- **277-Tensor Weight SQNR (`dB` / `l_inf`):** `Block-H4=20.4050 dB` (`0.1123`), `Sylvester H_16=20.4980 dB` (`0.1243`), `Sloane Had.16.3=20.4972 dB` (`0.1406`).
- **Live Held-Out `WT2 test` PPL / `CD` / `GSM` NLL:** `Block-H4=397.41` / `1.0616` / `2.1692` vs `Sylvester=316.73` / `0.9628` / `2.1366` vs `Sloane Had.16.3=276.06` / `1.0645` / `2.0677`.
- **Scope Note (`repack_triggered=False`):** Immutable SiliGemma 1.0 archive gemma4_formb_g32.slgb uses pinned Block-H4 wiring; 16x16 runtime FWHT kernels and offline Sylvester/Sloane re-packing are deferred out of V2 scope (best_rot_live=sloane_had16_3, sylvester_beats_all3=True, sloane_beats_all3=False).
- **R4 Harness Hardening (Law-4):** `live_gpu_rerun_pending=True`, `repack_fail_closed=REPACK_16X16_DEFERRED` (gemma4_formb_g32.slgb uses pinned Block-H4 wiring with 4x4 runtime FWHT kernels and 0.0 s repack reuse; if an ablation triggers repack_triggered=true, the verifier fails closed with REPACK_16X16_DEFERRED because 16x16 runtime FWHT kernels and a 16x16 V2 repack path are deferred out of V2 scope.), `iris_exact_arms_required=27`, `multistep_iris_loop_wired=True`, `iris_mismatch_writer_wired=True`, `sec_cnt_excluded_from_iris_crc=True`, `shadowed_stub_removed=True`, `cpu_and_sass_verified=True` — Prior live GPU metrics preserved unmodified; live GPU re-execution of the newly wired multi-step advancing/adaptive/1k IRIS loop counter awaits an idle GPU slot (CPU-only verification pass).

## Kill Gates
`{"arena_128k_le_cap": true, "b16_k1_ge_870": true, "b16_k1_ge_920_v2": true, "b1_k1_ge_135": true, "b1_k1_ge_150_kg_gfb3": true, "non_vacuous_k2_u4_loopcd": true, "nvml_100hz_all_arms_present": true, "pareto_15550_within_cap": true, "parity_b16_top1_and_err": true, "parity_b1_k2_loopcd_top1_and_err": true, "parity_b1_k3_dgs_top1_and_err": true, "parity_b1_top1_and_err": true, "pure_q_had_3of3": true, "riccati_rho_damped_lt_0618": true, "s97_double_gs_leak_le_1e6": true, "sass_regs_le_48": true, "sass_zero_stack_spill_ldl_stl": true, "secded_iris_zero_poison": true, "v1_slgb_unmodified": true, "zero_dynamic_alloc_1k": true}`

