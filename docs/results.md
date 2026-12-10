# Results

Matched end-to-end benchmarks, hardware clock-free cycle microbenchmarks, fail-closed accuracy gate results, and discarded experiments for `Qwen3.8-27B-UD-IQ4_XS` on AMD Strix Halo (`gfx1151` + 8-column `xdna2`).

## Wave 13: `SA2 TK=512 tn=32` Zero-Repack NPU `Down`/`Proj`, Asymmetric Per-Kind Split Rebalancing, Single-Dispatch `dn_2048`, Fused `gdn_conv_bf16hi`, and `2.237 Gcyc` `pp2048` (2026-12-10)

Targeted NPU `TK=512` `SA2` (`tn=32`) kernel upgrade, per-layer-kind split rebalancing, single-dispatch `dn_2048` consolidation, contention-free weight-pack scheduling, and fused BF16-hi GDN conv1d on top of Wave 12 (`e1c7cf39`). Cuts end-to-end 64-layer `pp2048` GPU cycles to a new all-time low of **`2.237 Gcyc`** (`-1.6%` / `-37 Mcyc` vs Wave 12 `2.274 Gcyc`, **`-9.9%`** vs Wave 10 `2.484 Gcyc`), hitting **`1,312.2 tok/s` (`1,560.8 ms`)** at `sclk = 1,433 MHz` (and **`1,324.8 tok/s` / `1,545.9 ms`** at `sclk = 1,459 MHz`) under **`powercfg.py limits` (auto fans, `apu = 64.4 W`, `tctl = 95 C`)** -- projecting **`~1,488 tok/s`** at Wave 10's `1,625 MHz` max-fan clock -- while keeping **0 persistent host RAM weight copies**, **3 minimal HRX patches**, exact W4A16/BFP16 precision, `DPM = auto`, and **10/10 fail-closed verification gates** passing with **0 new `dmesg` / `MC28` faults**:

- **`SA2 TK=512 tn=32` NPU `Down` & `Proj` with zero-repack `SwiGLU(h_tk512=True)` (`model/gen_npu_ffn.py`, `model/gen_gpu_bfp16_carrier.py`):**
  - Upgrades all Phase-1b `Proj` (`@npu_proj_2048_5120`, `@npu_proj_2048_6144`, `@npu_proj_{512_6144_q0,1536_6144_hi}`, `@npu_proj_{512_9216_q0,1536_9216_hi}`) and Phase-2 `Down` (`@npu_ffn_down_2048`, `@npu_ffn_down_attn_2048`) kernels to the uniform `SA2` `TK=512, tn=32` architecture (`ZACC-2ROW-INL` + `ns_sync` + ping-pong ERT `CONFIGURATION` async egress), halving inner K-loop iterations while sustaining **`40.1-42.7 TFLOPS` standalone** (`43.2 TFLOPS` peak on `npu_proj_1536_9216_hi`, `42.1 TFLOPS` peak on `npu_ffn_down_2048`, 100% MemTile/DMA-feed bound, **0 `MC28`** faults).
  - `SwiGLU` kernels (`@npu_ffn_swiglu_{512_q0,512_q1,1024_hi}`, `@npu_ffn_swiglu_attn_{512_q0,512_q1,1024_hi}`) emit `H` directly in the `TK=512` `Down` layout (`h_tk512=True`) with zero GPU repacking (`37.3-39.0 TFLOPS` standalone).
- **Per-layer-kind convex split rebalancing & single-dispatch `dn_2048` (`model/program/{epoch_dispatch,npu_ffn_stages,prepare}.loom`, `model/gen_ud_dispatch.py`, `model/program/kernel/attention_kv8_spans.loom`):**
  - Rebalanced every split to equalize GPU (`~23.7 ms/layer`) and NPU (`~23.1 ms/layer`) at the exact empirical convex optimum:
    - **GDN (48 layers):** FFN **`8192 GPU / 9216 NPU`**, `in_proj_qkv` **`5120 GPU / 5120 NPU`** (`@npu_proj_2048_5120`), `z` **`6144 NPU`**.
    - **Attention (15 non-final layers on `do_half_post`):** FFN **`7168 GPU / 10240 NPU`** (`@npu_ffn_swiglu_attn_*` + `@npu_ffn_down_attn_2048`), `attn_q` **`3072 GPU (6h) / 9216 NPU (18h)`** (`@npu_proj_{512_9216_q0,1536_9216_hi}`, `@qwen38_attention_query_prepare_6h_f16_spans` + `@qwen38_attention_query_prepare_hi18_bf16_f16_spans`).
  - Consolidated `ffn_down` back to single-dispatch `@npu_ffn_down_2048` / `@npu_ffn_down_attn_2048` paired with split `pre_a_lo(512)` / `pre_a_hi(1536)` (zero wait on `pre_a_hi` for next-layer `p1_q0`), cutting total NPU dispatches to `426` (`-63` dispatches/fences and `-3.3 GB` DRAM traffic vs Stage D2 `dn_1536+512`, dropping GPU cycles `-16 Mcyc`).
  - De-bursted weight-pack schedule: GDN packs `W_gu` in `gdn_p1a` and `W_dn` in `gdn_post_q1`; ATTN packs `W_dn` in `attn_pre_mid_q0`, `W_gate` in `attn_post_q1`, and `W_up` in `mid_next_p1qkv_wgu` (zero `pack_w` contention during GPU/NPU FFN `Down`).
- **Fused BF16-hi GDN conv1d (`@qwen38_gdn_conv_inplace_bf16hi_f16_spans` in `model/program/wide1024/kernel/gdn_prefill.loom`):**
  - Reads coalesced 8-token `256 B` Wave32 non-temporal chunks directly from NPU `SA2 tn=32` BF16 `%c_qkv` into `4 KB` LDS (`view<8x132xf32>`) for `head >= qkv_lo_heads`, eliminating `@gpu_unpack_c_bf16_f16_strided_2048` across all 48 GDN layers (`-48` GPU launches, `-1.92 GB` DRAM traffic).
  - Standalone `loom-benchmark --device=amdgpu`: **`0.511 ms`** (`min 0.498 ms`) vs `0.307 ms` (`unpack_qkv_5120`) + `0.446 ms` (`gdn_conv_old`) = `0.753 ms` (**`-32.1%` / `-0.242 ms/layer`**).

### Standalone NPU `SA2 TK=512 tn=32` microbenchmarks (`loom-benchmark --device=xdna://0?columns=8`, `powercfg.py limits`)

| kernel (`M = 2048` or split) | `p50` (`ms`) | `p50` (`TF`) | `min` (`ms`) | `min` (`TF`) |
|---|---:|---:|---:|---:|
| `npu_ffn_swiglu_512_q0` (`K=5120, I=9216`) | `2.590` | `37.31` | `2.561` | `37.74` |
| `npu_ffn_swiglu_1024_hi` (`K=5120, I=9216`) | `4.956` | `39.00` | `4.895` | `39.48` |
| `npu_ffn_down_2048` (`K=9216, N=5120`, `TK=512`) | `4.699` | `41.13` | `4.593` | `42.08` |
| `npu_proj_2048_5120` (`K=5120, N=5120`, `TK=512`) | `2.680` | `40.06` | `2.665` | `40.29` |
| `npu_proj_1536_6144_hi` (`K=5120, N=6144`, `TK=512`) | `2.406` | `40.17` | `2.392` | `40.41` |
| `npu_proj_1536_9216_hi` (`K=5120, N=9216`, `TK=512`) | `3.394` | `42.71` | `3.357` | `43.18` |

### Live `pp2048` & convex split sweep (`powercfg.py limits`, auto fans, `DPM=auto`, `T0 <= 48 C`, `amdxdna pm=active`)

| configuration (`ptok = 2048`, `limits` auto fans) | best `tok/s` | best `ms` | `Gcyc` | `sclk` (`MHz`) | `ipu` (`MHz`) | APU W | `DR` / `DW` | `MC28` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Wave 13 final (Split 5: `GDN 8192/9216`, `ATTN 7168/10240`, `QKV 5120/5120`, `ATTN_N 9216/3072`, `dn_2048`, fused `gdn_conv_bf16hi`)** | **`1,312.2`** | **`1,560.8`** | **`2.237`** | `1,433` | `1,810` | `64.4 W` | **`33.8` / `13.6 GB`** | **`0`** |
| Wave 13 Split 5 (earlier run at higher `sclk`) | **`1,324.8`** | **`1,545.9`** | `2.255` | `1,459` | `1,810` | `64.2 W` | `33.7` / `13.4 GB` | **`0`** |
| Split 5 + Stage D2 (`dn_1536+512`) + fused `gdn_conv_bf16hi` | `1,325.1` | `1,545.5` | `2.269` | `1,468` | `1,810` | `63.4 W` | `33.5` / `13.5 GB` | `0` |
| Split 6 (`QKV 4096/6144` + Stage D2) | `1,297.8` | `1,578.0` | `2.301` | `1,458` | `1,810` | `64.4 W` | `33.8` / `13.5 GB` | `0` |
| Split 7 (uniform `GDN 7168/10240` FFN, NPU-bound) | `1,272.6` | `1,609.3` | `2.300` | `1,429` | `1,810` | `64.1 W` | `33.3` / `13.3 GB` | `0` |
| Wave 12 baseline (`e1c7cf39`, `limits` auto fans) | `1,308.0` | `1,565.8` | `2.274` | `1,452` | `1,810` | `66.1 W` | n/a | `0` |

- **Physical thermal/DMA envelope at `powercfg.py limits` (auto fans, `tctl = 95 C`):** Across the 63 active layers (`99.2 TFLOP` total GEMMs), auto-fan thermal equilibrium clamps APU power at `~64.4 W`, holding GPU `sclk` to `1,433-1,468 MHz` (`~30-32 TFLOPS` sustained at `94.4%` WMMA efficiency) while NPU runs at `ipu = 1,810 MHz` (`~35-39 TFLOPS` live contended; `40-43 TFLOPS` standalone DMA-feed ceiling where `NO_MMA == FULL`). Both GPU (`~23.7 ms/layer`) and NPU (`~23.1 ms/layer`) sit at `95-98%` utilization at Split 5; pushing more work to NPU (Split 7) hits the NPU DMA ceiling (`1,609 ms`), while pushing more work to GPU (Split 6) raises GPU cycles (`2.301 Gcyc`).
- **All 10 fail-closed verification gates PASSED at `powercfg.py stock` (`DPM=auto`, `NPU default`, `0` new `dmesg` / `MC28` faults):**
  1. `gates/motif_check.py`: 7/7 GGML formats exact (`max_abs=0.0`, `sanitizer=all`, `dmesg_delta=0`)
  2. `gates/linear_check.py`: 42/42 linear kernel tests (`sanitizer=all`, `dmesg_delta=0`)
  3. `gates/kv8_check.py`: 4/4 KV8 stages (`cos=0.999979`, `sanitizer=all`, `dmesg_delta=0`)
  4. `gates/npu_gemm_check.py`: 12/12 formats end-to-end GPU->NPU(`h_tk512` SwiGLU -> `TK=512` Down + `TK=512` Proj)->GPU (`cos=0.999828..0.999968`, `109.2s`, `dmesg_delta=0`)
  5. `gates/npu_attn_check.py`: `cos=0.999989` (GPU ASAN, `dmesg_delta=0`)
  6. `gates/npu_pingpong_check.py`: 1000+100 bit-exact iters + `5.5s` autosuspend + fail-closed (`dmesg_delta=0`)
  7. `gates/parity_check.py --compare-npu --require-auto-dpm`: 5/5 PASS (`needle_2k` exact, `long_10k` 11,764 tokens exact, `dmesg_delta=0`)
  8. `gates/parity_check.py --require-auto-dpm`: 3/3 exact vs frozen `origin/main` `yah_server` (`dmesg_delta=0`)
  9. `gates/npu_stress_check.py --preset chat-npu --runs 50`: 50/50 exact (`7000..7637`) incl. `5.5s` autosuspend (`90.3s`, `1,591.4-1,702.0 ms`, `dmesg_delta=0`)
  10. `gates/serve_api_check.py --preset chat-npu`: all `/health`, `/v1/models`, `/v1/status`, UI, sync/stream chat & responses, prefix cache (`cached_tokens=558`), and tool calling PASS (`dmesg_delta=0`)
- **Discarded experiments during Wave 13:** Stage D2 `dn_1536+512` on Split 5 (`+16 Mcyc` higher than single-dispatch `dn_2048` due to `+63` extra dispatches/fences and `+3.3 GB` DRAM traffic); Split 6 `QKV 4096/6144` (`2.301 Gcyc`); Split 7 uniform `GDN 7168/10240` (`1,609.3 ms`, NPU-bound); coalescing `c_bf16` via 40 LDS barriers in `gpu_unpack_down_rmsnorm_pack_a` (`pre_a_1536` regressed `0.840 -> 0.874 ms`); subgroup-shuffle vectorized `bfp16_encode8_vec_pack` (`pack_w_gu_pair_9216` regressed `0.839 -> 1.012 ms`, already DRAM-bandwidth-bound at `190 GB/s`); `SWP-C` / 2-loop split `@_a_replay` / `SwiGLU TK=512 tn=32` / asymmetric `n_kc_0 != n_kc_1` `Down` (48-BD MemTile limit).

## Wave 12: `TK=512` `S_W=2` (`ns_sync`) Phase-1b NPU Projections, Fatter `9216/8192` FFN + `4096/6144` QKV Splits, Zero-Wait `pre_lo -> q0` Overlap, and `0`-`MC28` `2.274 Gcyc` `pp2048` (2026-12-09)

Targeted NPU Phase-1b `TK=512` projection kernel, split rebalancing, de-bursted weight-pack scheduling, inter-layer `pre_lo -> q0` overlap, and Strix Halo Data Fabric `MC28` root-cause fix on top of Wave 10 (`2ae45400`). Cuts end-to-end 64-layer `pp2048` GPU cycles by **`-8.5%`** (`2.484 Gcyc` Wave 10 -> **`2.274 Gcyc`** Wave 12), hitting **`1,308.0 tok/s` (`1,565.8 ms`)** under **`powercfg.py limits` (auto fans, `sclk = 1,452 MHz`, `apu = 66.1 W`)** -- projecting **`~1,460 tok/s`** at Wave 10's `1,625 MHz` max-fan clock -- while keeping **0 persistent host RAM weight copies**, **3 minimal HRX patches**, exact W4A16/BFP16 precision, `DPM = auto`, and **10/10 fail-closed verification gates** passing with **0 new `dmesg` / `MC28` faults**:

- **`TK=512` `S_W=2` (`ns_sync`) Phase-1b NPU projections (`model/gen_npu_ffn.py`, `model/gen_gpu_bfp16_carrier.py`, `gdn_prefill.loom`, `attention_kv8_spans.loom`):**
  - Halves the inner K-loop iterations (`20 -> 10` for `K=5120`) on all Phase-1b projections (`@npu_proj_2048_4096`, `@npu_proj_2048_6144`, `@npu_proj_512_6144_q0`, `@npu_proj_1536_6144_hi`, `@npu_proj_512_8192_q0`, `@npu_proj_1536_8192_hi`) using `emit_npu_sw2_module` with ERT `CONFIGURATION` async egress and per-strip `_emit_mma_strip_fn` + `ns_sync` (eliminating the 32-core lockstep MMA bursts that tripped Strix Halo `MC28` `PIE XEC=4` deferred Data Fabric errors).
  - Phase 2 retains `S_A=2` (`TK=256`) `@npu_ffn_swiglu_{512_q0,512_q1,1024_hi}` (3-chunk direct per-core egress, eliminating the `sw_1536_hi` `0.90 ms/layer` GDN NPU stall) and `@npu_ffn_down_{2048,1536_lo,512_hi}` with contiguous `18,432 B` GPU `W_gu`/`W_down` packing.
- **Fatter NPU splits & zero-wait `pre_lo -> q0` overlap (`model/program/{epoch_dispatch,npu_ffn_stages,prepare}.loom`):**
  - Rebalanced FFN from `8704 / 8704` to **`9216 NPU / 8192 GPU`** and GDN `in_proj_qkv` from `3072 / 7168` to **`4096 NPU / 6144 GPU`** (with ATTN `attn_q` at `8192 NPU / 4096 GPU` on `do_half_post`).
  - Exported separate `%g_pre_lo` (`0..1536`) and `%g_pre_hi` (`1536..2048`) fences from Stage D2 `pre_a_lo`/`pre_a_hi` so NPU `p1_8k_q0` starts off `%pf_pre_lo` with zero inter-layer wait on `pre_a_hi`, backed by non-overlapping `s_io` regions (`410.3 MB` transient workspace: `Down` C at `267.6M`, `Proj` C at `309.6M`, `QKV` C at `376.7M`).
  - De-bursted weight packing: GDN packs `W_down` in `post_hi_packdn` on all 3 GDN layers (leaving `mid_next_p1qkv` clean) and ATTN packs `W_down` in `attn_post_hi` (leaving `mid_next_attn_8k` and `attn_pm_8h` clean).
- **Strix Halo `MC28` (`IPID: 0x0001002e1f003200`, `Syndrome: 0x5b000000`, `PIE XEC=4`) root-cause isolation & fix:**
  - Controlled experiments at `powercfg.py stock` (`DPM=auto`) proved `MC28` occurred `13-19` times per 10 `chat-npu` runs when using zero-`ns_sync` 32-core lockstep `_emit_mma_sw2_strip_fn` under concurrent GPU WMMA (vs `0` on Wave 10 `S_A=2`, `0` with `npupmode=low`/`medium`, `0` with Phase 2 serialized).
  - Replacing `_emit_mma_sw2_strip_fn` with `_emit_mma_strip_fn` + per-strip `ns_sync` in `TK=512` `Proj` and retaining `S_A=2` on Phase 2 `SwiGLU` + `Down` eliminated `MC28` completely (`0` new `dmesg` faults across `10/10` guarded `chat-npu` runs, `WARMUP + 2x pp2048` at `NPU turbo 1810 MHz` / `Tmax=98.6 C`, and **`50/50`** Gate 9 `npu_stress_check` runs including `5.5s` autosuspend recovery) while improving `pp2048` cycles (`2.305 -> 2.274 Gcyc`).

### Live `pp2048` (`powercfg.py limits`, auto fans, `DPM=auto`, `T0 <= 48 C`, `amdxdna pm=active`)

Note: Measured under `powercfg.py limits` (auto fans: `profile performance`, `SPL 80`, STAPM/fast/slow/APU/tctl `[130, 160, 130, 130, 95]`, `DPM=auto`, `NPU turbo`), so GPU `sclk` settles at `1,452-1,464 MHz` vs Wave 10's `1,606-1,634 MHz` under `powercfg.py work` (max fans). Compare clock-normalized `Gcyc = (ms / 1000) * (sclk / 1000)`:

| run (`ptok = 2048`, Wave 12 final, `limits` auto fans) | `tok/s` | wall `ms` | `Gcyc` | `sclk` (`MHz`) | `ipu` (`MHz`) | `fclk` (`MHz`) | APU W | SOC W | `MC28` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| run 1 (`T0=47.5 C -> Tmax=98.6 C`) | `1,302.6` | `1,572.2` | `2.302` | `1,464` | `1,810` | `1,992` | `64.4 W` | `15.6 W` | **`0`** |
| run 2 (`T0=48.0 C -> Tmax=96.8 C`) | **`1,308.0`** | **`1,565.8`** | **`2.274`** | `1,452` | `1,810` | `1,992` | `66.1 W` | `15.3 W` | **`0`** |
| Wave 10 baseline (`2ae45400`, `work` max fans, best) | `1,339.7` | `1,528.7` | `2.484` | `1,625` | `1,775` | `1,977` | `75.2 W` | `16.5 W` | `0` |

- **All 10 fail-closed verification gates PASSED at `powercfg.py stock` (`DPM=auto`, `NPU default`, `0` new `dmesg` / `MC28` faults):**
  1. `gates/motif_check.py`: 7/7 GGML formats exact (`max_abs=0.0`, `sanitizer=all`)
  2. `gates/linear_check.py`: 42/42 linear kernel tests (`sanitizer=all`)
  3. `gates/kv8_check.py`: 4/4 KV8 stages (`cos=0.999979`, `sanitizer=all`)
  4. `gates/npu_gemm_check.py`: 12/12 formats (`cos=0.999827..0.999968`, `42.9s`, `0` new `dmesg` errors)
  5. `gates/npu_attn_check.py`: `cos=0.999989` (GPU ASAN, `0` new `dmesg` faults)
  6. `gates/npu_pingpong_check.py`: 1000+100 bit-exact iters + autosuspend + fail-closed (`dmesg_err_delta=0`)
  7. `gates/parity_check.py --compare-npu --require-auto-dpm`: 5/5 PASS (`needle_2k` exact, `long_10k` 11,764 tokens exact)
  8. `gates/parity_check.py --require-auto-dpm`: 3/3 exact vs frozen `origin/main` `yah_server`
  9. `gates/npu_stress_check.py --preset chat-npu --runs 50`: 50/50 exact (`7000..7637`) incl. `5.5s` autosuspend (`88.4s`, `1,581.8-1,597.4 ms`, `0` new `dmesg` faults)
  10. `gates/serve_api_check.py --preset chat-npu`: all `/health`, `/v1/models`, `/v1/status`, UI, sync/stream chat & responses, prefix cache (`cached_tokens=558`), and tool calling PASS
- **Discarded experiments during Wave 12:** zero-`ns_sync` `_emit_mma_sw2_strip_fn` (tripped Strix Halo `MC28` `PIE XEC=4` DF errors under concurrent GPU WMMA); `single_buf_w=True` on `S_W=2` `SwiGLU` (worse `di/dt` and `+6` `MC28` on run 1); `gdn_post_1536` + decoupled solo `gdn_pack_wdn` (`+22.4 ms` slower); asymmetric `GDN 8192/9216` (`+45.5 ms` GPU-bound) and `ATTN 10240/7168` (negligible `0.002 Gcyc` delta at `+6` extra `.loom` files); `sw_1536_hi` on GDN (`0.90 ms/layer` NPU stall); `w_ingress` async batching (`ERR_LOWERING_026` / `ERR_XDNA_051`).

## Wave 10: ERT Async NPU Egress, Stage D2/P1-D2 Overlap, Fatter Phase-1b Splits, L63 Q+FA Trim, and `1,339.7 tok/s` `pp2048` (2026-12-09)

Targeted NPU microkernel, pipeline-overlap, Phase-1b rebalancing, and last-layer trim optimizations on top of Wave 9, pushing cooled `powercfg.py work` GPU+NPU `pp2048` throughput from **`1,296.9 tok/s` best / `1,280.5 tok/s` median** up to **`1,339.7 tok/s` (`1,528.7 ms`) best / `1,324.8 tok/s` (`1,546.0 ms`) median** (**`+42.8 tok/s` best / `+44.3 tok/s` median**, **`-50.5 ms` best / `-53.4 ms` median**), while preserving strict **50/50 NPU FFN split (`8704 / 8704`)**, **0 persistent host RAM weight copies**, **3 minimal HRX patches**, exact W4A16/BFP16 precision, `DPM = auto`, and **10/10 fail-closed verification gates** passing with 0 new `dmesg` faults:

- **ERT `CONFIGURATION` 100%-async NPU egress (`model/gen_npu_ffn.py`):**
  - Replaced synchronous core-to-Shim peer-copy egress on all `mode in ("down", "proj")` NPU kernels with 32 uniform compute cores (zero peer copy, zero owner/peer asymmetry, zero egress wait) feeding 32 `DISTRIBUTION` `@<pfx>_c_fwd1` strands (`Core -> MemTile`, 4/col + 2 ingress = `6 <= 6` MemTile S2MM queues, `64 KB` MemTile C) drained by a single unrolled ERT `CONFIGURATION` `@<pfx>_ert_egress` strand (`grp2_sync` for `total_panels <= 60`, `grp1_all32` for `> 60`) in the exact drop-in production C layout.
  - Replaced `index.add + index.rem %c2` with `index.sub %c1` across all workers.
  - Live standalone `xdna://0` speedups (`powercfg.py work`): `p1_6144` `3.743 ms (34.42 TF)` -> **`3.335 ms (38.64 TF, peak 38.97)`** (`-0.408 ms/layer`), `p1_8192` **`4.270 ms (40.23 TF, peak 40.59)`**, `p1_12288` **`6.184 ms (41.67 TF, peak 41.90)`**, `dn_8704` `5.386 ms (33.89 TF)` -> **`4.662 ms (39.16 TF, peak 39.24)`** (`-0.724 ms/layer`), `qkv_3072` **`1.907 ms (33.79 TF)`**, `sw_1536_hi` **`7.145 ms (38.32 TF)`** vs `sw_q1 (2.561) + sw_hi (4.857) = 7.418 ms` (`-0.273 ms/layer`).
- **Stage D2 (`dn_1536_lo` + `dn_512_hi`) & Stage P1-D2 on all 63 layers (`model/gen_npu_ffn.py`, `model/gen_gpu_bfp16_carrier.py`, `model/program/{prepare,npu_ffn_stages,epoch_dispatch}.loom`):**
  - Splits Phase 2 `ffn_down` into `@npu_ffn_down_1536_lo` (`3.594 ms`, `38.09 TF`) + `@npu_ffn_down_512_hi` (`1.339 ms`, `34.07 TF`) so next-layer GPU `pre_a_lo` (`0..1536`) overlaps with NPU `dn_512_hi`.
  - Splits Phase 1b projections into `q0(0..512)` + `hi(512..2048)` (`@npu_proj_512_6144_q0` + `@npu_proj_1536_6144_hi` on GDN; `@npu_proj_512_8192_q0` + `@npu_proj_1536_8192_hi` on ATTN) so GPU `post_q0(0..512)` overlaps 100% with NPU `p1_hi`, followed by `@npu_ffn_swiglu_512_q0` + single-dispatch **`@npu_ffn_swiglu_1536_hi`** (eliminating 48 NPU dispatches + 48 fences vs Wave 9's `512 + 512 + 1024`).
- **Fatter Phase-1b NPU splits (`model/gen_npu_ffn.py`, `model/gen_ud_dispatch.py`, `model/program/kernel/attention_kv8_spans.loom`, `model/program/npu_ffn_stages.loom`):**
  - **GDN (48 layers):** rebalanced `in_proj_qkv` from `8192 GPU / 2048 NPU` to **`7168 GPU / 3072 NPU`** (`@npu_proj_2048_3072`, replacing `npu_proj_2048_2048`).
  - **Attention (15 layers on `do_half_post`):** rebalanced `attn_q` from `6144 GPU / 6144 NPU` to **`4096 GPU / 8192 NPU`** (`8h GPU / 16h NPU`, with `@qwen38_attention_query_prepare_8h_f16_spans` and `@qwen38_attention_query_prepare_hi16_bf16_f16_spans`). Whole-chunk / `<= 1024` / `use_npu_attn` paths cleanly retain `6144/6144`.
- **Layer 63 full Q+FA trim (`model/program/kernel/attention_kv8_spans.loom`, `model/program/{npu_ffn_stages,prepare,epoch_dispatch}.loom`):**
  - When `draft_depth = 0`, L62 runs `@qwen38_npu_layer_mid_last` (zero L63 weight packs) and L63 skips NPU `p1`, 2,047 Q rows, and 63/64 FlashAttention blocks: `@qwen38_npu_l63_trim_kv` computes full K+V+`kv_prepare` alongside 1-row `ud_proj_attn_q_decode[63, 1]`, followed by `@qwen38_npu_last_layer_trim_finish` (`@qwen38_attention_query_prepare_sel_f32_to_f16` + 1-block `@qwen38_attention_spans_f16_io_matrix_sel` + 1-row O+FFN+head; clean no-op when `sel_count == 0` on non-final chunks of `long_10k`).

### Cooled-per-run `pp2048` (`powercfg.py work`, `DPM=auto`, `T_gfx <= 40.0 C`, `amdxdna pm=active`)

All 5 timed runs cooled to `T_gfx <= 40.0 C` before a wake ping ensuring `amdxdna pm=active` and unique uncached exact `ptok = 2048` prefixes (`cached = 0`), with `powercfg.py stock` restored afterward:

| run (`ptok = 2048`, Wave 10 final) | `tok/s` | wall `ms` | `sclk` (`MHz`) | `ipu` (`MHz`) | `fclk` (`MHz`) | APU W |
|---|---:|---:|---:|---:|---:|---:|
| run 1 | `1,320.8` | `1,550.6` | `1,634` | `1,778` | `1,978` | `73.7 W` |
| run 2 | `1,332.3` | `1,537.2` | `1,626` | `1,787` | `1,984` | `74.6 W` |
| run 3 (median) | **`1,324.8`** | **`1,546.0`** | `1,624` | `1,791` | `1,987` | `74.0 W` |
| run 4 | `1,320.8` | `1,550.6` | `1,610` | `1,792` | `1,988` | `73.7 W` |
| run 5 (best) | **`1,339.7`** | **`1,528.7`** | `1,606` | `1,775` | `1,977` | `75.2 W` |
| **Wave 10 summary (5 runs)** | **`1,324.8` med / `1,339.7` best** | **`1,546.0` med / `1,528.7` best** | `1,606-1,634` | `1,775-1,792` | `1,977-1,988` | `74.2 W` avg |
| Wave 9 baseline (`512+512+1024`) | `1,280.5` med / `1,296.9` best | `1,599.4` med / `1,579.2` best | `1,516-1,542` | `~1,790` | `~1,988` | `71.5 W` |

### Empirical FFN split sweep (`powercfg.py work`)

Sweeping the FFN split `I_npu / I_gpu` across `7168..10240` under cooled `powercfg.py work` conditions (`DPM = auto`, `NPU turbo`) shows `8704 / 8704` is the current empirical equilibrium (`T_gpu == T_npu`) at `sclk ~ 1,606-1,634 MHz` and `ipu ~ 1,775-1,792 MHz`:

| `I_npu` / `I_gpu` FFN split | best `tok/s` | best `ms` | bottleneck |
|---|---:|---:|---|
| `7168 / 10240` | `1,246.5` | `1,643.0` | GPU-bound |
| `7680 / 9728` | `1,260.6` | `1,624.6` | GPU-bound |
| `8192 / 9216` | `1,280.9` | `1,598.9` | GPU-bound |
| **`8704 / 8704` (production)** | **`1,339.7`** | **`1,528.7`** | **balanced (`T_gpu == T_npu`)** |
| `9216 / 8192` | `1,285.9` | `1,592.6` | NPU-bound |
| `9728 / 7680` | `1,222.5` | `1,675.2` | NPU-bound |
| `10240 / 7168` | `1,192.5` | `1,717.4` | NPU-bound |

Measured `gpu_metrics` v3.0 telemetry under `powercfg.py work` shows that both GPU-only (`73.9 W` APU, `SOC = 22.3 W`, `sclk = 1,724-1,754 MHz`) and GPU+NPU (`72.2-75.2 W` APU, `SOC = 16.5-17.9 W`, `sclk = 1,606-1,634 MHz`) share the same fabric/memory/SoC power envelope: running the 32-core NPU concurrently does not subtract SoC/fabric power from the GPU, and shifts average GPU `sclk` by only ~6-7% while cutting `pp2048` latency from `2,546.5 ms` to `1,528.7 ms`.

- **Discarded experiments during Wave 10:** `lookahead = 3` (`dn_8704` regressed `4.662 -> 4.810 ms`) and `lookahead = 4` (`54,326 B` core PMEM overflow, `ERR_XDNA_058`) in `_emit_mma_strip_fn`; SwiGLU 2-way pipelined `loop2` (`24 > 20 mbms` regs, `ERR_BACKEND_005`), `unroll2` (`18,002 > 16,384 B` PMEM, `ERR_XDNA_058`), and nested 3-loop zero-div/rem (`+0.033 ms` slower than 1-loop); direct `bf16` `vector.siluf`/`vector.tanhf` (`ERR_LOWERING_036`; AIE2P already lowers `f32` `vector.tanhf<afn>` to native `OP_NATIVE_BF16_TANH`); and `QKV 6144/4096` (slower than `7168/3072`).

## Wave 9: Hybrid GPU+NPU Pipeline Overlap, Fused Carriers, and `1,296.9 tok/s` `pp2048` (2026-12-08)

Targeted hybrid GPU+NPU pipeline, carrier, and scheduling optimizations on top of Wave 8 (`c797ab4c`), pushing cooled `powercfg.py work` GPU+NPU `pp2048` throughput from **`1,091.8 tok/s` (`1,875.8 ms`)** up to **`1,296.9 tok/s` (`1,579.2 ms`) best / `1,280.5 tok/s` (`1,599.4 ms`) median** (**`+205.1 tok/s` / `+18.8%` / `-296.6 ms` / `-22.5 J`**), while preserving strict **50/50 NPU FFN split (`8704 / 8704`)**, **0 persistent host RAM weight copies**, **3 minimal HRX patches**, exact W4A16/BFP16 precision, `DPM = auto`, and **10/10 fail-closed verification gates** passing with 0 new `dmesg` faults:

- **Fused GPU carriers & direct BF16 Phase 1c consumers (`model/gen_gpu_bfp16_carrier.py`, `gdn_prefill.loom`, `attention_kv8_spans.loom`):**
  - Fused `gpu_unpack_down_rmsnorm_pack_a_2048` and `gpu_rmsnorm_pack_a_f16_{2048,half,qtr}` reuse `LDS[8192..12800)` inside the existing 16,576 B LDS (0 extra LDS bytes), eliminating ~190 standalone `pack_a` launches and `2.66 GB` of `norm_f16` reads (`pre_a` down to `~0.8-1.0 ms`).
  - Direct tiled-BF16 consumers `qwen38_gdn_norm_gate_bf16z_f16_prefill` and `qwen38_attention_query_prepare_hi_bf16_f16_spans` eliminate standalone `gpu_unpack_c_bf16_*` dispatches and `1.6 GB` of intermediate buffers across all 64 layers.
  - Zero-copy `s_io` workspace (`255.2 MiB` + `41.0 MiB` `gdn_tmp`) removes per-layer dynamic `buffer.alloca` on both GDN and F16 Attention paths, with in-place `%residual == %y` (`kres_persist` direct add) eliminating the extra `41.9 MB` `res_mid` ping-pong buffer.
- **GDN `qkv_hi(2048)` / `qkv_lo(8192)` rebalance + in-place backward conv1d (`model/gen_npu_ffn.py`, `model/program/npu_ffn_stages.loom`):**
  - Rebalanced GDN `in_proj_qkv` split from `6656 GPU / 3584 NPU` to `8192 GPU / 2048 NPU` (`@npu_proj_2048_2048`, `1.56 ms`), paired with in-place `qwen38_gdn_conv_inplace_f16_spans` and 3-WG/WGP `qwen38_gdn_chunk_f16_spans`.
- **Quarter/Quarter/Half (`512 + 512 + 1024`) Phase 1c overlap (`model/gen_npu_ffn.py`, `model/kernel/ggml/linear/ud_f16_wmma.loom`, `model/program/epoch_dispatch.loom`):**
  - Splits Phase 1c into `post_q0(0..512)` -> NPU `@npu_ffn_swiglu_512_q0` || `post_q1(512..1024)` -> NPU `@npu_ffn_swiglu_512_q1` || `post_hi(1024..2048)` -> NPU `@npu_ffn_swiglu_1024_hi` -> `@npu_ffn_down_2048` with zero extra `W_gu` weight traffic (NPU `a_replay` outer-loops over `mb`). Cuts GDN Phase 1c -> Phase 2 launch latency in half (`1.97 ms -> ~1.04 ms`).
- **DRAM-aware on-the-fly BFP16 weight-pack schedule (`model/program/npu_ffn_stages.loom`, `prepare.loom`, `epoch_dispatch.loom`):**
  - Offloads next-layer `W_gu(8704)` packing out of Attention and GDN Phase 2 `mid` into each GDN layer's `gdn_p1b` (concurrent with `gdn_chunk_f16_spans`) and `W_down(8704)` for `GDN0/GDN1` into `post_hi` (concurrent with `ssm_out`), removing `~2.15 ms` of GPU work from GPU-bound Attention Phase 2 and lowering DRAM contention during NPU `ffn_down` (`6.20 ms -> 5.55-5.79 ms`).

### Cooled-per-run `pp2048` progression (`powercfg.py work`, `DPM=auto`, `T_gfx <= 40.0 C` before every run)

| stage (`ptok = 2048`, cooled to `40 C` before every run) | median `tok/s` | best `tok/s` | best `ms` | `Gcyc` | APU W | energy (`J`) | `DR` / `DW` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wave 8 baseline (`c797ab4c`, GPU+NPU 50/50) | `1,089.9` | `1,091.8` | `1,875.8` | `2.951` | `72.2 W` | `135.4 J` | `60.11` / `26.08 GB` |
| Stage A (in-place conv/residual + BF16 direct consumers + zero-alloc `s_io`) | `1,163.9` | `1,168.7` | `1,752.4` | `2.742` | `71.7 W` | `125.6 J` | `53.93` / `22.05 GB` |
| Stage C2 (half-chunk Phase 1c + `qkv_hi(2048)`) | `1,206.5` | `1,219.6` | `1,679.2` | `2.620` | `72.4 W` | `121.6 J` | `52.39` / `21.08 GB` |
| Stage C5 (fused `unpack_down_rmsnorm_pack_a` + `rmsnorm_pack_a`) | `1,242.3` | `1,249.2` | `1,639.5` | `2.517` | `70.7 W` | `115.9 J` | `50.36` / `20.95 GB` |
| Stage C6 (restored `qkv_hi(2048)` + `pack_w` with `ffn_swiglu`) | `1,250.1` | `1,274.2` | `1,607.3` | `2.446` | `70.4 W` | `113.1 J` | `50.89` / `20.73 GB` |
| **Wave 9 final (Stage C8: 512+512+1024 overlap + GDN `p1b`/`post_hi` weight-pack)** | **`1,280.5`** | **`1,296.9`** | **`1,579.2`** | **`2.425`** | `71.5 W` | **`111.4 J`** | **`50.62` / `20.45 GB`** |

- **Matched GPU-only reference in the final suite (back-to-back `bench_final_work.py`):** `loom-serve` GPU-only `pp2048` hit **`804.2 tok/s` (`2,546.5 ms`, `4.391 Gcyc`)** vs frozen `yah_server` GPU-only KV8 **`791.4 tok/s` (`2,587.9 ms`, `4.535 Gcyc`)** (`tg128 = 15.58 tok/s`); in the same back-to-back STAPM-saturated window (`1,500-1,507 MHz` SCLK), GPU+NPU sustained `1,263.9 tok/s` best / `1,254.6 tok/s` median (`2.442-2.449 Gcyc`, `116.9-117.5 J`), while fresh-STAPM cooled runs (`1,516-1,542 MHz`) hit **`1,296.9 tok/s` best / `1,280.5 tok/s` median (`2.425-2.435 Gcyc`, `111.4-112.9 J`)**.
- **Discarded experiments during Wave 9:** Stage B (`ssm_out`/`attn_output` 50/50 split), Stage C3 (`9728/7680` asymmetric FFN split), Stage C7 Win B (packing `W_gu + W_dn + W_qkv` in Attention Phase 1b delayed `post_q0` by `+2.2 ms`), Stage C7a (packing weights during `ffn_down` instead of `ffn_swiglu` regressed `+30 ms` / `+0.050 Gcyc`), Stage C9a (packing `W_gu` in `GDN0/GDN1` `mid` regressed `d_dn` DRAM contention by `+0.5 ms/layer`), and NPU 16 KB `c_buf` neighbor handoff / MemTile async egress (`ERR_XDNA_051`/`ERR_LOWERING_070`).

## Wave 8: IQ3 F16 LUT SwiGLU, SGPR weight branching, `numbering.c` `work_limit`, and `kp_4x` `GenB2` (2026-12-08)

Targeted exact-precision GPU prefill GEMM optimizations on top of Wave 7 (`7273af18`), keeping total HRX patches at **3 minimal patches** (1-line `numbering.c` `work_limit` increase folded cleanly into `0002-loom-amdgpu-wmma-bank-allocation.patch`), strict **50/50 NPU FFN split (`8704 / 8704`)**, zero persistent host weight copies, `0` scratch spills, `<= 192` VGPRs across all 53 prefill GEMM kernels, and `avg_BankC = 0.000` on all 17 `swiglu_pair` kernels:

- **`numbering.c` `work_limit` (`16 * -> 256 *`, folded into Patch #2):** unblocked the WMMA bank-conflict search on high-conflict kernels (`sw_3s4x` 11 layers `avg_BankC 1.188 -> 0.180 -> 0.000`, `sw_3s3s` 4 layers `0.555 -> 0.000`, `q3_k_af512_o16` `1.188 -> 0.320`).
- **Pre-decoded F16 LDS tables (`g3s_f16` 4 KiB + `sgt_s_f16` 4 KiB; `g3x_f16` 2 KiB + `sgt_x_f16` 2 KiB) in `swiglu_pair`:** replaces `IQ3_S` / `IQ3_XXS` `sgt1 + v_perm_b32 + v_fma_mix` with `ds_load_b64` + `ds_load_b128` + `v_xor_b32` + `v_pk_mul_f16` (exact F16 precision, per-pair `scf.schedule.fence`; `sgt1` kept on `af512` and `kres_persist` where lower LDS read bytes win).
- **SGPR wave-uniform `%wg`/`%wu` branching in `swiglu_pair`:** replaced VGPR `%wr_n >= 64` with SGPR `%wave_k >= 8` and removed `%w_sel_buf`, eliminating VGPR flat-pointer materialization and dropping all 17 `swiglu_pair` kernels to `179-187 VGPR`, `0` spills, `bc = 0.000` (`sw_4x4x` `37.841 -> 37.573 Mcyc` / `94.9%`, `sw_3s4x` `39.486 -> 37.588 Mcyc` / `94.8%`, `sw_3s3s` `38.626 -> 37.469 Mcyc` / `95.1%`, `sw_3x3s` `37.565 -> 37.331 Mcyc` / `95.5%`, `-375M` VALU instructions across 64 layers).
- **Non-`wlate` `GenB2` (`ud_kp_gen_khalf` `bpre2`) on `kp_4x` (`47` `ffn_down` layers):** removes the 6 carried weight VGPRs (`192 -> 191 VGPR`, `bc = 0.062`), cutting `kp_4x_17k` `19.067 -> 18.918 Mcyc` (`94.2%`, `RD128 4.52M -> 3.88M`, `-6.2 Mcyc` net across all 75 `kp_4x` calls).

### Cooled-per-run matched `pp2048` (`powercfg.py work`, `DPM=auto`, `T_gfx <= 40.0 C` before every run)

| mode (`ptok = 2048`, cooled to `40 C` before every run) | median `tok/s` | best `tok/s` | best `ms` | `Gcyc` | APU W | energy (`J`) | `DR` / `DW` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`loom-serve` GPU-only (Wave 8, 3 patches)** | **`820.6`** | **`823.3`** | **`2,487.6`** | **`4.338`** | `73.7 W` | **`183.4 J`** | `39.11` / `15.48 GB` |
| `loom-serve` GPU-only (Wave 7, 3 patches) | `816.2` | `816.2` | `2,509.1` | `4.369` | `73.2 W` | `183.5 J` | `38.63` / `14.89 GB` |
| `yah_server` GPU-only KV8 (frozen `origin/main`, 93 patches) | `793.6` | `799.1` | `2,580.7` | `4.522` | `72.9 W` | `188.2 J` | `50.67` / `16.92 GB` |
| **`loom-serve` GPU+NPU 50/50 (Wave 8, 3 patches)** | **`1,089.9`** | **`1,091.8`** | **`1,875.8`** | **`2.951`** | `72.2 W` | **`135.4 J`** | `60.11` / `26.08 GB` |

- **`loom-serve` GPU-only beats frozen `yah_server` GPU-only KV8** by **`+27.0 tok/s`** median (`+24.2 tok/s` best, `-85.1 ms` median / `-93.1 ms` best) with **`-11.6 GB` fewer DRAM reads**, matching `tg128` decode at **`15.63 tok/s`** (`ptok=24, ctok=128`, non-MTP GPU-only), and achieving **100% character-for-character greedy parity** (`math_short`, `code_py`, `long_2k` 308/308 chars exact) against frozen `yah_server` FP16 KV.
- **Full 64-layer end-to-end silicon utilization:** all 13 active `swiglu_pair` formats run at `93.9-95.5%` of theoretical FP16->F32 WMMA peak, bringing full end-to-end 64-layer `pp2048` execution (including dequant, RMSNorm, GDN, FlashAttention, KV8, lm_head, and runtime) to **`~93.4%`** of the absolute `4.906 Gcyc` pure-WMMA silicon floor.

## Wave 7: Prefill codegen (Patch #3), MALL reuse, and in-place GDN/residual (2026-12-08)

Targeted codegen, MALL cache-locality, memory-footprint, and occupancy optimizations on top of Wave 6B (`20e9bf5a`), keeping total HRX patches at **3 minimal patches** (`0001-loom-multi-device-stage-execution.patch`, `0002-loom-amdgpu-wmma-bank-allocation.patch`, and `0003-loom-amdgpu-prefill-codegen-opts.patch`), strict **50/50 NPU FFN split (`8704 / 8704`)**, zero persistent host weight copies, and 100% exact W4A16 F16->F32 WMMA precision:

- **Patch #3 (`hrx/patches/0003-loom-amdgpu-prefill-codegen-opts.patch`):** SGPR constant tables, `v_bfi_b32`, unmasked u4 `vector.splati`, untied `v_fma_mixlo_f16.*.init`, `v_pack_b32_f16`, redundant `v_bfe_u32` elimination on 16-bit stores, `.acc_zero` WMMA bank separation, and default `completion_spin_ns = 50000`.
- **In-place `%residual == %y` direct-add `kres_persist` (`ud_kp_epi4`, `40N x 1rt`, `cstg=4000`):** halves active F32 residual traffic (`83.9 -> 41.9 MB` across 128 residual-add GEMMs), eliminates `ud_kp_sl_*` read-back, and reuses `%normalized` for post-attention `rmsnorm`.
- **MALL cache locality & VALU reduction in `ud_f16_wmma.loom`:** Snake WMMA scheduling across all GEMM inner loops; `SW_swz16` + reversed worker order (`K=0..7167` written last so `ffn_down` hits the 32 MB MALL immediately) + Snake `row_tile` in `swiglu_pair` (removing `same_*` `b2` branches slashed `sw_3s3s` L2 misses `20.28M -> 4.38M RD128`, `-78%`); `O16_swz40` + last-group-anchored Snake `row_tile` in `af512_o16`; bit-exact `IQ4_XS` `u8 + 128` biased codebook decode (`ud_store_u8x16_bias128_scaled_lds`, `-600M` VALU instructions across 185 `IQ4_XS` GEMMs).
- **In-place backward causal conv1d & 3-WG/WGP `gdn_chunk`:** new `qwen38_gdn_conv_inplace_f16_spans` (`80 heads x 1 Wave32`, `72 VGPR`, `0 spill`, `0 B LDS`) walks `t = live-1..0` overwriting `%qkv` in place (eliminating the `40 MB x 48 = 1.92 GB` `%qkv_silu` buffer and all 48 `conv_snapshot` dispatches); 3-WG/WGP `qwen38_gdn_chunk_f16_spans` (`165 VGPR`, `0 spill`, `42,880 B LDS`); zero-WG tail skip `qwen38_gdn_recurrent_tail_f16_spans_live`; reverse WG/tile order on `rmsnorm`, `gdn_norm_gate`, and `q_prep`.

### Cooled-per-run matched side-by-side `pp2048` vs frozen `yah_server` (`powercfg.py work`, `DPM=auto`)

Every timed run started from a cooled die (`T_gfx <= 40.0 C` cooldown gap before every individual `pp2048` request), unique uncached exact `ptok = 2048` prefixes (`cached = 0`), `powercfg.py work` (`SPL 80`, STAPM/fast/slow/APU/tctl `[160, 160, 130, 130, 95]`, max fans, `DPM=auto`, NPU turbo), with `powercfg.py stock` restored afterward. Telemetry sampled via `/sys/class/drm/card1/device/gpu_metrics` v3.0:

| mode (`ptok = 2048`, cooled to `40 C` before every run) | median `tok/s` | best `tok/s` | median `ms` | `Gcyc` | APU W | energy (`J`) | `DR` / `DW` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`loom-serve` GPU-only (Wave 7, 3 patches)** | **`816.2`** | **`816.2`** | **`2,509.1`** | **`4.369`** | `73.2 W` | **`183.5 J`** | **`38.63` / `14.89 GB`** |
| `yah_server` GPU-only KV8 (frozen `origin/main`, 93 patches) | `793.6` | `799.1` | `2,580.7` | `4.522` | `72.9 W` | `188.2 J` | `50.67` / `16.92 GB` |
| **`loom-serve` GPU+NPU 50/50 (Wave 7, 3 patches)** | **`1,095.7`** | **`1,100.1`** | **`1,869.2`** | **`2.968`** | `72.6 W` | **`135.6 J`** | `61.11` / `26.14 GB` |

- **`loom-serve` GPU-only beats frozen `yah_server` GPU-only KV8** by **`+22.6 tok/s`** median (`-71.6 ms`), **`-12.0 GB` DRAM reads (`-24%`)**, **`-2.0 GB` DRAM writes (`-12%`)**, and **`-4.7 J`**, while matching `tg128` decode at **`15.70 tok/s`** (`ptok=24, ctok=128`, non-MTP GPU-only).
- **Stock power (`59.7 W`) progression vs Wave 6B (`20e9bf5a`):** Wave 7 cut GPU-only `pp2048` energy from **`200.6 J` -> `163.2 J` (`-37.4 J`, `-18.6%`)**, reaching **`748.2 tok/s` at `59.7 W`** (`4.536 Gcyc`, `35.99 nJ/cyc`, `DR = 39.46 GB`, `DW = 15.50 GB`).
- **Physical silicon & thermal ceiling:** All 336 prefill GEMMs (`96.4%` of GPU-only prefill) run at `93.6-95.0%` of the exact `4.866 Gcyc` FP16->F32 WMMA floor (`99.66 TFLOPs`), and all bandwidth-bound non-GEMM kernels (`rmsnorm`, `gdn_norm_gate`, `q_prep`) run at `85-96%` of LPDDR5X peak (`200-228 GB/s`) with GDN conv/chunk/ab48/kv_prep fully overlapped. At `95 C` thermal equilibrium under `powercfg.py work`, the die stabilizes near `~73.1 W` on a steep `P ~ f^3.5` V/F curve (`183.5 J / 73.1 W = 2,509 ms = 816.2 tok/s`).

## Wave 6B: WMMA bank-conflict allocation (Patch #2) + `completion_spin_ns=50000` (2026-12-07)

Two targeted additions on top of Wave 6 (`c5bc0eef`), keeping total HRX patches at **2 minimal patches** (`0001-loom-multi-device-stage-execution.patch` + `0002-loom-amdgpu-wmma-bank-allocation.patch`, strict **50/50 NPU FFN split `8704 / 8704`**, zero persistent host weight copies):

- **Runtime HAL spin fix (`completion_spin_ns=50000` in `model/devices-npu.json`, `serve/yah_serve.py`, `gates/serve_bench.py`):** upstream `loom-serve` defaulted `.completion_spin_ns = 1000000000` (1.0 s of 100%-CPU busy-spinning on `amd-gpu-retire` per submission), burning `1010 ms` CPU time on GPU-only and `2040 ms` on GPU+NPU and stealing ~10-15 W from the shared Strix Halo APU thermal/power budget. Setting `50 us` drops CPU time to `0-10 ms` (GPU-only) / `40-50 ms` (GPU+NPU), lifting GPU-only clock from `1859-2018 MHz` (`73-77 W`) to `2121-2241 MHz` (`85-93 W`).
- **Patch #2 (`hrx/patches/0002-loom-amdgpu-wmma-bank-allocation.patch`, 539 lines):** qualifies `amdgpu.v_wmma_f32_16x16x16_f16` in `MATRIX_OPERAND_PLACEMENT_QUALIFICATIONS`, enables non-veto numbering trades, and adds residency-preserving bank-aware first-fit allocation. Drops WMMA operand bank conflicts (`avg_BankC`) from `2.00` to `0.00-0.125` across core GEMMs while keeping all **37/37** wide prefill GEMMs at `<= 192 VGPR`, `0` spills (`2 WGs/WGP`).

### Steady-state matched side-by-side `pp2048` vs frozen `yah_server` (KV8, `powercfg.py limits`, auto fans, `DPM=auto`)

Measured back-to-back without inter-request sleep (eliminating the ~1-2 s `hwmon` SMU moving-average decay artifact), matched cold start (`T = 45-47 C`), unique uncached prefixes (`cached = 0`, `ptok = 1983-1999`), both thermal orders, `powercfg.py stock` restored afterward:

| run order / engine | median `tok/s` | `ms` | steady `Gcyc` | avg `MHz` | avg `W` | `J` | `nJ/cyc` | `cpu` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Forward order (`loom` -> `loom+npu` -> `yah`):** | | | | | | | | |
| **`loom-serve` GPU-only (2 patches + `spin=50us`)** | **`701.5`** | **`2839.5`** | **`6.022`** | **`2121`** | `87.6` | `248.6` | `41.28` | `10 ms` |
| **`loom-serve` GPU+NPU 50/50 (2 patches + `spin=50us`)** | **`1026.5`** | **`1947.3`** | **`4.032`** | `2071` | `95.8` | **`186.5`** | `46.27` | `40 ms` |
| `yah_server` GPU-only KV8 (frozen `origin/main`, 93 patches) | `664.9` | `2982.6` | `6.071` | `2035` | `78.5` | `234.0` | `38.55` | `20 ms` |
| **Reverse order (`yah` -> `loom`):** | | | | | | | | |
| `yah_server` GPU-only KV8 (frozen `origin/main`, 93 patches) | `684.8` | `2895.8` | `5.976` | `2064` | `85.0` | `246.2` | `41.21` | `10 ms` |
| **`loom-serve` GPU-only (2 patches + `spin=50us`)** | **`670.7`** | `2970.1` | `6.067` | `2043` | `79.2` | **`235.4`** | **`38.80`** | `10 ms` |
| **2-order mean (`cold first` + `warm second`):** | | | | | | | | |
| **`loom-serve` GPU-only (2 patches)** | **`686.1`** | **`2904.8`** | `6.045` | **`2082`** | `83.4` | `242.0` | `40.04` | `10 ms` |
| `yah_server` GPU-only KV8 (93 patches) | `674.9` | `2939.2` | `6.024` | `2050` | `81.8` | `240.1` | `39.88` | `15 ms` |

- `loom-serve` GPU-only with **2 minimal HRX patches** beats frozen `yah_server` (93 patches) in both cold-first (`701.5` vs `684.8 tok/s`, `+16.7 tok/s`) and warm-second (`670.7` vs `664.9 tok/s`, `+5.8 tok/s`) -- averaging **`+11.2 tok/s (+1.7%)`** faster at **`0.3%` cycle parity (`6.045` vs `6.024 Gcyc`)** and `+32 MHz` higher sustained clock.
- `loom-serve` GPU+NPU 50/50 hits **`1026.5 tok/s`** even in the warm slot (`+52%` faster than `yah_server` GPU-only at `-23%` lower energy, `186.5 J` vs `240.1 J`).

### Standalone hardware clock-free prefill cycle microbenchmarks (`rocprofv3`, `M = 2048`, `gfx1151`)

Measured directly with `rocprofv3` hardware performance counters (`SQ_BUSY_CYCLES / 20`, `SQ_INSTS_VALU`, `GL2C_EA_RDREQ_128B`), independent of GPU clock frequency (`floor = FLOPs / 20480` on 40-CU RDNA 3.5):

#### Prefill GEMM kernels (Wave 5D -> Wave 6 -> Wave 6B with Patch #2)

| kernel | shape (`K -> N`) | VGPR / spills | Wave 5D `Mcyc` | Wave 6 `Mcyc` | Wave 6B `Mcyc` | % WMMA peak | `VALU` | `RD128` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ggml_linear_iq4_xs_iq4_xs_f16_wmma_swiglu_pair` | `5120 -> 17408 x2` | `192 / 0` | `42.208` | `40.305` | **`38.264`** | **`93.2%`** | `223.2M` | `7.21M` |
| `ggml_linear_iq3_s_iq4_xs_f16_wmma_swiglu_pair` | `5120 -> 17408 x2` | `192 / 0` | n/a | `40.152` | **`38.860`** | **`91.7%`** | `211.5M` | `3.92M` |
| `ggml_linear_iq3_s_iq3_s_f16_wmma_swiglu_pair` | `5120 -> 17408 x2` | `192 / 0` | `41.881` | `40.366` | **`38.608`** | **`92.3%`** | `231.2M` | `9.04M` |
| `ggml_linear_iq3_xxs_iq3_s_f16_wmma_swiglu_pair` | `5120 -> 17408 x2` | `191 / 0` | `~42.1` | `39.162` | **`38.093`** | **`93.6%`** | `201.8M` | `4.37M` |
| `ggml_linear_iq4_xs_q4_k_f16_wmma_swiglu_pair` | `5120 -> 17408 x2` | `187 / 0` | n/a | `39.921` | **`37.642`** | **`94.7%`** | `200.5M` | `5.59M` |
| `ggml_linear_q5_k_q5_k_f16_wmma_swiglu_pair` | `5120 -> 17408 x2` | `190 / 0` | n/a | `41.681` | **`39.907`** | `89.3%` | `227.3M` | `4.30M` |
| `ggml_linear_iq4_xs_f16_af512_o16` | `5120 -> 10240` | `192 / 0` | `12.315` | `11.958` | **`11.701`** | `89.6%` | `63.5M` | `1.22M` |
| `ggml_linear_q4_k_f16_af512_o16` | `5120 -> 10240` | `190 / 0` | n/a | `11.819` | **`11.181`** | **`93.8%`** | `55.7M` | `1.25M` |
| `ggml_linear_iq3_s_f16_af512_o16` | `5120 -> 10240` | `190 / 0` | `12.063` | `11.898` | **`11.240`** | **`93.3%`** | `62.8M` | `1.14M` |
| `ggml_linear_iq4_xs_f16_af512_o16` | `5120 -> 6144` | `192 / 0` | `7.443` | `7.187` | **`7.035`** | `89.4%` | `38.1M` | `0.87M` |
| `ggml_linear_iq4_xs_f16_kres_persist` | `17408 -> 5120` | `192 / 0` | `20.667` | `20.280` | **`19.374`** | **`92.0%`** | `103.1M` | `4.76M` |
| `ggml_linear_iq3_s_f16_kres_persist` | `17408 -> 5120` | `188 / 0` | `20.966` | `20.489` | **`19.399`** | **`91.9%`** | `101.6M` | `3.60M` |
| `ggml_linear_iq3_xxs_f16_kres_persist` | `17408 -> 5120` | `191 / 0` | n/a | `20.213` | **`19.205`** | **`92.8%`** | `91.0M` | `3.39M` |
| `ggml_linear_q5_k_f16_kres_persist` | `17408 -> 5120` | `179 / 0` | n/a | `20.629` | **`19.773`** | **`90.2%`** | `103.5M` | `5.36M` |
| `ggml_linear_q4_k_f16_kres_persist` | `17408 -> 5120` | `179 / 0` | n/a | `20.502` | **`19.552`** | **`91.2%`** | `91.8M` | `4.35M` |
| `ggml_linear_iq4_xs_f16_kres_persist` | `6144 -> 5120` | `192 / 0` | `7.775` | `7.472` | **`7.197`** | `87.4%` | `38.3M` | `1.99M` |

#### Non-GEMM prefill kernels (`M = 2048`, total across 64 layers)

| kernel | calls | Wave 5D total `Mcyc` | Wave 6B total `Mcyc` | delta | VGPR / LDS |
|---|---:|---:|---:|---:|---|
| `qwen38_rmsnorm_f16_prefill` | 127 | `115.5` | **`98.6`** | **`-17.0 Mcyc (-14.7%)`** | `140 VGPR`, `28,736 B` |
| `qwen38_attention_spans_f16_io_matrix` (`FA2x32`) | 16 | `84.3` | **`76.5`** | **`-7.8 Mcyc (-9.3%)`** | `192 VGPR` (was `200`), `25,344 B` |
| `qwen38_gdn_conv_parallel_f16_spans` | 48 | `62.9` | **`43.7`** | **`-19.2 Mcyc (-30.5%)`** | `38 VGPR`, `0 B` |
| `qwen38_attention_query_prepare_f16_spans` | 16 | `26.0` | **`22.6`** | **`-3.4 Mcyc (-13.1%)`** | `62 VGPR`, `0 B` |
| `qwen38_gdn_chunk_f16_spans` (overlaps `attn_gate`) | 48 | `99.8` | `102.0` | unchanged | `236 VGPR`, `59,776 B` |
| `qwen38_gdn_norm_gate_f16in_f16_prefill` | 48 | `32.3` | `32.3` | ~100% DRAM BW | `23 VGPR`, `4,096 B` |
| `ggml_linear_q8_0_ab48_f16_wmma` (overlaps `attn_qkv`) | 48 | `18.8` | `17.8` | unchanged | `104 VGPR`, `13,824 B` |

## End-to-end matched 2K-32K prefill and decode (Wave 5D, 2026-12-07)

All runs executed on the same box (`AMD Ryzen AI MAX+ 395`, `32 GB LPDDR5X-8000`) under identical conditions: AC power, `powercfg.py limits` (STAPM/fast/slow/APU/tctl `[139-160, 160, 130, 130, 95]`, fans on **auto**, GPU DPM **auto**, NPU turbo), unique uncached prefixes (`cached=0` verified), cooled starts (`k10 = 58 C`), greedy decoding (`temperature = 0`, `enable_thinking = false`), `powercfg.py stock` restored afterward.

Because auto-fan thermal ceilings (`tctl = 95 C`) vary GPU SCLK dynamically across runs, both wall-clock throughput (`tok/s`) and integrated GPU clock cycles (`Gcyc = integral(freq1_input dt) / 1e9`), energy (`J`, `nJ/cyc`), and average GPU SCLK (`MHz`) are reported.

Wave 5D combines (on top of `6d750a79`, keeping strict **50/50 NPU FFN split `8704 / 8704`**):
- **GPU prefill GEMM cycle & energy efficiency:** `v_fma_mix_f16` direct-LDS-store decoders (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`), `bpre1 + scf.schedule.fence` (`fence_cf`) in `af512` and `swiglu_pair` (all 51 active prefill GEMM kernels `<= 192 VGPR` = 2 WGs/WGP, cutting `IQ3_S`/`IQ3_XXS` VALU by ~37% and DRAM reads by ~50%), persistent 1-WG-per-N-tile residual-add `kres_persist` (`%res -> %y` ping-pong, overlapping prior tile's residual add with weight decode/MMA), `O16` (`f16` output) on `attn_qkv`/`attn_gate`/`attn_q`, fused `alpha+beta` Q8_0 GEMM (`@ggml_linear_q8_0_ab48_f16_wmma`), and Layer 63 last-token O+FFN trim when `draft_depth = 0`.
- **State-stationary chunked DeltaNet (`DNSS`) & full F16 pipelines:** `model/gen_gdn_chunk.py` (`C = 32`, 9 waves, state `S^T` in registers, `147.9 -> 104.7 Mcyc`, `+41.2%`), overlapped with `attn_gate` in GPU-only mode; zero-barrier coalesced `gdn_conv_parallel_f16_spans` and `DNO16` (`f16`) GDN output/norm-gate aligned across both GPU-only and GPU+NPU paths (`@gpu_unpack_c_bf16_f16_2048`); full F16 attention Q/gate/out pipeline (`model/gen_attn_fa.py`).

| workload | `6d750a79` GPU-only | Wave 5D GPU-only | `6d750a79` GPU+NPU | Wave 5D GPU+NPU (50/50) | Wave 5D vs GPU-only | Wave 5D vs `6d750a79` | Wave 5D telemetry (GPU-only / GPU+NPU) |
|---|---:|---:|---:|---:|---:|---:|---|
| 2K prefill (`~2,015` tok, best of 3) | `616.9 tok/s` | **`679.7 tok/s`** (`2.96 s`, `5.046 Gcyc`, `196.2 J`) | `982.1 tok/s` | **`1,048.3 tok/s`** (`1.92 s`, `3.023 Gcyc`, `128.8 J`) | **1.54x (+54.2%)** | **+10.2% GPU / +6.7% hybrid** | `1703 MHz 66.2W 38.9 nJ/cyc` / `1572 MHz 67.0W 42.6 nJ/cyc` |
| 2K prefill (`~2,015` tok, median of 3) | `616.9 tok/s` | **`671.3 tok/s`** (`3.00 s`, `5.096 Gcyc`, `202.6 J`) | `982.1 tok/s` | **`1,046.2 tok/s`** (`1.93 s`, `3.022 Gcyc`, `128.8 J`) | **1.56x (+55.8%)** | **+8.8% GPU / +6.5% hybrid** | `1699 MHz 67.4W 39.7 nJ/cyc` / `1568 MHz 66.9W 42.6 nJ/cyc` |
| 8K prefill (`~7,870` tok) | `580.6 tok/s` | **`615.2 tok/s`** (`12.79 s`, `24.64 Gcyc`, `909.8 J`) | `900.8 tok/s` | **`973.1 tok/s`** (`8.09 s`, `15.96 Gcyc`, `674.3 J`) | **1.58x (+58.2%)** | **+6.0% GPU / +8.0% hybrid** | `1927 MHz 71.1W 36.9 nJ/cyc` / `1973 MHz 83.4W 42.3 nJ/cyc` |
| 32K prefill (`~31,393` tok) | `317.6 tok/s` | **`500.1 tok/s`** (`62.77 s`, `111.13 Gcyc`, `3968 J`) | `631.0 tok/s` | **`749.8 tok/s`** (`41.87 s`, `77.04 Gcyc`, `3188 J`) | **1.50x (+49.9%)** | **+57.5% GPU / +18.8% hybrid** | `1770 MHz 63.2W 35.7 nJ/cyc` / `1840 MHz 76.2W 41.4 nJ/cyc` |
| Decode (`128` tok, MTP `d=3`) | n/a | `22.72 tok/s` (`chat`) | `24.45 tok/s` | `22.43 tok/s` (`chat-npu`) | parity | parity | `DPM=auto` |

Note on 2K clock scaling: in the Wave 5D 2K runs, auto-fan ramp held average GPU SCLK to `1703 MHz` (GPU-only) and `1572 MHz` (hybrid) vs `2040-2047 MHz` in the `6d750a79` runs. Normalized to `2040-2200 MHz`, `5.046 Gcyc` GPU-only corresponds to `814-878 tok/s` and `3.022 Gcyc` hybrid corresponds to `1,360+ tok/s`.

### Standalone hardware clock-free GEMM cycle microbenchmarks (`rocprofv3`, `M = 2048`, `gfx1151`)

Measured directly with `rocprofv3` hardware performance counters (`SQ_BUSY_CYCLES / 20`, `SQ_INSTS_VALU`, `GL2C_EA_RDREQ_128B`, `GL2C_EA_WRREQ_64B`) -- completely independent of GPU clock frequency or concurrent system load (`floor = FLOPs / 20480` on 40-CU RDNA 3.5):

| kernel | shape (`K -> N`) | VGPR / spills | `Mcyc` | % WMMA peak | `VALU` | `RD128` | `WR64` |
|---|---|---:|---:|---:|---:|---:|---:|
| `ggml_linear_iq4_xs_f16_af512_o16` | `5120 -> 10240` | `184 / 0` | `12.315` | `85.1%` | `63.9M` | `166.4 MB` | `40.1 MB` |
| `ggml_linear_iq3_s_f16_af512_o16` | `5120 -> 10240` | `192 / 0` | `12.063` | `86.9%` | `72.4M` | `379.3 MB` | `41.2 MB` |
| `ggml_linear_iq4_xs_f16_af512_o16` | `5120 -> 6144` | `184 / 0` | `7.443` | `84.5%` | `38.3M` | `154.2 MB` | `23.3 MB` |
| `ggml_linear_iq4_xs_iq4_xs_f16_wmma_swiglu_pair` | `5120 -> 17408 x2` | `184 / 0` | `42.208` | `84.5%` | `230.6M` | `579.5 MB` | `71.1 MB` |
| `ggml_linear_iq3_s_iq3_s_f16_wmma_swiglu_pair` | `5120 -> 17408 x2` | `184 / 0` | `41.881` | `85.1%` | `266.5M` | `518.9 MB` | `71.0 MB` |
| `ggml_linear_iq3_xxs_iq3_xxs_f16_wmma_swiglu_pair` | `5120 -> 17408 x2` | `192 / 0` | `42.128` | `84.6%` | `258.4M` | `480.6 MB` | `71.3 MB` |
| `ggml_linear_iq4_xs_f16_kres_persist` | `17408 -> 5120` | `184 / 0` | `20.667` | `86.3%` | `105.7M` | `579.5 MB` | `83.6 MB` |
| `ggml_linear_iq3_s_f16_kres_persist` | `17408 -> 5120` | `192 / 0` | `20.966` | `85.0%` | `115.0M` | `505.8 MB` | `82.8 MB` |
| `ggml_linear_iq4_xs_f16_kres_persist` | `6144 -> 5120` | `184 / 0` | `7.775` | `80.9%` | `40.0M` | `276.8 MB` | `82.9 MB` |

## Earlier 2K-128K matched baseline (`6d750a79`, 2026-11-30)

Reference baseline prior to Wave 1-5D (including 64K and 128K full-context runs under the same `powercfg.py limits` protocol):

| workload | `loom-serve` GPU-only (`target-only-128k`) | `loom-serve` Stage 5B (`0e3fd44d`) | `loom-serve` GPU+NPU (`6d750a79`) | vs GPU-only | vs Stage 5B | `6d750a79` telemetry |
|---|---:|---:|---:|---:|---:|---|
| 2K prefill (`1,952` tok) | `616.9 tok/s` (`3.16 s`) | `796.6 tok/s` (`2.52 s`) | **`982.1 tok/s`** (`1.99 s`) | **1.59x (+59.2%)** | **+23.3%** | `DPM=auto k10=90.4C gpu=90C 91.2W 2047 MHz` |
| 8K prefill (`7,792` tok) | `580.6 tok/s` (`13.42 s`) | `742.5 tok/s` (`10.77 s`) | **`900.8 tok/s`** (`8.65 s`) | **1.55x (+55.1%)** | **+21.3%** | `DPM=auto k10=95.6C gpu=89C 88.2W 2046 MHz` |
| 32K prefill (`31,213` tok) | `317.6 tok/s` (`98.27 s`) | `475.9 tok/s` (`64.19 s`) | **`631.0 tok/s`** (`49.47 s`) | **1.99x (+98.7%)** | **+32.6%** | `DPM=auto k10=95.8C gpu=92C 70.0W 1743 MHz` |
| 64K prefill (`62,413` tok) | `298.8 tok/s` (`208.89 s`) | `227.2 tok/s` (`277.93 s`) | **`438.6 tok/s`** (`142.31 s`) | **1.47x (+46.8%)** | **1.93x (+93.0%)** | `DPM=auto k10=95.8C gpu=92C 55.0W 1236 MHz` |
| 128K prefill (`121,894` tok) | `219.5 tok/s` (`555.39 s`) | n/a | **`243.9 tok/s`** (`499.80 s`) | **1.11x (+11.1%)** | works cleanly | `DPM=auto k10=96.1C gpu=93C 60.0W 713 MHz` |
| Decode (`128` tok, MTP `d=3`) | n/a | `24.9 tok/s` | **`24.45 tok/s`** (`chat-npu`) | n/a | parity | `DPM=auto k10=95.1C gpu=88C 74.0W 1359 MHz` |

### Comparison vs frozen `yah_server --npu` (`origin/main` `4c4c1303`, 93 HRX patches)

| workload | frozen `yah_server --npu` | `loom-serve` (Wave 5D, 1 patch) | speedup |
|---|---:|---:|---:|
| 2K prefill (`~2000` tok) | `656.4 tok/s` (`2.94 s`) | **`1,048.3 tok/s`** (`1.92 s`) | **1.60x (+59.7%)** |
| 8K prefill (`~8000` tok) | `605.4 tok/s` (`12.73 s`) | **`973.1 tok/s`** (`8.09 s`) | **1.61x (+60.7%)** |
| 32K prefill (`~31K` tok) | HTTP 500 at `--ctx 32768` | **`749.8 tok/s`** (`41.87 s`) | works cleanly |
| 64K / 128K prefill | unsupported | **`438.6` / `243.9 tok/s`** (`6d750a79`) | works cleanly |
| Decode (`128` tok, MTP `d=3`) | `15.0 tok/s` (`8.54 s`) | **`22.43-24.45 tok/s`** | **1.50x-1.63x** |

### Progression across `loom-serve` stages (`2K`, `8K`, `32K`, `64K` prefill)

| stage | commit | 2K | 8K | 32K | 64K | key change |
|---|---|---:|---:|---:|---:|---|
| Stage 5A (1x16 KV8 FA + Phase-1 NPU) | `fa037c5e` | n/a | `514.9` | `291.9` | n/a | 32-core NPU Phase-1 + Phase-2 50/50 FFN (`B = 1024`) |
| Stage 5B (wide `fa2x32` KV8 FA) | `0e3fd44d` | `796.6` | `742.5` | `475.9` | `227.2` | 1-way `V^T_lds`, 8-reg `O`, FA4 rescale skip |
| Stage 6 (M=2048 + NPU FA split) | `6d750a79` | `982.1` | `900.8` | `631.0` | `438.6` | `B = 2048` single-dispatch NPU GEMM + NPU FlashAttention split |
| Wave 5D (cycle & energy efficiency) | HEAD | **`1,048.3`** | **`973.1`** | **`749.8`** | n/a | `kres_persist`, `bpre1+fence_cf`, `DNSS`, `DNO16`, full F16 FA/GDN, L63 trim |

## Standalone FlashAttention microbenchmarks (2026-11-30)

Measured via `loom-benchmark --measure=dispatch_complete --input-ring-count=1 --batch-size=1` (stock power, auto fans):

### 32-core AIE2P NPU FlashAttention (`model/gen_npu_attn.py`, `xdna://0?columns=8`)

Single XDNA dispatch processing all `12,288` query rows (`m_batches = 24` = 6 Q heads x 2048 tokens = 1 full KV head) with 16-way hardware circuit multicast and interleaved K/V ping-pong:

| kernel | keys/dispatch | qrows/dispatch | min (ms) | p50 (ms) | us / 32-key step |
|---|---:|---:|---:|---:|---:|
| `npu_attn_kv1_4k` | 4,096 | 12,288 | 4.616 | 4.649 | 1.503 |
| `npu_attn_kv1_8k` (production) | 8,192 | 12,288 | **8.064** | **8.099** | **1.313** (`1.008 ms/1K keys`) |

### GPU `fa2x32` KV8 FlashAttention (`model/gen_attn_fa.py`, `rdna://0`, `B = 2048`, 4 KV heads)

| context | full GPU (4 KV heads, min ms) | 3/4 GPU share (3 KV heads) | NPU share (`kv_head=3`, `n_chunks x 8.06 ms`) | NPU slack behind GPU |
|---:|---:|---:|---:|---:|
| 8,192 | 12.91 | 9.69 | n/a (`start_pos < 8224`) | n/a |
| 32,768 | 57.14 | 42.85 | 24.2 (`3 x 8K`) | **-18.7 ms (100% hidden)** |
| 65,536 | 113.24 | 84.93 | 56.4 (`7 x 8K`) | **-28.5 ms (100% hidden)** |
| 131,072 | 225.49 | 169.12 | 121.0 (`15 x 8K`) | **-48.1 ms (100% hidden)** |

## Fail-closed verification scorecard (Wave 10, 2026-12-09)

| gate | result | key metrics |
|---|---|---|
| `gates/motif_check.py` | **7/7 PASS** | All 7 GGML format motifs `max_abs = 0.000e+00` on `rdna://0`, `--sanitizer=all` |
| `gates/linear_check.py --sanitizer=all` | **42/42 PASS** | All 12 GGML formats (GEMV, WMMA, AF512, SwiGLU, 11 `kres_persist` tests) on `rdna://0`, `--sanitizer=all` |
| `gates/kv8_check.py --sanitizer=all` | **4/4 PASS** | Prefill `cos = 0.99997861` (`rel_l2 = 6.542e-3`), decode `cos = 0.99997866`, `--sanitizer=all` |
| `gates/npu_gemm_check.py` | **12/12 PASS** | All 12 formats end-to-end GPU->NPU(32-core ERT async egress)->GPU, `cos = 0.99983-0.99997`, `DPM=auto`, 0 new dmesg faults |
| `gates/npu_attn_check.py` | **PASS** | Single-chunk `cos = 0.999941`, 2-chunk additivity `cos = 0.999941`, e2e paged 16K GPU+NPU (`T = 387`, GPU ASAN) **`cos = 0.999989`** (`0.999956` on NPU heads `18..23`), `DPM=auto`, 0 new dmesg faults |
| `gates/npu_pingpong_check.py` | **PASS** | 1000 + 100 post-5.5s-autosuspend iterations bit-exact (`252.1 us/iter`), negative fail-closed check, `DPM=auto`, 0 new dmesg faults |
| `gates/parity_check.py --compare-npu --require-auto-dpm` | **5/5 PASS** | `math_short`, `code_py`, `needle_2k`, `long_10k` (`11,764` tok hitting NPU FA) all `exact=True`; `long_2k` `jacc=0.72`, `DPM=auto` |
| `gates/parity_check.py --require-auto-dpm` (vs frozen `yah_server`) | **3/3 PASS** | `math_short` (`31/31`), `code_py` (`179/179`), and `long_2k` (`308/308` chars) all `exact=True` (`1.00`), `DPM=auto` |
| `gates/npu_stress_check.py --runs 50` | **50/50 PASS** | 50 hybrid `chat-npu` runs incl. 5.5s NPU autosuspend (`84.3 s`), `DPM=auto`, 0 new dmesg faults |
| `gates/serve_api_check.py` | **8/8 PASS** | `/health`, `/v1/models`, `/v1/status`, `--ui`, `/v1/chat/completions`, `/v1/responses` (sync+SSE+reasoning), prefix cache (`cached_tokens=558`), tool calling (`chat-npu`), `DPM=auto` |

## Experiments tried and discarded

- **`20N x 2rt` (`split_rt`) in `kres_persist` for `K > 10240`:** reduced `kp_4x_17k` DRAM reads by `-1.5 GB` (`cstg=300`), but lowered `kp_4x_17k` WMMA efficiency `94.4% -> 91.8%` (`+35 Mcyc` across 64 layers) and regressed live `pp2048` on all metrics (`163.9-169.2 J` / `4.563-4.631 Gcyc` vs `163.2 J` / `4.536 Gcyc` for `40N x 1rt`, `cstg=4000`).
- **Fused norm-gate inside `gdn_chunk`:** lost `attn_gate` overlap and regressed end-to-end energy by `+15-33 J`.
- **Reusing `%qkv` / `%query_gate_projection` for `%gated_gdn` / `%swiglu`:** increased live DRAM reads by `+2.0 GB` and writes by `+0.25 GB` due to strided `swiglu_pair` writes over the 80 MB buffer.
- **`same_*` `b2` branches in `swiglu_pair`:** regressed `sw_4x4x` (`RD128 5.54M -> 10.09M`, `+7M` VALU) and inflated `sw_3s3s` L2 misses (`20.28M` vs `4.38M RD128` without the `same_*` branch).
- **`FA2x32` global `V`/`K_next` prefetch and 2-deep LDS pipelining:** pushed `FA2x32` over `192 VGPR` (`207 VGPR`, `44` spills) or increased VALU rematerialization (`76.0M -> 95.2M`) because the `2.2 MB` KV8 cache already fits in L2.
- **`%cstg = 500` for `K <= 8192` in `kres_persist`:** regressed `kp_4x_6k` efficiency `91.5% -> 84.9%`; kept `%cstg = 4000`.

- **Non-temporal cache hints (`SLC`/`DLC`) on prefill GEMM weight loads (`0045`):** regressed `o16_4x_10k` (`11.69 -> 12.14-12.20 Mcyc`, `RD128` `1.22M -> 3.50M`) and `sw_4x4x` (`RD128` `7.00M -> 11.74M`) because 4 row-tiles reuse weights in L2/MALL and 4 threads share each 8-byte block header; reverted `0045` to keep the patch set at 2 minimal patches.

- **Lower L2 swizzle (`swz = 4..10` or `tokfast`) on `swiglu_pair` / `af512`:** increased `RD128` 2-3x (`6.1M -> 15.7-22.4M`) by breaking `A` L2 sharing across WGPs; `swz = 20` is optimal.
- **`lut256` (1 KiB `view<256x2xf16>`) and biased subnormal FMA on `IQ4_XS`:** neutral or pushed `sw_4x4x` / `kp_4x_17k` to `193-200 VGPR` (1-8 over the 192-VGPR occupancy cliff); kept `cb4` + `@ud_store_i8x16_scaled_lds`.
- **Combining `ud_kp_gen_khalf_sl` split load/store with in-loop `batch8` in `kres_persist`:** pushed all `kres_persist` kernels over 192 (`194-200 VGPR`, dropping efficiency to `65-79%`).
- **10 head-group x 128-thread `gdn_conv_parallel_f16_spans`:** `77 VGPR` + Q/K vs V workgroup imbalance made it slower (`1.272 Mcyc`) than the balanced 160-thread 5-Wave32 design with `block_t = 128` (`1.120 Mcyc`, `38 VGPR`).

- **`dbufw` (double-buffered LDS RHS fragments) in `af512` and `swiglu_pair`:** added +8 VGPRs right at the 192-VGPR 2-WG/WGP boundary, triggering LLVM `v_mov_b32` register-copy thrashing (`+150M` extra VALU/layer on `IQ3_S`/`IQ3_XXS`) and L2/MALL churn (`+400-670 MB` extra RD128/layer). Replaced by single-buffered LDS load + `scf.schedule.fence` (`fence_cf`) + `bpre1`.
- **`bpre1` on `IQ3_S` in `kres_persist`:** compiled to `199 VGPR` (1 WG/WGP, `24.10 Mcyc`), whereas `bpre0` compiled to `185 VGPR` (2 WGs/WGP, `21.29 Mcyc`). Kept `bpre0` for non-`IQ4_XS` formats in `kres_persist`.
- **Role-split `R2P` FlashAttention (4 QK waves + 4 PV waves):** 4 PV waves must hold `128` F32 `O` accumulators per thread (`256` VGPRs, `240 B` scratch spills -> 1 WG/WGP), losing to 8-wave symmetric `fa2x32` (`192` VGPRs, `0` spills, 2 WGs/WGP).
- **Software-pipelined KV8 global loads across QK/PV WMMAs in `fa2x32`:** pushed register pressure from `192` -> `193-195` VGPRs across the `gfx1151` 192-VGPR occupancy cliff, regressing standalone 16K latency by `+1.1 to +3.5 ms`.
- **Unaligned `V^T_lds` strides (`130` / `132` F16):** broke 16-byte `ds_load_b128` PV reads (`29.0-34.6 ms` vs `19.2 ms` with `136` F16).
- **128-key grouped `PV` in NPU FlashAttention:** running 4 `K` steps then 4 `V` steps stalled K/V DMA overlap (`1.41 us/step` vs `1.31 us/step` for 32-key interleaved K/V ping-pong).
- **`n_keys = 16384` single-dispatch NPU FlashAttention:** periodic Shim DMA (`period = 1024`) exceeded the AIE2P Shim BD bank limit (`XDNA/051`); `n_keys = 8192` (`period = 512`) compiles cleanly in pure upstream Loom 0.3 at `8.064 ms` per dispatch.
- **`C_MAX = 250.0` Cauchy-Schwarz shift in NPU FlashAttention:** overflowed FP32 `l_acc`/`O` (`2^120 * 2^17 > 2^128`); lowered to `C_MAX = 232.0` (`max P = 2^104`, sum over 128K keys `<= 2^121 < 2^128`, zero FP32 overflow up to 128K context).
- **Persistent host RAM pre-decoded NPU weights:** dropped in favor of transient on-the-fly GPU BFP16EBS8 decode-ahead, keeping persistent host weight copies at `0 bytes`.
