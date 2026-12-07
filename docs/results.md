# Results

Matched end-to-end benchmarks, hardware clock-free cycle microbenchmarks, fail-closed accuracy gate results, and discarded experiments for `Qwen3.8-27B-UD-IQ4_XS` on AMD Strix Halo (`gfx1151` + 8-column `xdna2`).

## Wave 6: Clock-free prefill cycle & energy efficiency (2026-12-07)

All changes in Wave 6 are pure upstream Loom 0.3 IR (zero `LOOM_EXP_*`, zero extra HRX patches, zero `model/hrx_lib/` edits, zero persistent host RAM weight copies, strict **50/50 NPU FFN split `8704 / 8704`**):

- **Wide prefill GEMM kernels (`iq_common.loom`, `iq3_s.loom`, `iq3_xxs.loom`, `ud_f16_wmma.loom`):**
  - `sgt1 + gaddr` byte-addressed LDS sign/grid tables for `IQ3_S` (1 KiB) and `IQ3_XXS` (512 B), packed `vector<4xi32>` `IQ4_XS` raw loads, `wlate + bpre2` pipelining on `IQ4_XS`/`IQ3_S`/`IQ3_XXS` (and `bpre2` on mixed `IQ2_S`/`Q3_K` SwiGLU pairs), `MX_SWZ` on mixed SwiGLU pairs, same-lane `epi4` epilogue (zero `buffer.fence scope(device)`), `batch8` final tile, `swz = 20`, zero stagger on `swiglu_pair`, and lowered stagger (`1000`) on `af512`.
  - All 37 wide prefill GEMM kernels (`17` SwiGLU pairs + `12` `af512` + `8` `kres_persist`) compile at `<= 192 VGPR`, `0` spills, `40,960 B` LDS (`2 WGs/WGP`).
- **Non-GEMM prefill kernels (`layer_prefill.loom`, `gen_attn_fa.py`, `attention_kv8_spans.loom`, `gdn_prefill.loom`):**
  - `qwen38_rmsnorm_f16_prefill`: `batch_p = 2` + 16B `vector<8xf16>` stores (`115.5 -> 98.6 Mcyc` across 127 calls, `-14.7%`, `-25%` VALU, `-13%` RD128, `140 VGPR, 0 spills`).
  - `qwen38_attention_spans_f16_io_matrix` (`FA2x32`): `scf.schedule.fence` after PV `vector.mma` eliminated a `200 VGPR` occupancy cliff down to **`192 VGPR, 0 spills`** (`2 WGs/WGP`, `84.3 -> 76.5 Mcyc` across 16L, `-9.3%`, `-10%` RD128).
  - `qwen38_attention_query_prepare_f16_spans`: rewritten to Wave32-per-head (`8` tokens/WG), 16B coalesced loads/stores, zero LDS (`0 B`), zero workgroup barriers, hoisted RoPE frequencies, XOR-4 in-register RoPE (`26.0 -> 22.6 Mcyc` across 16L, `-13.1%`, `-40%` VALU, `62 VGPR, 0 spills`).
  - `qwen38_gdn_conv_parallel_f16_spans`: upgraded from 16-token blocks to **128-token blocks** (`62.9 -> 53.8 Mcyc` across 48L, `-14.5%`, `38 VGPR, 0 spills, 0 LDS`).

### Matched side-by-side `pp2048` vs frozen `yah_server` (KV8, `powercfg.py limits`, auto fans, `DPM=auto`)

Both thermal orders were measured on the same machine (`ptok = 1996-2003`, `cached = 0`, auto fans, `powercfg.py stock` restored afterward). Sysfs `Gcyc = integral(freq1_input dt) / 1e9` under-reports dynamic `sclk` identically for both servers (~11% below hardware counters), so cycle ratios and `nJ/cyc` are directly comparable side-by-side. Note: active background desktop/agent load was present on the machine during these runs (`~8%` GPU, periodic CPU bursts).

| run order / engine | median `tok/s` | `ms` | `Gcyc` (sysfs) | avg `MHz` | avg `W` | `J` | `nJ/cyc` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Forward order (`loom` -> `loom+npu` -> `yah`):** | | | | | | | |
| `loom-serve` GPU-only (`target-only`) | `632.1` | `3157.6` | `5.188` | `1643` | `58.9` | `186.0` | `35.84` |
| **`loom-serve` GPU+NPU 50/50 (`target-only-npu`)** | **`989.3`** | **`2024.6`** | **`2.947`** | `1456` | `58.3` | **`118.0`** | `40.03` |
| `yah_server` GPU-only KV8 (frozen `origin/main`) | `649.2` | `3074.6` | `4.831` | `1571` | `55.4` | `170.4` | `35.28` |
| **Reverse order (`yah` -> `loom`, quiet session):** | | | | | | | |
| `yah_server` GPU-only KV8 (frozen `origin/main`) | `729.5` | `2736.3` | `4.645` | `1698` | `65.9` | `180.4` | `38.83` |
| `loom-serve` GPU-only (`target-only`) | `667.8` | `2988.8` | `4.969` | `1663` | `61.2` | `183.0` | **`36.82`** |

Key findings from side-by-side profiling and ISA audit (`llvm-objdump -d`):
- **Energy efficiency:** At matched GPU clock (`~1692-1698 MHz`), `loom-serve` GPU-only achieves **`36.60-36.82 nJ/cyc`** vs `yah_server`'s **`38.83 nJ/cyc`** (`-5.7%` energy per cycle) and matches total prompt energy (`181-183 J` vs `180.4 J`). Hybrid `loom-serve` GPU+NPU 50/50 beats `yah_server` GPU-only by **`+340 tok/s (+52.4%)`** while cutting total prompt energy by **`-30.8%` (`118.0 J` vs `170.4 J`)**.
- **Root cause of the remaining `+7.0%` GPU-only cycle gap (`4.969` vs `4.645 Gcyc`):** Upstream LLVM allocates `v[24:31]`, `v[152:159]`, and `v[184:191]` (all `0 mod 4`) for `v_wmma` operands in 18 of 19 GEMM kernels (`BankC = 2.00` 3-way RDNA3 VGPR bank-0 conflict, capping hardware WMMA issue efficiency at `8/9 = 88.89%`). By contrast, the 4 mixed SwiGLU kernels that naturally land at `191 VGPR` (`sw_3x3s` **`91.0%`**, `sw_3x2s` **`90.9%`**, `sw_2x2s` **`90.2%`**) break the bank-0 collision (`B = v[183:190]`, bank 3) and pass `88.89%`. Frozen `yah_server` reaches `92-93.4%` WMMA efficiency via a custom LLVM backend register-allocation patch (`HRX 0051` / `HRX 0049`), which is intentionally excluded by our pure upstream Loom 0.3 constraint.

### Standalone hardware clock-free prefill cycle microbenchmarks (`rocprofv3`, `M = 2048`, `gfx1151`)

Measured directly with `rocprofv3` hardware performance counters (`SQ_BUSY_CYCLES / 20`, `SQ_INSTS_VALU`, `GL2C_EA_RDREQ_128B`), independent of GPU clock frequency (`floor = FLOPs / 20480` on 40-CU RDNA 3.5):

#### Prefill GEMM kernels (Wave 5D -> Wave 6)

| kernel | shape (`K -> N`) | VGPR / spills | Wave 5D `Mcyc` | Wave 6 `Mcyc` | % WMMA peak | `VALU` | `RD128` |
|---|---|---:|---:|---:|---:|---:|---:|
| `ggml_linear_iq4_xs_iq4_xs_f16_wmma_swiglu_pair` | `5120 -> 17408 x2` | `192 / 0` | `42.208` | **`40.305`** | `88.5%` | `223.2M` | `7.93M` |
| `ggml_linear_iq3_s_iq3_s_f16_wmma_swiglu_pair` | `5120 -> 17408 x2` | `192 / 0` | `41.881` | **`40.366`** | `88.3%` | `231.2M` | `8.36M` |
| `ggml_linear_iq3_xxs_iq3_s_f16_wmma_swiglu_pair` | `5120 -> 17408 x2` | `191 / 0` | `~42.1` | **`39.162`** | **`91.0%`** | `203.9M` | `4.44M` |
| `ggml_linear_iq4_xs_q4_k_f16_wmma_swiglu_pair` | `5120 -> 17408 x2` | `192 / 0` | n/a | **`39.921`** | `89.3%` | `200.5M` | `4.66M` |
| `ggml_linear_iq2_xs_iq2_s_f16_wmma_swiglu_pair` | `5120 -> 17408 x2` | `191 / 0` | `41.67` | **`39.545`** | **`90.2%`** | `228.0M` | `7.03M` |
| `ggml_linear_iq4_xs_f16_af512_o16` | `5120 -> 10240` | `192 / 0` | `12.315` | **`11.958`** | `87.7%` | `63.5M` | `1.22M` |
| `ggml_linear_q4_k_f16_af512_o16` | `5120 -> 10240` | `192 / 0` | n/a | **`11.819`** | `88.7%` | `55.7M` | `1.24M` |
| `ggml_linear_iq3_s_f16_af512_o16` | `5120 -> 10240` | `192 / 0` | `12.063` | **`11.898`** | `88.1%` | `62.3M` | `1.13M` |
| `ggml_linear_iq4_xs_f16_af512_o16` | `5120 -> 6144` | `192 / 0` | `7.443` | **`7.187`** | `87.5%` | `38.1M` | `0.93M` |
| `ggml_linear_iq4_xs_f16_kres_persist` | `17408 -> 5120` | `192 / 0` | `20.667` | **`20.280`** | `87.9%` | `103.6M` | `4.88M` |
| `ggml_linear_iq3_s_f16_kres_persist` | `17408 -> 5120` | `188 / 0` | `20.966` | **`20.489`** | `87.0%` | `101.6M` | `3.53M` |
| `ggml_linear_iq3_xxs_f16_kres_persist` | `17408 -> 5120` | `192 / 0` | n/a | **`20.213`** | `88.2%` | `91.4M` | `3.45M` |
| `ggml_linear_iq4_xs_f16_kres_persist` | `6144 -> 5120` | `192 / 0` | `7.775` | **`7.472`** | `84.2%` | `38.5M` | `2.16M` |

#### Non-GEMM prefill kernels (`M = 2048`, total across 64 layers)

| kernel | calls | Wave 5D total `Mcyc` | Wave 6 total `Mcyc` | delta | VGPR / LDS |
|---|---:|---:|---:|---:|---|
| `qwen38_rmsnorm_f16_prefill` | 127 | `115.5` | **`98.6`** | **`-17.0 Mcyc (-14.7%)`** | `140 VGPR`, `28,736 B` |
| `qwen38_attention_spans_f16_io_matrix` (`FA2x32`) | 16 | `84.3` | **`76.5`** | **`-7.8 Mcyc (-9.3%)`** | `192 VGPR` (was `200`), `25,344 B` |
| `qwen38_gdn_conv_parallel_f16_spans` | 48 | `62.9` | **`53.8`** | **`-9.1 Mcyc (-14.5%)`** | `38 VGPR`, `0 B` |
| `qwen38_attention_query_prepare_f16_spans` | 16 | `26.0` | **`22.6`** | **`-3.4 Mcyc (-13.1%)`** | `62 VGPR`, `0 B` |
| `qwen38_gdn_chunk_f16_spans` (overlaps `attn_gate`) | 48 | `99.8` | `99.8` | unchanged | `236 VGPR`, `59,776 B` |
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

## Fail-closed verification scorecard (Wave 6, 2026-12-07)

| gate | result | key metrics |
|---|---|---|
| `gates/linear_check.py --sanitizer=all` | **42/42 PASS** | All 12 GGML formats (GEMV, WMMA, AF512, SwiGLU, 11 `kres_persist` tests) on `rdna://0`, `--sanitizer=all` |
| `gates/kv8_check.py --sanitizer=all` | **4/4 PASS** | Prefill `cos = 0.99997861` (`rel_l2 = 6.54e-3`), decode `cos = 0.99997866`, `--sanitizer=all` |
| `gates/npu_gemm_check.py` | **12/12 PASS** | Phase-1 `npu_proj` + Phase-2 `SwiGLU -> Down`, `cos = 0.99983-0.99997`, `DPM=auto` |
| `gates/npu_attn_check.py` | **PASS** | Single-chunk `cos = 0.999941`, 2-chunk additivity `cos = 0.999941`, e2e paged 16K GPU+NPU (`T = 387`, GPU ASAN) **`cos = 0.999989`** (`0.999956` on NPU heads `18..23`), `DPM=auto` |
| `gates/npu_pingpong_check.py` | **PASS** | 1000 + 100 post-5.5s-autosuspend iterations bit-exact (`276.6 us/iter`), negative fail-closed check, `DPM=auto` |
| `gates/parity_check.py --compare-npu --require-auto-dpm` | **5/5 PASS** | `math_short`, `code_py`, `needle_2k`, `long_10k` (`11,764` tok hitting NPU FA) all `exact=True` (79/79 chars); `long_2k` `jacc=0.52`, `DPM=auto` |
| `gates/parity_check.py --require-auto-dpm` (vs frozen `yah_server`) | **3/3 PASS** | `math_short` and `code_py` exact `1.00`, `long_2k` 47-char common prefix, `DPM=auto` |
| `gates/npu_stress_check.py --preset chat-npu --runs 50` | **50/50 PASS** | 50 hybrid runs incl. 5.5s NPU autosuspend (`94.7 s`), `DPM=auto`, 0 new GPU/NPU dmesg faults |
| `gates/serve_api_check.py --preset chat-npu` | **8/8 PASS** | `/health`, `/v1/models`, `/v1/status`, `--ui`, `/v1/chat/completions`, `/v1/responses` (sync+SSE+reasoning), prefix cache (`cached_tokens=558`), tool calling, `DPM=auto` |

## Experiments tried and discarded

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
