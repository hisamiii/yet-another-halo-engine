# Results

Matched end-to-end benchmarks, kernel microbenchmarks, accuracy gate results, and dead-end experiments for `Qwen3.8-27B-UD-IQ4_XS` on AMD Strix Halo (`gfx1151` + 8-column `xdna2`).

## End-to-end matched A/B: `loom-serve` vs frozen `yah_server --npu` (2026-11-29)

Both servers ran on the same box (`AMD Ryzen AI MAX+ 395`, `32 GB LPDDR5X-8000`) under identical conditions: AC power, `powercfg.py limits` (STAPM/fast/slow/APU/tctl `[160, 160, 130, 130, 95]`, fans on **auto**, GPU DPM **auto**, NPU turbo), cool start (`k10 = 50-51 C`, `gpu = 48-49 C`), greedy decoding (`temperature = 0`, `enable_thinking = false`), `powercfg.py stock` restored after each run. Baseline is frozen `origin/main` (`4c4c1303`) `yah_server --npu --ctx 16384` (93 custom HRX patches + persistent host RAM pre-decoded weights); candidate is `loom-serve 0.3.0` (`0e3fd44d`, 1 multi-device patch, 0 persistent host RAM weight copies, `chat-npu` for `1K-31K`/decode, `target-only-128k-npu` for `64K`).

| workload | frozen `yah_server --npu` | `loom-serve` (`chat-npu` / `128k-npu`) | speedup | `loom-serve` telemetry |
|---|---:|---:|---:|---|
| 1K prefill (`~1000` tok) | `610.4 tok/s` (`1.60 s`, `2118 MHz`, `82.5 W`) | `733.0 tok/s` (`1.38 s`) | **+20.1% (1.20x)** | `DPM=auto k10=94.1C gpu=88C 98.1W 2304 MHz` |
| 2K prefill (`~2000` tok) | `656.4 tok/s` (`2.94 s`, `2110 MHz`, `79.2 W`) | `796.6 tok/s` (`2.52 s`) | **+21.4% (1.21x)** | `DPM=auto k10=95.1C gpu=85C 97.8W 2119 MHz` |
| 8K prefill (`~8000` tok) | `605.4 tok/s` (`12.73 s`, `1795 MHz`, `73.1 W`) | `742.5 tok/s` (`10.77 s`) | **+22.6% (1.23x)** | `DPM=auto k10=95.6C gpu=91C 79.0W 1717 MHz` |
| 31K prefill (`30,544` tok) | HTTP 500 at `--ctx 32768` (fails to start at `34000`) | `475.9 tok/s` (`64.19 s`, `out='OK'`) | works cleanly | `DPM=auto k10=95.6C gpu=94C 57.3W 1129 MHz` |
| 64K prefill (`63,136` tok) | unsupported | `227.2 tok/s` (`277.93 s`, `out='OK'`) | works cleanly | `DPM=auto k10=95.9C gpu=91C 52.4W 1019 MHz` |
| Decode (`128` tok, MTP `d=3`) | `15.0 tok/s` (`8.54 s`, `2127 MHz`, `72.6 W`) | `24.9 tok/s` (`5.14 s`) | **+66.0% (1.66x)** | `DPM=auto k10=95.4C gpu=89C 59.7W 1220 MHz` |

### Progression across `loom-serve` stages (`31K` and `8K` prefill, 2026-11-29)

| stage | commit | 8K prefill | 31K prefill (`~30K` tok) | key change |
|---|---|---:|---:|---|
| Stage 5A (1x16 KV8 FA + Phase-1 NPU overlap) | `fa037c5e` | `514.9 tok/s` (`15.19 s`) | `291.9 tok/s` (`102.86 s`, `1523 MHz`) | 32-core NPU Phase-1 (`attn_gate`, `attn_q_hi`) + Phase-2 50/50 FFN |
| Stage 5B v1 (`fa2x32`, `256x24` `V^T` LDS) | intermediate | `585.4 tok/s` (`13.36 s`) | `342.8 tok/s` (`87.59 s`, `1184 MHz`) | Wide GQA `2x32` KV8 FlashAttention, zero Q/softmax LDS |
| Stage 5B final (`fa2x32`, 1-way `V^T` + FA4 skip) | `0e3fd44d` | `742.5 tok/s` (`10.77 s`) | `475.9 tok/s` (`64.19 s`, `1129 MHz`) | 1-way conflict-free `V^T_lds` (`2x16x136`), 8-reg `O`, FA4 conditional rescale skip |

## Standalone FlashAttention microbenchmark (`M = 1024`, `ctx = 16384`, `pos0 = 15360`, 2026-11-29)

Measured via `loom-benchmark --measure=dispatch_complete --batch-size=1` on `rdna://0` (`399.4 GFLOP` full causal rectangle across 24 query heads x 256 head dim):

| variant | VGPRs | spills | LDS (B) | p50 (ms) | min (ms) | notes |
|---|---:|---:|---:|---:|---:|---|
| `fa2x32` `2x256x8` (`stride=128`) | 192 | 0 | 24832 | 46.11 | 43.32 | 32-way LDS bank conflict on `V^T` transpose writes |
| `fa2x32` `256x24` (Stage 5B v1) | 191 | 0 | 28928 | 31.55 | 27.35 | 16-way LDS bank conflict on `V^T` transpose writes |
| `fa2x32` `2x16x136`, 4-way write | 192 | 0 | 25344 | 19.79 | 19.42 | 16-byte aligned `ds_load_b128` PV reads, 4-way write |
| `fa2x32` `2x16x136`, 1-way write (`zc`) | 191 | 0 | 25344 | 19.52 | 17.66 | 128 B coalesced KV8 loads + 32-distinct-bank `V^T` writes |
| `fa2x32` `2x16x136` + FA4 rescale skip | **192** | **0** | **25344** | **19.21** | **17.96** | **Production (`0e3fd44d`); `22.2 TFLOPS` at `1.53 GHz` (~71% WMMA peak)** |

## Fail-closed verification scorecard (`0e3fd44d`, 2026-11-29)

| gate | result | key metrics |
|---|---|---|
| `gates/linear_check.py` | **31/31 PASS** | All 12 GGML formats (GEMV, WMMA, AF512, SwiGLU) on `rdna://0`, `--sanitizer=all` |
| `gates/kv8_check.py` | **4/4 PASS** | Prefill `cos = 0.99997861` (`rel_l2 = 6.54e-3`), decode `cos = 0.99997866`, `--sanitizer=all` |
| `gates/npu_gemm_check.py` | **12/12 PASS** | Phase-1 `npu_proj` + Phase-2 `SwiGLU -> Down`, `cos = 0.99983-0.99997`, `DPM=auto`, 0 new dmesg errors |
| `gates/npu_pingpong_check.py` | **PASS** | 1000 + 100 post-5.5s-autosuspend iterations bit-exact (`233.6 us/iter`), `DPM=auto`, 0 new dmesg errors |
| `gates/parity_check.py --compare-npu --require-auto-dpm` | **5/5 PASS** | `math_short`, `code_py`, `needle_2k`, `long_10k` (`11,764` tok) all `exact=True`; `long_2k` `jacc=0.52`, `DPM=auto` |
| `gates/npu_stress_check.py --preset chat-npu --runs 50` | **50/50 PASS** | 50 hybrid runs incl. 5.5s NPU autosuspend (`83.0 s`), `DPM=auto`, 0 new dmesg errors |
| `gates/serve_api_check.py --preset chat-npu` | **8/8 PASS** | `/health`, `/v1/models`, `/v1/status`, `--ui`, `/v1/chat/completions`, `/v1/responses` (sync+SSE+reasoning), prefix cache (`cached_tokens=558`), tool calling, `DPM=auto` |

## Experiments tried and discarded

- **Role-split `R2P` FlashAttention (4 QK waves + 4 PV waves):** 4 PV waves must hold `128` F32 `O` accumulators per thread (`256` VGPRs, `240 B` scratch spills -> 1 WG/WGP), losing decisively to 8-wave symmetric `fa2x32` (`64` VGPRs `Q` + `64` VGPRs `O` = `192` VGPRs, `0` spills, 2 WGs/WGP).
- **Software-pipelined KV8 global loads across QK/PV WMMAs in `fa2x32`:** even carrying raw `vector<16xi8> + f16` (5 VGPRs) pushed register pressure from `192` -> `193-195` VGPRs across the `gfx1151` 192-VGPR occupancy cliff (2 WGs/WGP -> 1 WG/WGP), regressing standalone 16K latency by `+1.1 to +3.5 ms`; 2 WGs/WGP hardware wave switching already hides KV8 load latency.
- **Unaligned `V^T_lds` strides (`130` F16 = 4 B aligned, `132` F16 = 8 B aligned):** despite reducing write conflicts vs `128`, lowering PV loads from `ds_load_b128` to `4x ds_load_b32` (`34.59 ms`) or `2x ds_load_b64` (`29.00 ms`) lost heavily to `136` F16 (`ds_load_b128`, `19.21 ms`).
- **Dynamic `vector.extract` on `dq` inside `fa2x32`:** spiked VGPRs from `191` to `228` (halving occupancy); replaced by static per-index extraction.
- **Persistent host RAM pre-decoded NPU weights:** dropped in favor of transient on-the-fly GPU BFP16EBS8 decode-ahead (`s_wp1 = 33.75 MiB`), avoiding multi-GB host RAM copies and KFD/compaction queue evictions.
