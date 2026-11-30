# Results

Matched end-to-end benchmarks, kernel microbenchmarks, fail-closed accuracy gate results, and discarded experiments for `Qwen3.8-27B-UD-IQ4_XS` on AMD Strix Halo (`gfx1151` + 8-column `xdna2`).

## End-to-end matched 2K-128K prefill and decode (`6d750a79`, 2026-11-30)

All runs executed on the same box (`AMD Ryzen AI MAX+ 395`, `32 GB LPDDR5X-8000`) under identical conditions: AC power, `powercfg.py limits` (STAPM/fast/slow/APU/tctl `[158, 160, 130, 130, 95]`, fans on **auto**, GPU DPM **auto**, NPU turbo), unique uncached prefixes (`cached=0`), cooled starts (`k10 = 60 C`), greedy decoding (`temperature = 0`, `enable_thinking = false`), `powercfg.py stock` restored afterward.

Candidate (`6d750a79`) combines:
- 2048-token prefill chunks with fragment-major atiled F16 activations, `bpre` prefetch, LDS IQ3 grids, 192-VGPR SwiGLU, and block-16 GDN convolution (`59d7f5c2`);
- Single-dispatch `M = 2048` 32-core AIE2P NPU GEMM overlap (strict 50/50 FFN `8704 / 8704` + Phase-1 `qkv_hi` / `attn_gate` / `attn_q_hi` + fused `unpack_down_rmsnorm_f16_2048`, `ebf79fc3`);
- Single-dispatch 32-core AIE2P NPU FlashAttention split (`kv_head = 3` on NPU over `[32, k_npu_end)` in 8K ping-pong chunks overlapped with `kv_head = 0..2` on GPU + fused log-domain tail merge, `6d750a79`).

| workload | `loom-serve` GPU-only (`target-only-128k`) | `loom-serve` Stage 5B (`0e3fd44d`) | `loom-serve` GPU+NPU (`6d750a79`) | vs GPU-only | vs Stage 5B | `6d750a79` telemetry |
|---|---:|---:|---:|---:|---:|---|
| 2K prefill (`1,952` tok) | `616.9 tok/s` (`3.16 s`) | `796.6 tok/s` (`2.52 s`) | **`982.1 tok/s`** (`1.99 s`) | **1.59x (+59.2%)** | **+23.3%** | `DPM=auto k10=90.4C gpu=90C 91.2W 2047 MHz` |
| 8K prefill (`7,792` tok) | `580.6 tok/s` (`13.42 s`) | `742.5 tok/s` (`10.77 s`) | **`900.8 tok/s`** (`8.65 s`) | **1.55x (+55.1%)** | **+21.3%** | `DPM=auto k10=95.6C gpu=89C 88.2W 2046 MHz` |
| 32K prefill (`31,213` tok) | `317.6 tok/s` (`98.27 s`) | `475.9 tok/s` (`64.19 s`) | **`631.0 tok/s`** (`49.47 s`) | **1.99x (+98.7%)** | **+32.6%** | `DPM=auto k10=95.8C gpu=92C 70.0W 1743 MHz` |
| 64K prefill (`62,413` tok) | `298.8 tok/s` (`208.89 s`) | `227.2 tok/s` (`277.93 s`) | **`438.6 tok/s`** (`142.31 s`) | **1.47x (+46.8%)** | **1.93x (+93.0%)** | `DPM=auto k10=95.8C gpu=92C 55.0W 1236 MHz` |
| 128K prefill (`121,894` tok) | `219.5 tok/s` (`555.39 s`) | n/a | **`243.9 tok/s`** (`499.80 s`) | **1.11x (+11.1%)** | works cleanly | `DPM=auto k10=96.1C gpu=93C 60.0W 713 MHz` |
| Decode (`128` tok, MTP `d=3`) | n/a | `24.9 tok/s` | **`24.45 tok/s`** (`chat-npu`) | n/a | parity | `DPM=auto k10=95.1C gpu=88C 74.0W 1359 MHz` |

Note on 64K-128K thermals: under auto fans (`tctl = 95 C`), sustained multi-minute runs thermally throttle GPU SCLK (`2047 -> 1743 -> 1236 -> 713 MHz` on hybrid, `2040 -> 1860 -> 1185 -> 1119 MHz` on GPU-only). Even under identical auto-fan thermal ceilings, hybrid GPU+NPU reaches `1.55x-1.99x` over GPU-only across `2K-32K` and `1.47x` at `64K`, while completing a full `121,894`-token prompt cleanly (`out='OK'`, `DPM=auto`, 0 GPU/NPU faults).

### Comparison vs frozen `yah_server --npu` (`origin/main` `4c4c1303`, 93 HRX patches)

| workload | frozen `yah_server --npu` | `loom-serve` (`6d750a79`, 1 patch) | speedup |
|---|---:|---:|---:|
| 2K prefill (`~2000` tok) | `656.4 tok/s` (`2.94 s`) | **`982.1 tok/s`** (`1.99 s`) | **1.50x (+49.6%)** |
| 8K prefill (`~8000` tok) | `605.4 tok/s` (`12.73 s`) | **`900.8 tok/s`** (`8.65 s`) | **1.49x (+48.8%)** |
| 32K prefill (`~31K` tok) | HTTP 500 at `--ctx 32768` | **`631.0 tok/s`** (`49.47 s`) | works cleanly |
| 64K / 128K prefill | unsupported | **`438.6` / `243.9 tok/s`** | works cleanly |
| Decode (`128` tok, MTP `d=3`) | `15.0 tok/s` (`8.54 s`) | **`24.45 tok/s`** | **1.63x (+63.0%)** |

### Progression across `loom-serve` stages (`2K`, `8K`, `32K`, `64K` prefill)

| stage | commit | 2K | 8K | 32K | 64K | key change |
|---|---|---:|---:|---:|---:|---|
| Stage 5A (1x16 KV8 FA + Phase-1 NPU) | `fa037c5e` | n/a | `514.9` | `291.9` | n/a | 32-core NPU Phase-1 + Phase-2 50/50 FFN (`B = 1024`) |
| Stage 5B (wide `fa2x32` KV8 FA) | `0e3fd44d` | `796.6` | `742.5` | `475.9` | `227.2` | 1-way `V^T_lds`, 8-reg `O`, FA4 rescale skip |
| Stage 6 (M=2048 + NPU FA split) | `6d750a79` | **`982.1`** | **`900.8`** | **`631.0`** | **`438.6`** | `B = 2048` single-dispatch NPU GEMM + NPU FlashAttention split + GPU kernel tuning |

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

## Fail-closed verification scorecard (`6d750a79`, 2026-11-30)

| gate | result | key metrics |
|---|---|---|
| `gates/linear_check.py --sanitizer=all` | **31/31 PASS** | All 12 GGML formats (GEMV, WMMA, AF512, SwiGLU) on `rdna://0`, `--sanitizer=all` |
| `gates/kv8_check.py --sanitizer=all` | **4/4 PASS** | Prefill `cos = 0.99997861` (`rel_l2 = 6.54e-3`), decode `cos = 0.99997866`, `--sanitizer=all` |
| `gates/npu_gemm_check.py` | **12/12 PASS** | Phase-1 `npu_proj` + Phase-2 `SwiGLU -> Down`, `cos = 0.99983-0.99997`, `DPM=auto` |
| `gates/npu_attn_check.py` | **PASS** | Single-chunk `cos = 0.999941`, 2-chunk additivity `cos = 0.999941`, e2e paged 16K GPU+NPU (`T = 387`, GPU ASAN) **`cos = 0.999989`** (`0.999956` on NPU heads `18..23`), `DPM=auto` |
| `gates/npu_pingpong_check.py` | **PASS** | 1000 + 100 post-5.5s-autosuspend iterations bit-exact (`238.6 us/iter`), negative fail-closed check, `DPM=auto` |
| `gates/parity_check.py --compare-npu --require-auto-dpm` | **5/5 PASS** | `math_short`, `code_py`, `needle_2k`, `long_10k` (`11,764` tok hitting NPU FA) all `exact=True` (79/79 chars); `long_2k` `jacc=0.52`, `DPM=auto` |
| `gates/npu_stress_check.py --preset chat-npu --runs 50` | **50/50 PASS** | 50 hybrid runs incl. 5.5s NPU autosuspend (`91.0 s`), `DPM=auto`, 0 new dmesg errors |
| `gates/serve_api_check.py --preset chat-npu` | **8/8 PASS** | `/health`, `/v1/models`, `/v1/status`, `--ui`, `/v1/chat/completions`, `/v1/responses` (sync+SSE+reasoning), prefix cache (`cached_tokens=558`), tool calling, `DPM=auto` |

## Experiments tried and discarded

- **Role-split `R2P` FlashAttention (4 QK waves + 4 PV waves):** 4 PV waves must hold `128` F32 `O` accumulators per thread (`256` VGPRs, `240 B` scratch spills -> 1 WG/WGP), losing to 8-wave symmetric `fa2x32` (`192` VGPRs, `0` spills, 2 WGs/WGP).
- **Software-pipelined KV8 global loads across QK/PV WMMAs in `fa2x32`:** pushed register pressure from `192` -> `193-195` VGPRs across the `gfx1151` 192-VGPR occupancy cliff, regressing standalone 16K latency by `+1.1 to +3.5 ms`.
- **Unaligned `V^T_lds` strides (`130` / `132` F16):** broke 16-byte `ds_load_b128` PV reads (`29.0-34.6 ms` vs `19.2 ms` with `136` F16).
- **128-key grouped `PV` in NPU FlashAttention:** running 4 `K` steps then 4 `V` steps stalled K/V DMA overlap (`1.41 us/step` vs `1.31 us/step` for 32-key interleaved K/V ping-pong).
- **`n_keys = 16384` single-dispatch NPU FlashAttention:** periodic Shim DMA (`period = 1024`) exceeded the AIE2P Shim BD bank limit (`XDNA/051`); `n_keys = 8192` (`period = 512`) compiles cleanly in pure upstream Loom 0.3 at `8.064 ms` per dispatch.
- **`C_MAX = 250.0` Cauchy-Schwarz shift in NPU FlashAttention:** overflowed FP32 `l_acc`/`O` (`2^120 * 2^17 > 2^128`); lowered to `C_MAX = 232.0` (`max P = 2^104`, sum over 128K keys `<= 2^121 < 2^128`, zero FP32 overflow up to 128K context).
- **Persistent host RAM pre-decoded NPU weights:** dropped in favor of transient on-the-fly GPU BFP16EBS8 decode-ahead, keeping persistent host weight copies at `0 bytes`.
