# Architecture

`yet-another-halo-engine` serves `Qwen3.8-27B-UD-IQ4_XS` on AMD Strix Halo (`gfx1151` RDNA 3.5 GPU + 8-column `xdna2` AIE2P NPU) using `loom-serve 0.3.0` (`ROCm/hrx-system` v0.3.0) with three minimal patches (`hrx/patches/0001-loom-multi-device-stage-execution.patch` for cross-device peer stages, `hrx/patches/0002-loom-amdgpu-wmma-bank-allocation.patch` for RDNA3 `f16` WMMA VGPR bank-conflict-free register allocation, and `hrx/patches/0003-loom-amdgpu-prefill-codegen-opts.patch` for SGPR constant tables, `v_bfi_b32`/`v_pack_b32_f16`/untied `v_fma_mixlo_f16` codegen, `.acc_zero` WMMA bank separation, and `completion_spin_ns=50000`). There is no custom C++ inference loop: `model/model.json` defines the model program, `loom-serve` compiles and executes the Loom IR graph across GPU and NPU queues, and `serve/yah_serve.py` provides the OpenAI-compatible HTTP gateway (`/v1/chat/completions`, `/v1/responses`, `--ui`).

This page describes the model geometry, quantization formats, hybrid GPU+NPU `B = 2048` prefill pipeline (both GEMM split and NPU FlashAttention split), wide KV8 FlashAttention, chunkwise GDN, decode path, and memory model. Measured benchmarks are in [results.md](results.md) and hardware limits in [hardware.md](hardware.md).

## The model

Qwen3.8-27B is a 64-layer hybrid transformer: every 4th layer is full softmax GQA attention (16 layers) and the remaining 48 layers are Gated DeltaNet (linear recurrence). Unsloth's `UD-IQ4_XS` GGUF also includes `blk.64.nextn.*`, which `loom-serve` runs natively for checkpoint MTP speculative decoding (`draft_depth = 3`).

| item | value |
|---|---|
| layers | 64 main layers (48 GDN + 16 full attention) + 1 MTP layer (`blk.64.nextn.*`) |
| full-attention layers | 16: layers 3, 7, 11, ..., 63 (`(l + 1) % 4 == 0`) |
| Gated DeltaNet layers | 48 |
| hidden size | 5120 (residual stream in F32) |
| FFN | SwiGLU, intermediate size 17408 (per-kind rebalanced split: GDN `I_gpu = 8192, I_npu = 9216`; ATTN `I_gpu = 7168, I_npu = 10240`) |
| attention | 24 query heads, 4 KV heads (GQA 6), head dim 256, RoPE on 64 dims, per-head QK RMSNorm, sigmoid output gate |
| attention q projection | 12288 rows (interleaved 256 q + 256 gate per head; split 3072 GPU / 9216 NPU [6h / 18h] on `do_half_post` prefill, 6144 / 6144 fallback on whole-chunk / `<= 1024` / NPU FA) |
| attention FlashAttention | 3-GPU / 1-NPU KV-head split (`kv_head = 0..2` on GPU, `kv_head = 3` on NPU) when single-span `start_pos >= 8224` |
| DeltaNet | 16 key heads, 48 value heads, head dim 128, state `128 x 128` per value head, causal conv width 4 over 10240 channels (`qkv` split 5120 GPU / 5120 NPU, fused BF16-hi conv1d), z gate 6144 (NPU), alpha/beta 48 |
| vocab | 248320 |
| GGUF weights | 12 native GGML formats: `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` |
| KV cache | KV8 symmetric int8 per-32-element block + F16 scale (`1088 B/token/plane`: 1024 B int8 + 64 B F16 scales across 4 KV heads), paged or contiguous up to 128K context |

## Multi-device execution model

`model/devices-npu.json` registers two devices: `gpu` (`rdna://0`, pool `gpu_fast`) and `npu` (`xdna://0?columns=8`, pool `npu_shared`). Cross-device transfers and synchronization use the single patch `hrx/patches/0001-loom-multi-device-stage-execution.patch`, which lets a Loom program bind peer device stages and pass shared DMA-BUF buffers between RDNA GPU and XDNA NPU command buffers using asynchronous HAL fences without persistent host copies or CPU waits.

All GPU and NPU staging buffers are transient workspace allocations owned by the runtime:

- `s_io` (`391.3 MiB`) + `s_gdn_tmp` (`41.0 MiB`): unified transient workspaces holding `npu_a` (`BFP16EBS8`), non-overlapping NPU output regions (`Down` C at `267.6M`, `Proj` C at `309.6M`, `QKV` C at `376.7M` in `BF16` enabling `pre_lo -> q0` inter-layer overlap), atiled `norm_f16`, `swiglu_g` / `out_x` (`F16`), Phase-1 activations (`p1_a/b/c`), GDN `qkv/alpha/beta/qk_inv`, and (during Attention Phase 1c) the `attn_acc` (`o_acc`, `l_acc`, `c_row`, `ctrl`) accumulator region. Zero per-layer dynamic `buffer.alloca` on GDN and F16 Attention paths.
- `s_wgu0/1`, `s_wdn0/1`, `s_wp1`, `s_wqkv`: ping-pong transient on-the-fly BFP16EBS8 weight staging buffers decoded from native GGML tensors during GPU Phase 1b/1c/2 overlap.
- `s_attn_qc`, `s_attn_kv0/1`, `s_attn_o0/1` (`40.6 MiB` total): transient NPU FlashAttention ping-pong I/O buffers reused across all 16 attention layers.
- Persistent host RAM pre-decoded weight copies: **0 bytes**.

## Prefill pipeline (`B = 2048` single-dispatch GPU+NPU overlap)

Prefill processes up to `2048` tokens per epoch (`qwen38.npu.ffn_enabled = 1`, active for non-mixed epochs with `tokens >= 256`; narrower tails run GPU-only with zero NPU overhead). Every layer runs two overlapped GPU+NPU phases with zero CPU waits:

### Phase 1: Attention / GDN projections + sequence mixers

1. **Phase 1a (GPU):** On layer 0 runs fused `gpu_rmsnorm_pack_a_f16_tk512_2048` (`SA2 TK=512` A layout); on layers `1..63` runs split fused `pre_a_lo` (`0..512`, exporting `%g_pre_lo` so next-layer NPU `p1_q0` starts immediately with zero wait on `pre_a_hi`) followed by `pre_a_hi` (`512..2048`), unfolding previous layer's single-dispatch NPU FFN `C_down` directly into `residual`, computing fragment-major atiled F16 `attn_norm`, and packing `npu_a` in `TK=512` `BFP16EBS8` in one pass using existing LDS with 0 extra LDS bytes.
2. **Phase 1b (Concurrent GPU + 32-core `SA2 TK=512 tn=32` NPU with Stage P1-D2 overlap):**
   - **GDN layers (48):** NPU runs single-dispatch `M = 2048` `SA2 TK=512` `@npu_proj_2048_5120` (`qkv_hi[5120..10240)`) followed by split `attn_gate` `z` (`@npu_proj_512_6144_q0` then `@npu_proj_1536_6144_hi`), concurrently with GPU `qkv_lo[0..5120)`, fused `alpha+beta` (`@ggml_linear_q8_0_ab48_f16_wmma`), and on-the-fly BFP16 packing of `W_gu(9216)` in `gdn_p1a`. As soon as `qkv_hi` finishes, GPU joins it (concurrent with NPU `z_q0`) and runs fused BF16-hi in-place backward causal conv1d (`@qwen38_gdn_conv_inplace_bf16hi_f16_spans`, reading `SA2 tn=32` BF16 `%c_qkv` directly via `4 KB` LDS and eliminating standalone `gpu_unpack_c_bf16_f16_strided_2048` across all 48 layers) and 3-WG/WGP state-stationary chunkwise WY-transform GDN (`model/gen_gdn_chunk.py`, `C = 32`, `DNO16` F16 output).
   - **Attention layers (15 non-final layers on `do_half_post`):** NPU runs split `SA2 TK=512` `attn_q[3072..12288)` (`@npu_proj_512_9216_q0` off `%pf_pre_lo`, then `@npu_proj_1536_9216_hi` off `%pf_pre_a`), concurrently with GPU `attn_q[0..3072)` (6 heads), `attn_k`, `attn_v`, `W_dn(10240)` packing in `attn_pre_mid_q0`, Wave32-per-head zero-LDS `q_prep_6h` (`@qwen38_attention_query_prepare_6h_f16_spans`), and KV8 `kv_prep`. Whole-chunk / `<= 1024` / NPU FA paths retain `6144 / 6144` (`@npu_proj_2048_6144`).
   - **Layer 63 full Q+FA trim (`draft_depth = 0`):** L62 skips L63 weight packs (`@qwen38_npu_layer_mid_last`); L63 skips NPU `p1`, 2,047 Q rows, and 63/64 FlashAttention blocks, running `@qwen38_npu_l63_trim_kv` (full K+V+`kv_prepare` alongside 1-row `ud_proj_attn_q_decode[63, 1]`) followed by `@qwen38_npu_last_layer_trim_finish` (`@qwen38_attention_query_prepare_sel_f32_to_f16` + 1-block `@qwen38_attention_spans_f16_io_matrix_sel` + 1-row O+FFN+head).
3. **Phase 1c (`512 + 512 + 1024` overlap with NPU Phase 1b-hi and Phase 2):**
   - **GDN (`tokens > 1024`, single span):** `post_q0 [0..512)` runs direct-BF16 `qwen38_gdn_norm_gate_bf16z_f16_prefill`, in-place persistent residual-add `ssm_out`, and fused `gpu_rmsnorm_pack_a_f16_qtr` 100% overlapped with NPU `@npu_proj_1536_6144_hi`, immediately launching NPU `@npu_ffn_swiglu_512_q0`; then `post_q1 [512..1024)` packs `W_down(9216)` concurrent with `ssm_out` before launching `@npu_ffn_swiglu_512_q1`, and `post_hi [1024..2048)` launches `@npu_ffn_swiglu_1024_hi`.
   - **Attention (short context `start_pos < 8224`, `do_half_post`):** `attn_post_q0 [0..512)` runs direct-BF16 `@qwen38_attention_query_prepare_hi18_bf16_f16_spans`, `qwen38_attention_spans_f16_io_matrix_half`, in-place `attn_output`, and `gpu_rmsnorm_pack_a_f16_qtr` 100% overlapped with NPU `@npu_proj_1536_9216_hi`, then launches `@npu_ffn_swiglu_attn_512_q0` -> `attn_post_q1` (packing `W_gate` for next GDN) -> `@npu_ffn_swiglu_attn_512_q1` -> `attn_post_hi` -> `@npu_ffn_swiglu_attn_1024_hi`.
   - **Attention (long context, single-span `start_pos >= 8224`):** runs the overlapped **3-GPU / 1-NPU KV-head FlashAttention split** described below.

### Phase 2: Per-kind rebalanced SwiGLU FFN (`GDN 8192/9216`, `ATTN 7168/10240`)

1. **NPU (`model/gen_npu_ffn.py`, 32 AIE2P cores, `SA2`):** runs 3-chunk direct-egress `TK=256` `SwiGLU` (`@npu_ffn_swiglu_{512_q0,512_q1,1024_hi}` on GDN `I_npu=9216`; `@npu_ffn_swiglu_attn_{512_q0,512_q1,1024_hi}` on ATTN `I_npu=10240`) emitting `H` directly in the `TK=512` layout (`h_tk512=True`, zero GPU repacking, zero extra `W_gu` DRAM reads across the `512 + 512 + 1024` split), followed by single-dispatch `SA2 TK=512 tn=32` ERT-egress `@npu_ffn_down_2048` / `@npu_ffn_down_attn_2048` (`426` total NPU dispatches across 63 layers). All `SA2 TK=512 tn=32` `Proj` and `Down` kernels use `ZACC-2ROW-INL` + per-strip `ns_sync` (0 Strix Halo `MC28` Data Fabric faults under concurrent GPU WMMA) feeding 32 `DISTRIBUTION` `Core -> MemTile` strands drained asynchronously by a single unrolled ERT `CONFIGURATION` egress strand.
2. **GPU (concurrent):** runs 192-VGPR fused `af512_sw` SwiGLU (`8192` on GDN, `7168` on ATTN) concurrently with next-layer BFP16 weight packs (`W_p1 + W_qkv_hi` for next GDN, `W_up + W_p1 + W_qkv_hi` for `ATTN -> GDN0`, or `W_gu + W_p1` for `GDN2 -> ATTN`), followed by clean in-place persistent `kres_persist` `ffn_down` (`%residual == %y`) with zero `pack_w` DRAM contention against NPU `ffn_down`.

## 3-GPU / 1-NPU FlashAttention split (`model/gen_npu_attn.py`, `model/gen_gpu_attn_npu.py`)

When `span_count == 1` and `start_pos >= 8224`, the 4 KV heads split 3:1 across GPU and NPU (`n_chunks = floor((start_pos - 32) / 8192)`, `k_npu_end = 32 + 8192 * n_chunks`):

- **NPU kernel (`@npu_attn_kv1_8k`, pure upstream Loom 0.3, zero `LOOM_EXP_*`):** 32 AIE2P cores (16 N/S core pairs, 4 Shim/MemTile 16-way hardware circuit-multicast streams) process all `12,288` query rows (`m_batches = 24` = 6 Q heads of `kv_head = 3` x 2048 tokens) over `8,192` keys in **one single XDNA dispatch (`8.064 ms`)**. Core S2MM #0 streams interleaved `K[j]` (slot 0) and `V[j]` (slot 1) periodically across `m_batches = 24` while S2MM #1 streams `Q` + Cauchy-Schwarz shift `C_pack`.
- **One-pass Cauchy-Schwarz softmax (zero max pass, zero chunk rescale):** GPU computes global `k_max = max_{k in [32, k_npu_end)} ||K_k||_2` and per-row `C_i = 232.0 - 0.5 - (||q_i||_2 * k_max + 1.0)`, keeping `U = Q K^T + C_i <= 231.5` (`P <= 2^103.5`, summing up to 128K keys stays `<= 2^121 < 2^128` FP32 max). Chunk outputs `(O_c, l_c)` add linearly across chunks in `attn_acc`.
- **Overlapped ping-pong loop (`epoch_dispatch.loom`):**
  1. `split_prep`: unpacks `qg_hi`, runs `q_prep_hi`, computes `k_max`, encodes `qc_buf` + `c_row` and chunk `0` into `kv_buf[0]`.
  2. For `chunk = 0 .. n_chunks - 1`: NPU executes `@npu_attn_kv1_8k(qc_buf, kv_buf[chunk%2], o_npu[chunk%2])` (`8.06 ms`) while GPU concurrently accumulates `o_npu[(chunk-1)%2]`, encodes `kv_buf[(chunk+1)%2]`, and computes slice `chunk` of the 3 GPU KV heads (`head_pairs 0..8`, preserving 3x L2 reuse per KV head).
  3. `split_post`: joins final NPU chunk, accumulates `o_npu`, runs `qwen38_attention_spans_f16_tail_merge` for `kv_head = 3` over `[0, 32) U [k_npu_end, context_count)` with overflow/underflow-free log-domain merge against `(o_acc, l_acc, c_row)` + sigmoid gate, then runs `attn_output` + `post_norm` + `pack_a_2048`.

## Wide GQA `2x32` KV8 FlashAttention (`model/gen_attn_fa.py`)

Full-attention prefill runs `qwen38_attention_spans_f16_matrix` (and its split/tail-merge counterparts generated by `model/gen_attn_fa.py`):

- **Tile geometry:** 256-thread (8 Wave32) workgroups compute `2` GQA query heads x `32` query tokens (`4x` less KV8 bandwidth than `1x16`). Grid `(head_pair, q_block [LPT reverse], span)` keeps the 3 pairs of each KV head adjacent in MALL L2.
- **Zero Q LDS & `<= 192` VGPRs:** each wave holds its `16 x 128` pre-scaled (`0.0625 * log2(e)`) F16 Q tile in 8 `vector<16xf16>` registers and carries `O` in 8 independent `vector<8xf32>` registers with `scf.schedule.fence` after PV `vector.mma` (`192` VGPRs, `0` spills -> 2 WGs/WGP).
- **1-way bank-conflict-free `V^T` LDS (`25,344 B`):** `K_lds` (`16 x 264` F16), `V^T_lds` (`2 x 16 x 136` F16, 1-way writes + 16-byte `ds_load_b128` PV reads), `S_exch` (`4 x 2 x 32 x 8` F32), in-register XOR-16 softmax, and FA4 wave-uniform conditional `O` rescale skip.

## GPU GGML linear kernels (`model/gen_ud_dispatch.py`)

All 12 GGML formats in `UD-IQ4_XS` have native GPU kernels with zero host dequantization:

- **Prefill (`AF512` / `kres_persist`):** `ud_f16_wmma.loom` + `wide1024/kernel/linear_*` consume fragment-major atiled F16 activations (produced by reverse-WG `batch_p = 2` 16B-store `qwen38_rmsnorm_f16_prefill`) with pre-decoded F16 LDS grid/sign tables (`g3s_f16` 4 KiB + `sgt_s_f16` 4 KiB; `g3x_f16` 2 KiB + `sgt_x_f16` 2 KiB) and SGPR wave-uniform `%wave_k >= 8` weight-buffer branching in `swiglu_pair` (`179-187 VGPR`, `0` spills, `bc = 0.000` across all 17 pairs), `sgt1 + gaddr` byte-addressed LDS sign/grid tables (`IQ3_S`/`IQ3_XXS`) in `af512` and `kres_persist`, packed `vector<4xi32>` `IQ4_XS` loads with bit-exact `u8 + 128` biased codebook decode (`ud_store_u8x16_bias128_scaled_lds`), `v_fma_mix_f16` direct-LDS-store decoders (`Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`), Snake WMMA inner-loop scheduling, `wlate + bpre2` pipelining on `IQ4_XS`/`IQ3_S`/`IQ3_XXS` in `af512` and branchless `bpre2` (`GenB2`, `191 VGPR`) on `IQ4_XS` in `kres_persist`, `SW_swz16` reversed-worker LIFO + Snake `row_tile` in `swiglu_pair` (`K=0..7167` written last for immediate MALL hits in `ffn_down`), `O16_swz40` last-group-anchored Snake `row_tile` in `af512_o16`, persistent 1-WG-per-N-tile `kres_persist` (`40N x 1rt`, `cstg=4000`) with direct residual add inside `ud_kp_epi4` and in-place `%residual == %y` (halving active F32 residual traffic `83.9 -> 41.9 MB`), and all 53 prefill GEMM kernels compiling at `<= 192 VGPR` / `0` spills (`2 WGs/WGP`). GPU-only GDN layers also use in-place backward causal conv1d (`qwen38_gdn_conv_inplace_f16_spans`, `72 VGPR`, `0 B LDS`, eliminating the `40 MB x 48` `%qkv_silu` buffer and all 48 `conv_snapshot` dispatches), 3-WG/WGP `qwen38_gdn_chunk_f16_spans` (`165 VGPR`, `42,880 B LDS`), and zero-WG tail skip (`qwen38_gdn_recurrent_tail_f16_spans_live`). Includes `O16` (`f16` output) on `attn_qkv`/`attn_gate`/`attn_q`, fused `ab48` Q8_0 `alpha+beta`, and Layer 63 last-token O+FFN trim when `draft_depth = 0`.
- **Decode (`Q8_1 x4`):** `ud_q8_1_x4.loom` runs bandwidth-bound GEMVs with on-the-fly Q8_1 quantized activations and native GGML dot products, paired with split-KV8 decode attention (`attention_kv8_decode_split.loom`) and checkpoint MTP speculative verification (`draft_depth = 3`).

## Presets (`model/model.json`)

| preset | backend | context | rows / checkpoints | speculation | purpose |
|---|---|---:|---:|---|---|
| `chat-npu` | GPU + 8-col NPU | 32K | 4 / 4 | MTP `draft_depth=3` | Default hybrid interactive chat (`B = 2048`) |
| `target-only-npu` | GPU + 8-col NPU | 32K | 2 / 2 | off (`draft_depth=0`) | Exact greedy parity verification (`B = 2048`) |
| `chat-128k-npu` | GPU + 8-col NPU | 128K | 1 / 1 | MTP `draft_depth=3` | Long-context hybrid chat (`B = 2048`) |
| `target-only-128k-npu` | GPU + 8-col NPU | 128K | 1 / 1 | off (`draft_depth=0`) | Long-context greedy verification (`B = 2048`) |
| `chat` / `target-only` / `chat-128k` / `target-only-128k` | GPU only | 32K / 128K | 4 / 2 / 1 | MTP or off | GPU-only reference presets (`B = 2048`) |
