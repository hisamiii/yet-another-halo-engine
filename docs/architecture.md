# Architecture

`yet-another-halo-engine` serves `Qwen3.8-27B-UD-IQ4_XS` on AMD Strix Halo (`gfx1151` RDNA 3.5 GPU + 8-column `xdna2` AIE2P NPU) using upstream `loom-serve 0.3.0` (`ROCm/hrx-system` v0.3.0) with a single cross-device stage execution patch (`hrx/patches/0001-loom-multi-device-stage-execution.patch`). There is no custom C++ inference loop: `model/model.json` defines the model program, `loom-serve` compiles and executes the Loom IR graph across GPU and NPU queues, and `serve/yah_serve.py` provides the OpenAI-compatible HTTP gateway (`/v1/chat/completions`, `/v1/responses`, `--ui`).

This page describes the model geometry, quantization formats, hybrid GPU+NPU prefill pipeline, wide KV8 FlashAttention, chunkwise GDN, decode path, and memory model. Measured benchmarks are in [results.md](results.md) and hardware limits in [hardware.md](hardware.md).

## The model

Qwen3.8-27B is a 64-layer hybrid transformer: every 4th layer is full softmax GQA attention (16 layers) and the remaining 48 layers are Gated DeltaNet (linear recurrence). Unsloth's `UD-IQ4_XS` GGUF also includes `blk.64.nextn.*`, which `loom-serve` runs natively for checkpoint MTP speculative decoding (`draft_depth = 3`).

| item | value |
|---|---|
| layers | 64 main layers (48 GDN + 16 full attention) + 1 MTP layer (`blk.64.nextn.*`) |
| full-attention layers | 16: layers 3, 7, 11, ..., 63 (`(l + 1) % 4 == 0`) |
| Gated DeltaNet layers | 48 |
| hidden size | 5120 (residual stream in F32) |
| FFN | SwiGLU, intermediate size 17408 (split 50/50: `I_gpu = 8704`, `I_npu = 8704`) |
| attention | 24 query heads, 4 KV heads (GQA 6), head dim 256, RoPE on 64 dims, per-head QK RMSNorm, sigmoid output gate |
| attention q projection | 12288 rows (interleaved 256 q + 256 gate per head; split 6144 GPU / 6144 NPU on prefill) |
| DeltaNet | 16 key heads, 48 value heads, head dim 128, state `128 x 128` per value head, causal conv width 4 over 10240 channels, z gate 6144, alpha/beta 48 |
| vocab | 248320 |
| GGUF weights | 12 native GGML formats: `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` |
| KV cache | KV8 symmetric int8 per-32-element block + F16 scale (`1088 B/token/plane`: 1024 B int8 + 64 B F16 scales across 4 KV heads), paged or contiguous up to 128K context |

## Multi-device execution model

`model/devices-npu.json` registers two devices: `gpu` (`rdna://0`, pool `gpu_fast`) and `npu` (`xdna://0?columns=8`, pool `npu_shared`). Cross-device transfers and synchronization use the single patch `hrx/patches/0001-loom-multi-device-stage-execution.patch`, which lets a Loom program bind peer device stages (`stage<@npu_exec>`) and pass shared DMA-BUF buffers between RDNA GPU and XDNA NPU command buffers without persistent host copies or CPU busy-waiting.

All GPU and NPU staging buffers are transient workspace allocations owned by the runtime:

- `s_wp1` (`33.75 MiB`): transient on-the-fly BFP16EBS8 weight staging buffer for Phase-1 NPU projections (`6144 x 5120`).
- `s_wffn` (`2`-stage ping-pong transient buffers): on-the-fly BFP16EBS8 weight staging for Phase-2 NPU FFN (`gate`, `up`, `down`, `I_npu = 8704`).
- Persistent host RAM pre-decoded weight copies: **0 bytes**. Every GGML weight tensor stays in its compressed GGUF format in device memory and is decoded on the fly by GPU carrier kernels (`model/gen_gpu_bfp16_carrier.py`) immediately before each NPU stage.

## Prefill pipeline (`wide1024`)

Prefill processes up to `1024` tokens per epoch (`2` half-chunks of `512` rows for NPU ping-pong overlap). Every layer runs two overlapped GPU+NPU phases when `qwen38.npu.ffn_enabled = 1` and `tokens >= 512` (smaller tails run GPU-only with zero NPU launch overhead).

### Phase 1: Attention / GDN projections (GPU + 32-core NPU overlap)

1. GPU computes RMSNorm (`attn_norm`), writes packed F16 activations for AF512 WMMA GEMMs, and encodes `X` into BFP16EBS8 for the NPU while decoding the Phase-1 NPU projection weights (`attn_gate` `[6144 x 5120]` on GDN layers, or upper half `attn_q[6144..12288)` on Attention layers) into transient `s_wp1`.
2. **Concurrent execution:**
   - **NPU (`@npu_proj_512_6144`, 32 AIE2P cores, 4 M-groups x 8 N-slices, `TK = 256`, BF16-C accumulators):** computes `2 x 512` rows of `attn_gate` (GDN) or `attn_q_hi` (Attention) in `~2.15 ms` per 1024 tokens.
   - **GPU (`pre_mid`):** runs AF512 WMMA GEMMs (`attn_qkv`, `ssm_alpha`, `ssm_beta` on GDN; lower `attn_q[0..6144)`, `attn_k`, `attn_v` on Attention) + conv / KV8 prepare.
3. GPU runs the sequence mixer:
   - **GDN layers (48):** chunkwise WY-transform Gated DeltaNet (`model/gen_gdn_chunk.py`, `C = 32` tokens/chunk) followed by gated RMSNorm with the NPU-computed `z` (`attn_gate`) and `ssm_out` residual GEMM.
   - **Attention layers (16):** wide GQA-grouped `2x32` KV8 FlashAttention (`model/gen_attn_fa.py`) followed by `attn_output` residual GEMM.

### Phase 2: 50/50 SwiGLU FFN (GPU + 32-core NPU 2-stage ping-pong)

The 17408-wide FFN is split evenly: GPU owns rows `[0..8704)` and NPU owns rows `[8704..17408)`.

1. GPU computes `ffn_norm`, quantizes `X` to BFP16EBS8, and runs a 2-stage ping-pong pipeline (`2 x 512` tokens) decoding `ffn_gate`, `ffn_up`, and `ffn_down` rows `[8704..17408)` into transient BFP16EBS8 staging buffers while concurrently computing GPU rows `[0..8704)` via AF512 `ffn_gate`/`ffn_up` SwiGLU and `ffn_down` residual GEMMs.
2. **NPU (`model/gen_npu_ffn.py`, 32 AIE2P cores, 4 M-groups x 8 N-slices, `TK = 256`, BF16-C):** computes `silu(X @ W_gate^T) * (X @ W_up^T)` and projects down (`@ W_down^T`) into F32/BF16 partial residual buffers.
3. GPU accumulates the NPU FFN partial directly into the residual stream (`residual += npu_out`).

## Wide GQA `2x32` KV8 FlashAttention (`model/gen_attn_fa.py`)

Full-attention prefill runs `qwen38_attention_spans_f16_matrix` (generated by `model/gen_attn_fa.py`):

- **Tile geometry:** each 256-thread (8 Wave32) workgroup computes `2` GQA query heads x `32` query tokens (`64` query vectors sharing one `16`-key KV8 tile = `4x` less KV8 bandwidth than `1x16`). Grid `(head_pair = 0..11, q_block [LPT reverse], span)` keeps the 3 pairs of each KV head adjacent in MALL L2.
- **Zero Q LDS & `<= 192` VGPRs:** each wave holds its `16 x 128` pre-scaled (`0.0625 * log2(e)`) F16 Q tile in 8 `vector<16xf16>` registers and carries `O` as 8 independent `vector<8xf32>` loop registers (`192` VGPRs, `0` scratch spills -> 2 WGs/WGP = 16 waves/WGP for both contiguous and paged KV).
- **1-way bank-conflict-free `V^T` LDS (`25,344 B` total LDS):** `K_lds` (`16 x 264` F16, `8,448 B`), `V^T_lds` (`2 x 16 x 136` F16, `8,704 B`), `S_exch` (`4 x 2 x 32 x 8` F32, `8,192 B`). The loader maps `k_row = (lane/8)*4 + (wave%4)` and `d_blk = (wave/4)*8 + (lane%8)`, giving 128 B cache-line-coalesced global KV8 loads, 32-distinct-bank (1-way conflict-free) `V^T_lds` transpose writes across all 32 lanes, and 16-byte aligned `ds_load_b128` PV reads.
- **In-register softmax & FA4 rescale skip:** online softmax uses XOR-16 subgroup shuffles with zero softmax/P LDS and skips causal masking on interior tiles. Before PV WMMAs, `kernel.subgroup.vote.any (m_new > m_cur)` skips all 64 `O * alpha` multiplications on tiles where no lane's running max increased (`>95%` of tiles at long context).

## GPU GGML linear kernels (`model/gen_ud_dispatch.py`)

All 12 GGML formats in `UD-IQ4_XS` have native GPU kernels with zero host dequantization:

- **Prefill (`AF512`):** `ud_f16_wmma.loom` + `wide1024/kernel/linear_*` run `F16` WMMA GEMMs decoding each GGUF block format in registers/LDS directly into WMMA operand fragments, with fused residual add (`res_f32`/`res_f16`) and fused SwiGLU (`af512_sw`).
- **Decode (`Q8_1 x4`):** `ud_q8_1_x4.loom` runs bandwidth-bound GEMVs with on-the-fly Q8_1 quantized activations and native GGML dot products, paired with split-KV8 decode attention (`attention_kv8_decode_split.loom`) and checkpoint MTP speculative verification (`draft_depth = 3`).

## Presets (`model/model.json`)

| preset | backend | context | rows / checkpoints | speculation | purpose |
|---|---|---:|---:|---|---|
| `chat-npu` | GPU + 8-col NPU | 32K | 4 / 4 | MTP `draft_depth=3` | Default hybrid interactive chat |
| `target-only-npu` | GPU + 8-col NPU | 32K | 2 / 2 | off (`draft_depth=0`) | Exact greedy parity verification |
| `chat-128k-npu` | GPU + 8-col NPU | 128K | 1 / 1 | MTP `draft_depth=3` | Long-context hybrid chat |
| `target-only-128k-npu` | GPU + 8-col NPU | 128K | 1 / 1 | off (`draft_depth=0`) | Long-context greedy verification |
| `chat` / `target-only` / `chat-128k` / `target-only-128k` | GPU only | 32K / 128K | 4 / 2 / 1 | MTP or off | GPU-only reference presets |
