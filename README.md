# yet another halo engine

Custom inference engine for Qwen3.8-27B on AMD Strix Halo (`gfx1151` RDNA 3.5 GPU + XDNA2 NPU), written in Loom and dispatched through HRX. The current path runs llama.cpp GGUFs in their native quant formats (target: unsloth UD-IQ4_XS), with hybrid GPU/NPU prefill, paged KV, and model-specific kernels for every shape. WIP.

## 128K prefill

![128K prefill: llama.cpp HIP vs yah GPU-only, GEMM split, and GEMM + attention split](docs/prefill_128k.jpg)

*128K prefill per 2048-token chunk (Qwen3.8-27B UD-IQ4_XS, kv8, 131,072 real-text tokens): 375.2 s baseline, 245.7 s yah GEMM split, 209.0 s yah GEMM + attention split. Chart annotation: pp2048 alone 1280 tok/s (1600.6 ms).*

## Verified results

Measured on the Flow Z13 (Ryzen AI MAX+ 395, 32 GB LPDDR5X-8000), one round per number, APU cooled to <= 55 C, no clock pinning. Native UD-IQ4_XS, kv8, real-text ids131072, 2048-token chunks, DPM auto:

| Path | 8K | 32K | 128K |
|---|---:|---:|---:|
| GPU only | - | 61.7 s | - |
| GEMM split | 7.64 s | 39.8 s (823 tok/s) | 245.7 s (533 tok/s) |
| GEMM + attention split | - | 34.3 s (956 tok/s) | 209.0 s (627 tok/s, -14.9%) |

- 128K per-32K splits: GEMM split 937 / 602 / 461 / 384 s; GEMM + attention split 948 / 677 / 567 / 480 s.
- Last-token logits KL vs GPU only at 32K: GEMM split 8.8e-5, both splits 1.6e-5. Both splits vs GEMM split at 128K: 7.7e-6. Argmax equal in every comparison.

Decode, greedy, ms per generated token (mean over 63 steps after the prompt; `loom_forward_pp --gen 64`):

| Context | fp16 KV | kv8a16 | kv4a16 | HIP baseline |
|---|---:|---:|---:|---:|
| 5 (prompt fed through `loom_decode`) | 60.2 ms (16.6 tok/s) | - | - | 68.6 ms |
| 2048 | 62.6 ms (15.97 tok/s) | - | - | 71.1 ms |
| 8192 | 65.17 ms (15.35 tok/s) | 63.90 ms (15.65 tok/s) | 66.86 ms (14.96 tok/s) | 74.3 ms |
| 30720 | 74.10 ms (13.50 tok/s) | 70.56 ms (14.17 tok/s) | 70.79 ms (14.13 tok/s) | 85.1 ms |

- fp16 matches HIP token for token at every context. kv8a16 and kv4a16 give the same 64 tokens as fp16 at 8K; at 30K both switch at token 40 to the same near-tie.
- Latest native UD-IQ4_XS kv8 decode vs floor: 2K 66.0 ms (floor 57.7 ms), 30K 74.2-80.6 ms (floor 61.8 ms; floor = 13.34 GB weights + 0.30 GB DeltaNet state + 33.8 KB KV per position at 237.6 GB/s). 30K profile: GEMVs 64.5 ms (207 GB/s), `dattn_part_q` 6.6 ms (157 GB/s), reduce 1.0 ms, DeltaNet 1.8 ms, gaps 0.45 ms.

Earlier IQ4_XS prefill vs HIP (`docs/results.md` history):

| Prompt | Loom | HIP (`hip-final`) |
|---|---:|---:|
| 2048 | 2952.1 ms (694 tok/s) | 3381.7 ms |
| 8192 | 12877-13556 ms (604-636 tok/s) | 14254.3 ms |
| 30720 | 59004.2 ms (521 tok/s) | 62596.1 ms |
| 131072 (kv4a16) | 379.8 s (345 tok/s) | - |

## Architecture

- **Model**: Qwen3.8-27B hybrid, 64 layers: 16 full attention (every 4th layer) + 48 Gated DeltaNet; hidden 5120, SwiGLU FFN 17408, 24 query heads / 4 KV heads (GQA 6), head dim 256, vocab 248320. UD-IQ4_XS is a 13.27 GiB GGUF; projections keep their GGUF formats (IQ2_XXS to Q8_0), token embedding becomes Q8_0 (or stays Q3_K), norms and small DeltaNet tensors f32. Weights are copied into device-local HRX buffers of about 1 GiB cut at tensor boundaries, and the host range is released after each copy.
- **Kernels**: every kernel is written in Loom for the exact shapes of this model. Python generators write Loom source, `emit_hal.py` compiles it to HRX HAL executables, and C++ drivers (`loom_forward_pp`, `loom_decode`, `yah_server`) dispatch them through the HRX native API. There is no general tensor runtime; the layer loop is explicitly wired for this model.
- **Prefill**: 2048-token chunks, one HRX graph per chunk. f16 WMMA tile GEMM: 128 rows x 256 tokens per workgroup over 4 x 4 wave32 waves, per-format GGUF decoders into LDS, 64-wide K phases, fragment-major `afrag` inputs, segmented small GEMMs, fused gate/up FFN, and fused residual `kres` epilogues. FlashAttention-style paged attention, chunked WY Gated DeltaNet, completion-counter overlap between producer tails and consumers, partial last chunks, and chunked long context (one-pass and chunked runs bit-identical at 8K).
- **Hybrid NPU path**: XDNA2 with 32 compute tiles via HRX `.xdna` images. Large prefill GEMMs split by output columns: the NPU computes trailing rows with one-pass BFP16 (`bfp16ebs8`) operands and f32 accumulation, the GPU computes the rest. Shared HRX device buffers are exported as DMA-BUFs and imported per binding view into the NPU; there is no host relay, the NPU image waits on each job's ready word itself. The NPU FFN block owns the last 6144 FFN features; the NPU attention split runs key-split twins with host-gated chained calls. A native UD-IQ4_XS set with the GEMM split is 2.3 GB and takes ~90 s to emit.
- **Memory and quantization**: GGUF tensors keep their native formats; the MQ4 HFQ path (A4 prefill, W4A16, MTP speculative decoding) was removed on 2026-11-14 (last commit `be687da`). Paged KV uses 256-token pages: fp16 4096 B/token/layer, kv8a16 2336 B, kv4a16 1408 B; at 32K context that is 2.0 / 1.14 / 0.69 GiB. Recurrent state is f32: conv `[48][10240][4]`, DeltaNet `[48][48][128][128]` (3 MiB/layer). Decode is bandwidth-bound: 13.34 GB weights + 0.30 GB DeltaNet state per token.
- **Hardware**: Ryzen AI MAX+ 395 (Strix Halo), Radeon 8060S `gfx1151` (RDNA 3.5), 40 CUs = 20 WGPs = 80 SIMDs, wave32/wave64; 32 GB LPDDR5X-8000 (256 GB/s theoretical, 240.5 GB/s measured read), 32 MB MALL, 64 KB LDS per workgroup, 1536 VGPRs per SIMD (256 per wave). fp16 WMMA measured at 34.0 cycles per instruction per SIMD (48.35 TFLOPS wall-clock).

## Build and run

Prerequisites and the full setup are in [docs/build-and-run.md](docs/build-and-run.md): HRX/Loom at the pinned revision plus `engine/hrx/patches/`, ROCm Core SDK 10.0.0 extracted into `external/rocm10/root`, and a Qwen3.8-27B GGUF.

```sh
source engine/hrx-env.sh
engine/build_hrx.sh

cd engine/gpu/loom
YAH_CTX=32768 python3 tools/emit_prefill_pp.py <model.gguf> <dir> 2048
YAH_NPU_FFNBLK=6144 YAH_NPU_SPLIT=qkv=5120,gate=3072,q=6144,out=2560 \
  python3 tools/emit_prefill_pp.py <model.gguf> <dir> 2048
python3 tools/emit_decode.py <model.gguf> <dir> 32768
cd ../../..

engine/run/gpu_run.sh pp -- engine/build/loom_forward_pp <model.gguf> <set> <out-prefix> 2048 <ids-file>
engine/run/gpu_run.sh gen -- engine/build/loom_forward_pp <model.gguf> <chunked set> <out-prefix> 8192 <ids-file> --gen 64 --decode <decode set>
engine/run/gpu_run.sh serve -- engine/build/yah_server --model <model.gguf> --ctx 32768 --kv kv8
```

Every GPU job goes through `engine/run/gpu_run.sh`; read the GPU safety rules in [docs/build-and-run.md](docs/build-and-run.md) before launching a new kernel or driver. `yah_server --npu` emits the production `prefill-npu/` set with both splits on first use; `loom_forward_pp ... --npu` runs an NPU split set directly.

## Status and caveats

- WIP. Native GGUF sets are the only path; the MQ4 path was removed 2026-11-14.
- Working today: native GGUF prefill and decode, fp16/kv8/kv4 paged KV, NPU GEMM split, and NPU attention split on prefill. `yah_server` serves GGUF sets with `--ctx`/`--kv` selection and cache reuse.
- Known issues and parked work: back-to-back NPU split processes intermittently hit an NPU command timeout (TDR, recovered; about 4 in 15 runs, none with the page cache dropped and memory compacted before each run); the NPU attention split currently places one KV head on the NPU (NPU busy about 20% of the time, more heads planned); MTP speculative decoding and the MQ4 A4/W4A16 path are gone and need GGUF-native replacements; `yah_server --npu` at 128K does not fit beside a desktop (needs ~26.6 GB free with the 1.5 GB reserve; 64K context used 21.83 GB). See [docs/roadmap.md](docs/roadmap.md) for the current lead list.
- Follow-on NVMe-backed MoE / zero-CPU NPU prefill work continues in `nemochonk-16g`.
- Benchmark caveats: one round per number, APU cooled before each run, no clock pinning; long-context wall time moves with GPU clock, so compare cycles for sub-1% changes. The 128K split table is one run per configuration.

## Docs

[docs/results.md](docs/results.md) | [docs/architecture.md](docs/architecture.md) | [docs/hardware.md](docs/hardware.md) | [docs/build-and-run.md](docs/build-and-run.md) | [docs/roadmap.md](docs/roadmap.md)

## License

MIT ([LICENSE](LICENSE)).
