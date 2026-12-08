# yet-another-halo-engine

Hybrid GPU + NPU inference for Qwen3.8-27B (`UD-IQ4_XS` GGUF) on AMD Strix Halo (`gfx1151` RDNA 3.5 GPU + 8-column `xdna2` AIE2P NPU), built on upstream `loom-serve 0.3.0` (`ROCm/hrx-system` v0.3.0) plus three minimal patches in `hrx/patches/` (`0001` multi-device stage execution, `0002` RDNA3 WMMA bank allocation, `0003` prefill codegen opts).

## Highlights

- **Hybrid GPU+NPU prefill (`chat-npu` / `chat-128k-npu`):** 32-core AIE2P BFP16 kernels overlap Phase-1 projections (`attn_gate` on 48 GDN layers, `attn_q[6144..12288)` on 16 Attention layers) and 50/50 Phase-2 SwiGLU FFN (`I_npu=8704`) concurrently with RDNA 3.5 GPU execution, with 100% on-the-fly GPU weight decode-ahead into transient staging buffers (zero persistent host RAM pre-decoded weight copies).
- **Wide KV8 FlashAttention + chunkwise GDN:** GQA-grouped `2x32` KV8 FlashAttention (`192` VGPRs, `0` spills, 1-way bank-conflict-free `V^T` LDS, FA4 conditional `O` rescale skip) and WY-transform chunkwise GDN (`C=32`) over 1024-token prefill epochs up to 128K context.
- **Native GGUF formats + MTP speculation:** All 12 GGML quantization formats (`IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`) run directly on `rdna://0`, with checkpoint MTP speculative decoding (`draft_depth=3`) and automatic GPU DPM (`auto`).
- **OpenAI API + Web UI:** `serve/yah_serve.py` wraps `loom-serve` with `/v1/chat/completions`, `/v1/responses` (sync + SSE + reasoning), tool calling, multi-turn prefix caching, and optional `--ui`.

## Quick start

```sh
python3 serve/yah_serve.py --npu --preset chat-npu --port 8080 --ui
```

See [docs/build-and-run.md](docs/build-and-run.md) for setup and verification gates, [docs/architecture.md](docs/architecture.md) for kernel and pipeline design, and [docs/results.md](docs/results.md) for matched benchmarks.
