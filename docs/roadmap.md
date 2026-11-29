# Roadmap

Next opportunities on top of the `loom-serve 0.3.0` hybrid GPU+NPU baseline (`0e3fd44d`). Current numbers are in [results.md](results.md).

## Performance leads

- **8-column NPU FlashAttention co-execution (`ctx >= 4096`):** on the 16 full-attention layers at 32K-128K context, GPU `fa2x32` accounts for 45-80% of total prefill time while the 8-column AIE2P NPU sits idle. Splitting 12 query heads (2 KV heads) onto the NPU concurrently with 12 query heads on the GPU (using transient on-the-fly KV8 -> BFP16 staging) can cut long-context attention wall time by another ~1.5-2x.
- **KV4 decode attention:** at 32K-128K context, KV8 decode attention reads `2176 B/token` (`64 MB` per layer at 32K). Packing long-context KV to KV4 cuts decode memory traffic nearly in half once KV4 decode parity is gated.
- **Vision / multimodal projector:** `model/model.json` already links upstream `vision_*` Loom kernels from `hrx_lib`; adding `mmproj-F16.gguf` parameter wiring and a fail-closed image parity gate enables multimodal serving on the same server.
- **Stronger speculative drafters (EAGLE-4 / DFlash-2):** `model/model.json` already wires upstream `dflash_*` kernels for `draft_depth > 3`; qualifying a `UD-IQ4_XS`-compatible drafter could lift decode throughput beyond MTP `draft_depth = 3` (`24.9 tok/s`).

## Upstream & packaging

- **Upstream `hrx/patches/0001-loom-multi-device-stage-execution.patch`:** submit the single multi-device peer-stage execution patch to `ROCm/hrx-system` so `yet-another-halo-engine` runs on completely unpatched upstream `loom-serve`.
- **One-command bootstrap script:** automate fetching `hrx-system v0.3.0`, applying the single patch, building `loom-serve`, and verifying `model/parameter/model.gguf` + `model/tokenizer.json`.
