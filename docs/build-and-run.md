# Build, run, verify, profile

How to build `loom-serve` from the pinned upstream `ROCm/hrx-system` v0.3.0 release, regenerate Loom kernels, run the server, and execute all fail-closed verification gates safely on Strix Halo.

## Prerequisites

- **HRX / Loom 0.3.0:** pinned in `hrx/PIN` (`ROCm/hrx-system` tag `v0.3.0`, commit `e2c41a72`) plus the three minimal patches in `hrx/patches/` (`0001` multi-device stages, `0002` WMMA bank allocation, `0003` prefill codegen opts).
- **Upstream Loom model library:** `ROCm/hrx-loom-library` (`279afe36`), symlinked at `model/hrx_lib` and kept completely unmodified.
- **Model weights:** `Qwen3.8-27B-UD-IQ4_XS.gguf` symlinked at `model/parameter/model.gguf` and matching Hugging Face `tokenizer.json` at `model/tokenizer.json`.
- **Python 3 venv:** with `numpy` and `gguf` installed (for kernel generators and fail-closed oracle gates). `serve/yah_serve.py` itself is stdlib-only.
- **ROCm / XDNA drivers:** Linux kernel with `amdgpu` (`rdna://0`) and `amdxdna` (`xdna://0?columns=8`).

## Building `loom-serve`

`hrx/build_hrx.sh` applies `hrx/patches/*.patch` in order to a clean `v0.3.0` checkout and builds `loom-serve`, `loom-compile`, `loom-run`, and `loom-test` with RDNA GPU, XDNA NPU, and C++ importer enabled:

```sh
HRX_APPLY_PATCHES=1 bash hrx/build_hrx.sh
```

Override `HRX_SRC_DIR`, `HRX_BUILD_DIR`, `CC`, and `CXX` via environment variables if your checkout lives elsewhere.

## Regenerating kernels

All generated `.loom` files are checked into `model/`. Regenerate any kernel family from its Python generator when editing:

```sh
python3 model/gen_ud_dispatch.py
python3 model/gen_gdn_chunk.py
python3 model/gen_attn_fa.py
python3 model/gen_gpu_bfp16_carrier.py
python3 model/gen_npu_ffn.py
```

## Running the server

Start the hybrid GPU+NPU server with OpenAI `/v1/chat/completions`, `/v1/responses`, tool calling, prefix cache reuse, and optional web chat UI:

```sh
# Hybrid GPU+NPU 32K chat with MTP speculation and web UI on http://127.0.0.1:8080/
python3 serve/yah_serve.py --npu --preset chat-npu --port 8080 --ui

# Hybrid GPU+NPU 128K context
python3 serve/yah_serve.py --npu --preset chat-128k-npu --port 8080 --ui

# GPU-only reference mode
python3 serve/yah_serve.py --preset chat --port 8080
```

`serve/yah_serve.py` automatically generates the multi-device deployment descriptor referencing `model/devices-npu.json` when `--npu` or any `*-npu` preset is selected.

## Verification gates (fail-closed)

Every gate exits non-zero on any sanitizer violation, accuracy mismatch, `NaN`/`Inf`, non-`auto` GPU DPM, or new `dmesg` GPU/NPU error (`MCE`, `MC28`, `amdgpu` fault, `amdxdna` TDR). Run all 7 gates before merging changes:

```sh
VENV=/home/q/Development/Scratch/loom-0.3/venv/bin/python

# 1. All 31 GPU GGML GEMV + WMMA + AF512 + SwiGLU kernels (--sanitizer=all)
$VENV gates/linear_check.py

# 2. KV8 encode/decode, wide 2x32 FlashAttention prefill, and split decode (--sanitizer=all)
$VENV gates/kv8_check.py

# 3. All 12 GGML formats end-to-end GPU BFP16 carrier -> 32-core NPU (Phase-1 + Phase-2) -> GPU
$VENV gates/npu_gemm_check.py

# 4. 1000 GPU->NPU(8-col)->GPU ping-pong iterations + 5.5s NPU autosuspend recovery (bit-exact)
$VENV gates/npu_pingpong_check.py

# 5. Live GPU-only vs GPU+NPU parity across short, 2K, needle_2k, and 11.7K prompts (DPM=auto)
$VENV gates/parity_check.py --compare-npu --require-auto-dpm

# 6. 50-run hybrid chat-npu stress soak including 5.5s NPU autosuspend + dmesg check (DPM=auto)
$VENV gates/npu_stress_check.py --preset chat-npu --runs 50

# 7. Full HTTP gateway check: /v1/chat/completions, /v1/responses, SSE, reasoning, prefix cache, tools, --ui
$VENV gates/serve_api_check.py --preset chat-npu
```

## GPU, NPU, and thermal safety rules

- **Never pin GPU DPM:** keep `/sys/class/drm/card*/device/power_dpm_force_performance_level` at `auto`. Pinning DPM (`high` or `profile_peak`) caused MC28 faults on earlier paths and hides real thermal behavior; all gates enforce `--require-auto-dpm`.
- **Keep fans on auto:** never force maximum fan curves. For reproducible matched A/B benchmarks on AC power, raise only power limits via `powercfg.py limits` and always restore `powercfg.py stock` in a `finally` block.
- **Avoid long unpreemptible GPU benchmark batches:** always pass `--batch-size=1` to standalone `loom-benchmark` runs on large kernels so DMCUB / display refresh is never starved.
- **Never set `LOOM_EXP_*` relaxations:** all production kernels compile with upstream Loom 0.3 defaults and pass `--sanitizer=all` with zero scratch spills (`private_segment_fixed_size: 0`) and `<= 192` VGPRs on `gfx1151`.
- **Record full telemetry on benchmarks:** always log `DPM`, `k10temp`, `amdgpu` temp/power, and active `pp_dpm_sclk` alongside wall time and `tok/s`. Start timed A/B runs at matched thermal states (`k10 <= 55 C` when idle).
