# Fail-Closed Verification & Benchmark Gates

Every gate exits non-zero on failure, missing input, `NaN`/`Inf`, sanitizer violation, non-`auto` GPU DPM, or any new `dmesg` GPU/NPU error (`MCE`, `MC28`, `amdgpu` fault, `amdxdna` TDR).

## Gate suite

```sh
VENV=/home/q/Development/Scratch/loom-0.3/venv/bin/python

# 1. GPU GGML linear kernels (31 tests across all 12 formats, --sanitizer=all)
$VENV gates/linear_check.py

# 2. KV8 attention kernels (encode/decode, wide 2x32 prefill, split decode, --sanitizer=all)
$VENV gates/kv8_check.py

# 3. Hybrid GPU->NPU(32-core)->GPU Phase-1 + Phase-2 across all 12 GGML formats
$VENV gates/npu_gemm_check.py

# 4. 1000 + 100 post-autosuspend GPU<->NPU ping-pong iterations (bit-exact, DPM=auto)
$VENV gates/npu_pingpong_check.py

# 5. Live GPU-only vs GPU+NPU parity (math, code, 2K, needle_2k, 11.7K, DPM=auto)
$VENV gates/parity_check.py --compare-npu --require-auto-dpm

# 6. 50-run hybrid chat-npu stress soak + 5.5s NPU autosuspend + dmesg check
$VENV gates/npu_stress_check.py --preset chat-npu --runs 50

# 7. Full HTTP server gateway check (chat, responses, SSE, reasoning, prefix cache, tools, --ui)
$VENV gates/serve_api_check.py --preset chat-npu
```
