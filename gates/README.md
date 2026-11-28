# Fail-Closed Verification & Benchmark Gates (`loom-serve` Port)

Rules enforced across Stages 0-6:
- Every gate exits non-zero on failure, missing input, or `NaN`/`Inf`.
- Independent quantization oracle (`gguf.quants.dequantize`) covers all 17 GGML types including `IQ2_S` and refuses to skip unknown tensor types.
- Accuracy gate includes all 16 WT2 2K windows (`00..15`) plus `L0` (`ids8192_w0`) and supports chunk-4+ (`>=10K`) prompts.
- NPU gates enforce `--require-auto-dpm` and fail on any new `dmesg` MCE / MC28 / `amdgpu` fault / `amdxdna` TDR line.

## Commands

```sh
VENV=/home/q/Development/Scratch/loom-0.3/venv/bin

# 1. Quantization oracle (all 17 formats incl. IQ2_S)
$VENV/python gates/quant_oracle.py --tool <path/to/gguf_rows> [model.gguf]

# 2. Accuracy gate vs frozen origin/main reference
$VENV/python gates/acc_gate.py --ref-dir <ref> --cand-dir <cand> --windows 00,01,...,15,L0

# 3. Canonical cooled benchmark / health wrapper
$VENV/python gates/bench_runner.py --label stage2-bench --require-auto-dpm -- <cmd...>
```
