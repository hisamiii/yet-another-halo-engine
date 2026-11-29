# Instructions for yet-another-halo-engine

Conventions for anyone (human or agent) changing this repo. Read this before writing code or docs.

## The project

Qwen3.8-27B (`UD-IQ4_XS` GGUF) hybrid GPU + NPU inference on AMD Strix Halo (`gfx1151` + 8-column `xdna2`), served by `loom-serve 0.3.0` (`ROCm/hrx-system` v0.3.0 + `hrx/patches/0001-loom-multi-device-stage-execution.patch`) and `serve/yah_serve.py`.

Layout:

- `model/`: Loom 0.3 model card (`model.json`), multi-device manifest (`devices-npu.json`), Python kernel generators (`gen_attn_fa.py`, `gen_gdn_chunk.py`, `gen_gpu_bfp16_carrier.py`, `gen_npu_ffn.py`, `gen_ud_dispatch.py`), custom GGML/KV8/NPU kernels (`kernel/`, `motif/`, `program/`), and unmodified upstream `hrx_lib/` symlink (`ROCm/hrx-loom-library`).
- `serve/`: stdlib-only HTTP gateway and launcher (`yah_serve.py`, `ui.html`) supervising `loom-serve` with `/v1/chat/completions`, `/v1/responses`, tool calling, prefix cache reuse, and `--ui`.
- `gates/`: fail-closed verification gates (`linear_check.py`, `kv8_check.py`, `npu_gemm_check.py`, `npu_pingpong_check.py`, `parity_check.py`, `npu_stress_check.py`, `serve_api_check.py`, `quant_oracle.py`, `acc_gate.py`, `bench_runner.py`, `serve_bench.py`).
- `hrx/`: upstream `hrx-system` v0.3.0 pin (`PIN`), reproducible build script (`build_hrx.sh`), and the single multi-device stage patch (`patches/0001-loom-multi-device-stage-execution.patch`).
- `docs/`: `architecture.md`, `build-and-run.md`, `results.md`, `hardware.md`, `roadmap.md`.

## Code

- Keep it simple. A simpler change that does 90% of the job beats a complex one that does 100%.
- Reuse what exists (`model/gen_*.py`, `gates/*_check.py`, `hrx/build_hrx.sh`) before adding a new tool or subsystem.
- Never edit `model/hrx_lib/` directly; override symbols in `model/program/` or `model/kernel/` via `model/model.json`.
- Zero unsafe compiler relaxations (`LOOM_EXP_*` must remain unset) and zero persistent host RAM pre-decoded weight copies (NPU weights are decoded on the fly by the GPU into transient staging buffers).
- Never pin GPU DPM (`power_dpm_force_performance_level` must remain `auto` across all gates and benchmarks).
- Always pass `--batch-size=1` to standalone `loom-benchmark` runs so long dispatches never starve DMCUB / display refresh.
- ASCII only, in code, comments and docs: `-`, `->`, `x`, `...`, not em-dashes, arrows, or Unicode math symbols.
- Python: 4-space indent. Generators print Loom text with `e(...)`; keep generated `.loom` files deterministic and checked in alongside their generator.
- No dead code. When an experiment loses, delete its switch and code path and record one line in `docs/results.md` (what, the number, why).

### Comments

- Write the code first, then add a comment only where the code cannot say it: a non-obvious invariant, a hardware fact, or a reason something must stay as it is.
- Keep comments to 1-2 lines in plain English. Do not hard-wrap comments to a column width.
- No narration of the task or session ("fixes the bug we saw", "now faster"). Comments must make sense to a reader who never saw the conversation.
- Numbers in comments only when they justify the code (e.g. "136 F16 = 68 banks -> 1-way conflict-free writes"); measurements belong in `docs/results.md`.

## Docs

Docs are for a human reader who knows GPUs but not this repo. They hold what matters now, not how we got here.

- Lead with what it is and why it matters, then how. Short sections, plain words, concrete numbers.
- Tables for numbers. Every number says what was measured, on what (context, preset, power/thermal telemetry), and when it was last measured.
- One paragraph per line in Markdown; no hard wrapping.
- Track only: architecture and data layouts, how to build / run / verify / profile, current results and baselines, rules that prevent GPU/NPU hangs or wrong measurements, and a one-line-per-item list of things that were tried and lost.
- No session diaries, no dated "today we..." sections, no step-by-step history. Git history is the history.
- Update the doc in the same commit as the code it describes. Delete text that is no longer true.

## Commits

- Format: `area : what changed` in one line (e.g. `gpu : add wide GQA 2x32 KV8 FlashAttention`).
- Never push to remotes unless explicitly requested.
